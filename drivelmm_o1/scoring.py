"""Scoring on the Final Answer only.

MCQ questions (id suffix 2,3,4,5,8): Accuracy with MVPruner's own option extraction (evaluation_script.py).
Other questions: BLEU-1..4, METEOR, ROUGE-L, CIDEr (pycocoevalcap 1.2) of the Final Answer vs the GT `final_answer`.
A response without a Final Answer marker scores 0: wrong for MCQ, an empty hypothesis (still in the denominator) otherwise.
The Java METEOR driver follows internvl_benchmark/scoring.py of the 2B repo (own process lifetime, bounded reads)."""
import hashlib
import importlib.metadata
import importlib.util
import math
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading

METRICS = ('BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr')

# MVPruner evaluation_script.py extract_final_answer() minus the bare "Answer" marker, which matches almost any text
# ("Reasoning ... Answer"), so it cannot tell whether the model produced a Final Answer. Order = MVPruner priority.
MARKERS = ('The final answer is:', '**Final Answer:**', 'Final Answer', 'Why take this action?:', '**Final Answer**',
           '**Final Decision**:', 'Final Step:', '<CONCLUSION>')
_MARKER_RES = tuple(re.compile(re.escape(m), re.IGNORECASE) for m in MARKERS)
_OPTION_RE = re.compile(r'([A-F])\)\s*(.+)')


def split_final_answer(text):
    """(has_marker, text after the last occurrence of the first marker found). Marker match ignores case."""
    for pattern in _MARKER_RES:
        parts = pattern.split(text)
        if len(parts) > 1:
            return True, parts[-1]
    return False, ''


def extract_option(text):
    """MVPruner extract_options(text)[0][0]: first `X)` option letter, 'F' for 'none of the ...', else 'none'."""
    matches = _OPTION_RE.findall(text)
    if matches:
        return matches[0][0]
    if 'none of the ' in text.lower():
        return 'F'
    return 'none'


def final_answer_of(text):
    """Final Answer text used for scoring ('' when there is no marker), plus the marker flag."""
    found, tail = split_final_answer(text)
    return found, (tail.strip() if found else '')


def score_mcq(prediction, ground_truth):
    """1/0. No marker -> 0."""
    found, tail = split_final_answer(prediction)
    return int(found and extract_option(tail) == extract_option(ground_truth))


def _identity():
    try:
        version = importlib.metadata.version('pycocoevalcap')
        spec = importlib.util.find_spec('pycocoevalcap.meteor.meteor')
    except (ImportError, importlib.metadata.PackageNotFoundError) as exc:
        raise RuntimeError('Install pycocoevalcap==1.2 before scoring') from exc
    if version != '1.2' or spec is None:
        raise RuntimeError('Scoring requires pycocoevalcap==1.2')
    jar = Path(spec.origin).parent / 'meteor-1.5.jar'
    java = shutil.which('java')
    if not java or not jar.is_file():
        raise RuntimeError('Scoring requires Java and the packaged METEOR JAR')
    completed = subprocess.run([java, '-version'], capture_output=True, text=True, timeout=30, check=True)
    return {'pycocoevalcap_version': version, 'java_path': java, 'java_version': (completed.stderr or completed.stdout).strip(),
            'meteor_jar': str(jar), 'meteor_jar_sha256': hashlib.sha256(jar.read_bytes()).hexdigest()}


def _meteor_text(text):
    return text.replace('\r', ' ').replace('\n', ' ').replace('|||', '')


EMPTY_PLACEHOLDER = 'EMPTYHYP'  # METEOR's line protocol cannot carry an empty hypothesis; one unmatched token stands in


def _numbers(line):
    try:
        return [float(part) for part in line.split()]
    except ValueError:
        return None


def _is_stats(line):
    """A METEOR SCORE reply: one line of 8+ numbers (23 for METEOR 1.5)."""
    numbers = _numbers(line)
    return numbers is not None and len(numbers) >= 8


def _is_score(line):
    numbers = _numbers(line)
    return numbers is not None and len(numbers) == 1


def _meteor(gts, res, identity):
    """METEOR 1.5 over its -stdio protocol. Lines that are not protocol replies (a JVM warning printed to stdout, as seen on Colab) are skipped
    and reported on stderr, so one stray line cannot shift every later reply by one."""
    jar = Path(identity['meteor_jar'])
    command = identity.get('command') or [identity['java_path'], '-Xmx2G', '-jar', str(jar), '-', '-', '-stdio', '-l', 'en', '-norm']
    output = queue.Queue()
    ignored = []
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, cwd=jar.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors)

        def reader():
            for line in iter(proc.stdout.readline, b''):
                output.put(line)
            output.put(None)
        thread = threading.Thread(target=reader, daemon=True)
        thread.start()

        def send(line):
            proc.stdin.write((line + '\n').encode('utf-8'))
            proc.stdin.flush()

        def receive(accept):
            while True:
                try:
                    line = output.get(timeout=120)
                except queue.Empty as exc:
                    raise RuntimeError('METEOR protocol timed out') from exc
                if line is None:
                    errors.seek(0)
                    raise RuntimeError('METEOR exited: ' + errors.read().decode('utf-8', errors='replace') + f' (ignored lines: {ignored[:3]})')
                text = line.decode('utf-8', errors='replace').strip()
                if accept(text):
                    return text
                ignored.append(text[:200])
                if len(ignored) == 1:
                    print(f'METEOR: ignoring a non-protocol output line: {text[:200]!r}', file=sys.stderr)
        try:
            stats = []
            for key in gts:
                reference = _meteor_text(gts[key][0])
                hypothesis = _meteor_text(res[key][0]).replace('  ', ' ').strip() or EMPTY_PLACEHOLDER
                send(' ||| '.join(('SCORE', reference, hypothesis)))
                stats.append(receive(_is_stats))
            send('EVAL' + ''.join(' ||| ' + stat for stat in stats))
            for _ in stats:
                receive(_is_score)
            return float(receive(_is_score))
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
            proc.stdin.close()
            thread.join(timeout=10)
            proc.stdout.close()


def normalise(text):
    """Optional PTB-like normalisation: lower case, punctuation removed."""
    return ' '.join(re.sub(r'[^\w\s]', ' ', text.lower()).split())


def coco_scores(references, hypotheses, normalised=False):
    """Corpus scores for parallel lists (index = key). Empty hypotheses stay in the corpus and score 0."""
    if len(references) != len(hypotheses) or not references:
        raise ValueError('references and hypotheses must be non-empty and the same length')
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    prep = normalise if normalised else (lambda t: t)
    gts = {i: [prep(r)] for i, r in enumerate(references)}
    res = {i: [prep(h)] for i, h in enumerate(hypotheses)}
    identity = _identity()
    bleu, _ = Bleu(4).compute_score(gts, res)
    scores = dict(zip(METRICS[:4], map(float, bleu)))
    scores['METEOR'] = _meteor(gts, res, identity)
    scores['ROUGE-L'] = float(Rouge().compute_score(gts, res)[0])
    scores['CIDEr'] = float(Cider().compute_score(gts, res)[0])
    if not all(math.isfinite(v) for v in scores.values()):
        raise RuntimeError('Scorers returned non-finite metrics')
    return scores


def score_predictions(predictions, samples):
    """`predictions`: {sample id: raw model output}. `samples`: dicts from data.load_samples (the scored set).
    Returns a JSON-able report: mcq accuracy, open-ended COCO scores (direct strings and normalised), marker counts."""
    missing = [s['id'] for s in samples if s['id'] not in predictions]
    if missing:
        raise ValueError(f'{len(missing)} scored samples have no prediction, e.g. {missing[:3]}')
    mcq, open_rows = [], []
    for sample in samples:
        text = predictions[sample['id']]
        found, final = final_answer_of(text)
        if sample['is_mcq']:
            mcq.append(dict(id=sample['id'], qtype=sample['qtype'], marker=found,
                            correct=score_mcq(text, sample['final_answer'])))
        else:
            open_rows.append(dict(id=sample['id'], qtype=sample['qtype'], marker=found, hypothesis=final,
                                  reference=sample['final_answer']))
    report = dict(counts=dict(samples=len(samples), mcq=len(mcq), open=len(open_rows),
                              mcq_no_marker=sum(not r['marker'] for r in mcq),
                              open_no_marker=sum(not r['marker'] for r in open_rows),
                              empty_prediction=sum(not predictions[s['id']].strip() for s in samples)))
    if mcq:
        report['mcq_accuracy'] = sum(r['correct'] for r in mcq) / len(mcq)
        report['mcq_accuracy_marker_only'] = (sum(r['correct'] for r in mcq if r['marker']) / max(1, sum(r['marker'] for r in mcq)))
        report['mcq_by_type'] = {str(t): dict(n=sum(r['qtype'] == t for r in mcq),
                                              accuracy=sum(r['correct'] for r in mcq if r['qtype'] == t) / max(1, sum(r['qtype'] == t for r in mcq)))
                                 for t in sorted({r['qtype'] for r in mcq})}
    if open_rows:
        refs, hyps = [r['reference'] for r in open_rows], [r['hypothesis'] for r in open_rows]
        report['open_coco_direct'] = coco_scores(refs, hyps, normalised=False)
        report['open_coco_normalised'] = coco_scores(refs, hyps, normalised=True)
        report['open_by_type'] = {}
        for t in sorted({r['qtype'] for r in open_rows}):
            group = [r for r in open_rows if r['qtype'] == t]
            report['open_by_type'][str(t)] = dict(
                n=len(group), no_marker=sum(not r['marker'] for r in group),
                **coco_scores([r['reference'] for r in group], [r['hypothesis'] for r in group]))
    return report
