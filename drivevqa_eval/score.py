"""Score a predictions file on the 16,817-question DriveLM test set.

Language metrics follow the EM-VLM4AD protocol: ``pycocoevalcap`` ``COCOEvalCap.evaluate()`` with
the PTB tokenizer, BLEU-1..4, METEOR, ROUGE-L and CIDEr, computed once over the whole set (SPICE is
skipped, as the EM-VLM4AD README recommends). ACC is exact string match on the questions whose
answers come from a closed vocabulary (see build_key.py), reported next to the majority-answer baseline.
"""
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import shutil
import subprocess
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .build_key import DATA_DIR, EXPECTED_COUNT, question_template

METRICS = ('BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr')
YES_NO_TYPE = 'yes_no'


# ---------------------------------------------------------------- answer key and input checks

def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_key(data_dir=DATA_DIR):
    """Read test_key.jsonl after checking it against the sha256 stored in manifest.json."""
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / 'manifest.json').read_text(encoding='utf-8'))
    if _sha256(data_dir / 'test_key.jsonl') != manifest['test_key_sha256']:
        raise ValueError('Answer key was modified; restore the original test_key.jsonl')
    with (data_dir / 'test_key.jsonl').open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_rows(rows, key):
    """Check the predictions against the key and return {sample_id: prediction}."""
    by_id = {k['sample_id']: k for k in key}
    predictions = {}
    for index, row in enumerate(rows):
        if 'quota' in row:
            raise ValueError(f'Row {index} has a quota field: length-constrained generation is not scored')
        sample_id = row.get('sample_id')
        if sample_id not in by_id:
            raise ValueError(f'Row {index} has unknown sample_id {sample_id!r}')
        if sample_id in predictions:
            raise ValueError(f'Row {index} has duplicate sample_id {sample_id!r}')
        if 'prediction' not in row:
            raise ValueError(f'Row {index} ({sample_id}) has no prediction field')
        if not isinstance(row['prediction'], str):
            raise ValueError(f'Row {index} ({sample_id}) prediction must be a string')
        for field in ('eval_id', 'question', 'reference'):
            if field in row and row[field] != by_id[sample_id][field]:
                raise ValueError(f'Row {index} ({sample_id}) {field} differs from the answer key')
        predictions[sample_id] = row['prediction']
    missing = len(by_id) - len(predictions)
    if missing:
        raise ValueError(f'Predictions are missing {missing} of {len(by_id)} sample_ids')
    return predictions


# ---------------------------------------------------------------- ACC

def _group(correct, count, majority):
    return dict(correct=correct, count=count, acc=correct / count if count else None,
                majority_baseline=majority / count if count else None)


def score_acc(key, predictions):
    """Exact string match on the questions with an acc_type; majority baseline per question template."""
    templates = defaultdict(Counter)
    for row in key:
        if row['acc_type']:
            templates[question_template(row['question'])][row['reference']] += 1
    majority_correct = {t: counts.most_common(1)[0][1] for t, counts in templates.items()}
    totals = defaultdict(lambda: [0, 0, 0])      # label -> [correct, count, majority correct]
    seen_templates = defaultdict(set)
    for row in key:
        kind = row['acc_type']
        if not kind:
            continue
        template = question_template(row['question'])
        hit = predictions[row['sample_id']] == row['reference']
        groups = ['overall', 'yes_no' if kind == YES_NO_TYPE else 'labels', 'type:' + kind]
        for group in groups:
            totals[group][0] += hit
            totals[group][1] += 1
            if (group, template) not in seen_templates[group]:
                seen_templates[group].add((group, template))
                totals[group][2] += majority_correct[template]
    result = {name: _group(*totals[name]) for name in ('overall', 'yes_no', 'labels')}
    result['by_type'] = {name[5:]: _group(*vals) for name, vals in sorted(totals.items())
                         if name.startswith('type:')}
    return result


# ---------------------------------------------------------------- language metrics

def _clean(text):
    """The Java tokenizer reads one sentence per line and also splits on \\r, \\x0b, \\x0c, \\u2028 and
    \\u2029; any such character would shift every following sentence, so control and line
    separators become spaces."""
    return ''.join(' ' if unicodedata.category(c) in ('Cc', 'Zl', 'Zp') else c for c in text)


def _tokenize(texts):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    payload = {key: [dict(caption=_clean(text))] for key, text in texts.items()}
    tokenized = PTBTokenizer().tokenize(payload)
    if list(tokenized) != list(payload) or any(len(v) != 1 for v in tokenized.values()):
        raise ValueError('PTB tokenizer output is not aligned with its input')
    return tokenized


def language_metrics(references, hypotheses):
    """references, hypotheses: {id: string}. Same scorers and order as COCOEvalCap.evaluate(), no SPICE."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    gts, res = _tokenize(references), _tokenize(hypotheses)
    scores = dict(zip(METRICS[:4], map(float, Bleu(4).compute_score(gts, res, verbose=0)[0])))
    meteor = Meteor()
    try:
        scores['METEOR'] = float(meteor.compute_score(gts, res)[0])
    finally:
        for close in (meteor.meteor_p.stdin.close, meteor.meteor_p.kill, meteor.meteor_p.wait):
            try:
                close()
            except OSError:
                pass
    scores['ROUGE-L'] = float(Rouge().compute_score(gts, res)[0])
    scores['CIDEr'] = float(Cider().compute_score(gts, res)[0])
    if set(scores) != set(METRICS) or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError('Scorers returned incomplete or non-finite metrics')
    return scores


def scoring_identity():
    try:
        version = importlib.metadata.version('pycocoevalcap')
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError('Install pycocoevalcap==1.2 before scoring') from exc
    java = shutil.which('java')
    if version != '1.2' or not java:
        raise RuntimeError('Scoring requires pycocoevalcap==1.2 and Java')
    files = {}
    for module, name in (('bleu.bleu', 'bleu.py'), ('bleu.bleu_scorer', 'bleu_scorer.py'),
                         ('meteor.meteor', 'meteor.py'), ('rouge.rouge', 'rouge.py'),
                         ('cider.cider', 'cider.py'), ('cider.cider_scorer', 'cider_scorer.py'),
                         ('tokenizer.ptbtokenizer', 'ptbtokenizer.py')):
        files[module] = _sha256(importlib.util.find_spec('pycocoevalcap.' + module).origin)
    package = Path(importlib.util.find_spec('pycocoevalcap.meteor.meteor').origin).parent.parent
    for jar in ('meteor/meteor-1.5.jar', 'tokenizer/stanford-corenlp-3.4.1.jar'):
        files[jar] = _sha256(package / jar)
    completed = subprocess.run([java, '-version'], capture_output=True, text=True, timeout=30, check=True)
    manifest = json.loads((DATA_DIR / 'manifest.json').read_text(encoding='utf-8'))
    return dict(pycocoevalcap_version=version, java_path=java,
                java_version=(completed.stderr or completed.stdout).strip(), file_sha256=files,
                test_key_sha256=manifest['test_key_sha256'],
                language='COCOEvalCap protocol: PTB tokenizer (lowercase, punctuation removed), '
                         'BLEU-1..4, METEOR, ROUGE-L, CIDEr over the whole set; no SPICE',
                acc='exact string match of prediction and reference on the questions with an acc_type')


def score_rows(rows, expected_count=EXPECTED_COUNT, *, key=None):
    """rows: dicts with sample_id and prediction (extra pipeline fields allowed)."""
    rows = list(rows)
    key = load_key() if key is None else key
    if expected_count != len(key):
        raise ValueError(f'The answer key has {len(key)} questions; expected_count={expected_count}')
    predictions = validate_rows(rows, key)
    references = {k['eval_id']: k['reference'] for k in key}
    hypotheses = {k['eval_id']: predictions[k['sample_id']] for k in key}
    metrics = language_metrics(references, hypotheses)
    display = {name: round(value / 10 if name == 'CIDEr' else value, 6) for name, value in metrics.items()}
    return dict(metrics=metrics, metrics_display=display, acc=score_acc(key, predictions),
                diagnostics=dict(prediction_count=len(rows),
                                 empty_prediction_count=sum(not r['prediction'] for r in rows)),
                scoring_identity=scoring_identity())


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True, help='JSONL: one row per question')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    with args.predictions.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    result = score_rows(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(dict(metrics_display=result['metrics_display'], acc=result['acc']['overall']), indent=2))
    return 0
