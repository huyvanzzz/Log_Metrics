"""Task-specific scoring for the single DriveMM MAPLM test run."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

from ..data import QUESTION_TYPES
from drivemm_baseline.files import write_json


MATCH_TYPES = ('exact', 'fallback', 'ambiguous', 'no_match')
INTEGER = re.compile(r'[+-]?\d+')
NUMBER = re.compile(r'(?<!\w)[+-]?\d+(?:[.,/]\d+)*(?!\w)')


def normalize(text):
    return ' '.join(text.lower().split()).rstrip(' .!?,;:…。！？')


def match_answer(prediction, options, kind):
    """Return annotation index, matching type and parsed content, independent of ground truth."""
    if kind not in QUESTION_TYPES:
        raise ValueError(f'Unknown task: {kind}')
    if kind == 'LAN':
        text = prediction.strip()
        if INTEGER.fullmatch(text):
            value, method = int(text), 'exact'
        else:
            numbers = NUMBER.findall(text)
            if not numbers or any(not INTEGER.fullmatch(n) for n in numbers):
                return None, 'no_match', None
            values = {int(n) for n in numbers}
            if len(values) != 1:
                return None, 'ambiguous', None
            value, method = values.pop(), 'fallback'
        # Preserve out-of-range counts for auditing, even though they have no option index.
        hits = [i for i, option in enumerate(options) if int(option) == value]
        if not hits:
            return None, 'no_match', value
        if len(hits) > 1:
            return None, 'ambiguous', value
        return hits[0], method, value

    text = normalize(prediction)
    labels = [normalize(option) for option in options]
    hits = [i for i, label in enumerate(labels) if label and label == text]
    method = 'exact'
    if not hits:
        method = 'fallback'
        hits = [i for i, label in enumerate(labels)
                if label and re.search(r'(?<!\w)' + re.escape(label) + r'(?!\w)', text)]
    if len(hits) != 1:
        return None, 'ambiguous' if hits else 'no_match', None
    index = hits[0]
    return index, method, options[index]


def read_predictions(path):
    receipts = {}
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            key = row['eval_id']
            if type(key) is not int or key in receipts or not isinstance(row['prediction'], str):
                raise ValueError(f'Invalid or duplicate prediction at {key}')
            if type(row['new_tokens']) is not int or row['new_tokens'] < 0:
                raise ValueError(f'Invalid new_tokens at {key}')
            receipts[key] = row
    return receipts


def score(frames, receipts, output, *, prompts=None):
    """Use the same evaluator for live receipts and offline replay of job 2280."""
    total = len(frames) * len(QUESTION_TYPES)
    if not total or set(receipts) != set(range(total)):
        raise ValueError('Expected one prediction per question')
    if prompts is not None and len(prompts) != total:
        raise ValueError('Incomplete user prompts')
    counts = {kind: Counter() for kind in QUESTION_TYPES}
    correct = Counter()
    correct_frames = 0
    rows = []
    for frame in frames:
        frame_ok = True
        for question in frame.questions:
            i = len(rows)
            record = receipts[i]
            kind = question.kind
            if record['sample_id'] != f'{frame.id}/{kind}':
                raise ValueError(f'Misaligned prediction at {i}')
            index, method, answer = match_answer(record['prediction'], question.options, kind)
            ok = index == question.answer
            counts[kind][method] += 1
            correct[kind] += ok
            frame_ok &= ok
            row = dict(record, frame_id=frame.id, question_type=kind, question=question.text,
                       options=question.options, answer_index=question.answer, predicted_index=index,
                       correct=ok, matching_type=method, parsed_answer=answer)
            if prompts is not None:
                row['prompt'] = prompts[i]
            rows.append(row)
        correct_frames += frame_ok

    metrics = {kind: 100 * correct[kind] / len(frames) for kind in QUESTION_TYPES}
    metrics['FRM'] = 100 * correct_frames / len(frames)
    metrics['QNS'] = 100 * sum(correct.values()) / total
    metrics['AVG'] = (metrics['FRM'] + metrics['QNS']) / 2
    breakdown = {
        kind: {method: dict(count=c[method], percent=100 * c[method] / len(frames))
               for method in MATCH_TYPES}
        for kind, c in counts.items()
    }
    report = dict(frames=len(frames), questions=total, metrics_percent=metrics,
                  correct_by_type=dict(correct), correct_frames=correct_frames,
                  matching_by_type=breakdown,
                  unmatched=sum(row['predicted_index'] is None for row in rows))
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'predictions.jsonl'
    temp = path.with_suffix('.jsonl.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    temp.replace(path)
    write_json(output / 'metrics.json', report)
    with (output / 'scores.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics))
        writer.writeheader()
        writer.writerow(metrics)
    return report
