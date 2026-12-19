"""Smoke-run reports: marker statistics and image-mode vs cache-mode agreement."""
import json
from pathlib import Path

import numpy as np

from .scoring import split_final_answer


def load_predictions(run_dir):
    records = {}
    for line in (Path(run_dir) / 'predictions.jsonl').read_text(encoding='utf-8').splitlines():
        if line.strip():
            record = json.loads(line)
            records[record['id']] = record
    return records


def marker_report(run_dir, samples):
    """How often the model produced no Final Answer marker / hit the token limit, per question type."""
    predictions = load_predictions(run_dir)
    rows = {}
    for sample in samples:
        record = predictions.get(sample['id'])
        if record is None:
            continue
        found, _ = split_final_answer(record['answer'])
        entry = rows.setdefault(sample['qtype'], dict(n=0, no_marker=0, hit_limit=0, new_tokens=0))
        entry['n'] += 1
        entry['no_marker'] += not found
        entry['hit_limit'] += not record['eos']
        entry['new_tokens'] += record['new_tokens']
    total = dict(n=sum(r['n'] for r in rows.values()), no_marker=sum(r['no_marker'] for r in rows.values()),
                 hit_limit=sum(r['hit_limit'] for r in rows.values()), new_tokens=sum(r['new_tokens'] for r in rows.values()))
    return dict(total=total, by_type={str(k): rows[k] for k in sorted(rows)})


def compare_runs(dir_a, dir_b):
    """Same samples through two visual sources: identical-answer rate, and how far the attention export moved."""
    a, b = load_predictions(dir_a), load_predictions(dir_b)
    ids_a = json.loads((Path(dir_a) / 'samples.json').read_text())
    shared = [i for i in ids_a if i in a and i in b]
    if not shared:
        raise ValueError('no sample is done in both runs')
    report = dict(samples=len(shared), identical_answers=sum(a[i]['answer'] == b[i]['answer'] for i in shared) / len(shared),
                  identical_first_100_tokens_proxy=sum(a[i]['answer'][:300] == b[i]['answer'][:300] for i in shared) / len(shared))
    rows_a, rows_b = {i: r for r, i in enumerate(ids_a)}, {i: r for r, i in enumerate(json.loads((Path(dir_b) / 'samples.json').read_text()))}
    for name in ('attn_last', 'attn_mean'):
        x, y = np.load(Path(dir_a) / f'{name}.npy', mmap_mode='r'), np.load(Path(dir_b) / f'{name}.npy', mmap_mode='r')
        diff = np.stack([np.abs(x[rows_a[i]] - y[rows_b[i]]).mean(-1) for i in shared])        # [samples, layers]
        report[name] = dict(mean_abs_diff_per_layer_max=float(diff.mean(0).max()), mean_abs_diff=float(diff.mean()),
                            reference_mean_value=float(np.mean([x[rows_a[i]].mean() for i in shared])))
    return report
