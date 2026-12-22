"""Eval set from the val AND test splits of the 90/5/5 data (399 frames), built with the same rules.

The test part is built exactly as build_eval_set does for test alone (same seed, same options, same
ids), so it stays byte-identical to data/. The val part is built separately with eval_id offset by the
number of test rows, so every eval_id and sample_id is unique across the merged set.
"""
import json
from collections import Counter
from pathlib import Path

from .build_eval_set import build_eval_set, text_sha256, write_eval_set
from .config import EXCLUDED_TEMPLATES, MC_SEED, PREPARED_SHA256, TRAIN_JSON_SHA256, VAL_JSON_SHA256

PREPARED_VAL_SHA256 = 'cdba02f9602eebc508a83936205d3eff9aa2e4979d34fe9e18663915b62f8f2b'  # val.jsonl, same HF revision
EXPECTED_FRAMES = 399
EXPECTED_COUNTS = {
    'perception/2': 399, 'perception/0': 823, 'prediction/0': 3218,
    'prediction/3': 399, 'planning/1': 5293, 'behavior/0': 399,
}
EXPECTED_TOTAL = 10531
EXPECTED_MC = 1222


def _check_split(rows, split):
    if any(r.get('split') != split for r in rows):
        raise ValueError(f'Expected only split={split!r} rows')
    if [int(r['eval_id']) for r in rows] != list(range(len(rows))):
        raise ValueError(f'{split} eval_id must be 0..n-1 in row order')


def merge_rows(test_rows, val_rows):
    """Test rows unchanged, then val rows with eval_id shifted by len(test_rows). Inputs are not modified."""
    _check_split(test_rows, 'test')
    _check_split(val_rows, 'val')
    offset = len(test_rows)
    rows = [dict(r) for r in test_rows] + [dict(r, eval_id=int(r['eval_id']) + offset) for r in val_rows]
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('sample_id is not unique across the merged rows')
    return rows


def build_merged(test_rows, val_rows, train, val_official, *, seed=MC_SEED, excluded=EXCLUDED_TEMPLATES):
    rows = merge_rows(test_rows, val_rows)
    n = len(test_rows)
    part_test = build_eval_set(rows[:n], train, val_official, seed=seed, excluded=excluded)
    part_val = build_eval_set(rows[n:], train, val_official, seed=seed, excluded=excluded)
    shared = set(part_test['test_eval']) & set(part_val['test_eval'])
    if shared:
        raise ValueError(f'Scenes present in both test and val: {sorted(shared)[:3]}')
    counts = Counter(part_test['counts']) + Counter(part_val['counts'])
    return dict(test_eval={**part_test['test_eval'], **part_val['test_eval']},
                id_map=part_test['id_map'] + part_val['id_map'],
                mc_questions=part_test['mc_questions'] + part_val['mc_questions'],
                counts=dict(counts), seed=seed, excluded=part_test['excluded'])


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Build DriveLM official-format eval set for val+test of the 90/5/5 split.')
    parser.add_argument('--test-jsonl', required=True)
    parser.add_argument('--val-jsonl', required=True)
    parser.add_argument('--train-json', required=True, help='DriveLM v1_1_train_nus.json')
    parser.add_argument('--val-json', required=True, help='DriveLM v1_1_val_nus_q_only.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    pins = ((args.test_jsonl, PREPARED_SHA256), (args.val_jsonl, PREPARED_VAL_SHA256),
            (args.train_json, TRAIN_JSON_SHA256), (args.val_json, VAL_JSON_SHA256))
    for path, digest in pins:
        if text_sha256(path) != digest:
            raise ValueError(f'Pinned source hash mismatch: {path}')
    jsonl = lambda p: [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines() if l.strip()]
    load = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
    result = build_merged(jsonl(args.test_jsonl), jsonl(args.val_jsonl), load(args.train_json), load(args.val_json))
    frames = sum(len(s['key_frames']) for s in result['test_eval'].values())
    if (result['counts'] != EXPECTED_COUNTS or len(result['id_map']) != EXPECTED_TOTAL
            or len(result['mc_questions']) != EXPECTED_MC or frames != EXPECTED_FRAMES):
        raise ValueError(f'Unexpected selection: frames={frames} counts={result["counts"]}')
    manifest = write_eval_set(args.output, result, sources=dict(
        test_jsonl=PREPARED_SHA256, val_jsonl=PREPARED_VAL_SHA256, train_json=TRAIN_JSON_SHA256, val_json=VAL_JSON_SHA256))
    print(json.dumps({k: manifest[k] for k in ('counts', 'total', 'mc', 'files')}, indent=2))


if __name__ == '__main__':
    main()
