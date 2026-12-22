"""One test.jsonl-style row per question of the eval set (val+test of the 90/5/5 split, 10,531 rows).

The first six keys are those of test.jsonl / val.jsonl in the same order (question, answer, camera_paths,
sample_id, eval_id, split). `question` is the question the model must be given (multiple-choice questions
already carry their A-D options) and `answer` the ground truth (the option letter for those). Extra keys follow:
official_id (the id evaluation.py expects), category, tag, mc.
"""
import json
from pathlib import Path

from .build_eval_set import read_eval_set

SIX_KEYS = ('question', 'answer', 'camera_paths', 'sample_id', 'eval_id', 'split')


def build_rows(id_map, source_rows):
    """source_rows: merged test+val rows (build_merged_eval_set.merge_rows). Output keeps id_map order."""
    by_sample = {r['sample_id']: r for r in source_rows}
    rows = []
    for m in id_map:
        src = by_sample.get(m['sample_id'])
        if src is None:
            raise ValueError(f'sample_id {m["sample_id"]} of {m["official_id"]} is not in the source rows')
        if int(src['eval_id']) != int(m['eval_id']):
            raise ValueError(f'eval_id differs for {m["sample_id"]}: source {src["eval_id"]} vs id_map {m["eval_id"]}')
        rows.append({'question': m['question'], 'answer': m['answer'], 'camera_paths': src['camera_paths'],
                     'sample_id': src['sample_id'], 'eval_id': int(src['eval_id']), 'split': src['split'],
                     'official_id': m['official_id'], 'category': m['category'], 'tag': m['tag'], 'mc': m['mc']})
    return rows


def write_rows(path, rows):
    with open(path, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def read_rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]


def main(argv=None):
    import argparse
    from .build_merged_eval_set import merge_rows
    from .build_eval_set import text_sha256
    from .build_merged_eval_set import PREPARED_VAL_SHA256
    from .config import PREPARED_SHA256
    parser = argparse.ArgumentParser(description='Write the test.jsonl-style rows file for the val+test eval set.')
    parser.add_argument('--eval-set', required=True, help='directory written by build_merged_eval_set (data_val_test)')
    parser.add_argument('--test-jsonl', required=True)
    parser.add_argument('--val-jsonl', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    for path, digest in ((args.test_jsonl, PREPARED_SHA256), (args.val_jsonl, PREPARED_VAL_SHA256)):
        if text_sha256(path) != digest:
            raise ValueError(f'Pinned source hash mismatch: {path}')
    source = merge_rows(read_rows(args.test_jsonl), read_rows(args.val_jsonl))
    rows = build_rows(read_eval_set(args.eval_set)['id_map'], source)
    write_rows(args.output, rows)
    print(json.dumps({'rows': len(rows), 'mc': sum(r['mc'] for r in rows),
                      'test': sum(r['split'] == 'test' for r in rows), 'val': sum(r['split'] == 'val' for r in rows)}))


if __name__ == '__main__':
    main()
