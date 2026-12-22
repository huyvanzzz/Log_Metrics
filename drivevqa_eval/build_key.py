"""Build the answer key (test_key.jsonl + manifest.json) from the pinned prepared test.jsonl.

Only ground truth is used: a question template (object tags replaced by <OBJ>) is a Yes/No
template when every answer of that template is 'Yes.' or 'No.'; seven further templates with a
fixed answer vocabulary are listed by name. Everything else gets acc_type None and is scored by
the language metrics only.
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

PREPARED_ID = 'huyvanzzz/prepared_data'
PREPARED_REVISION = 'd2a6914f681dbb9148c4ac11e6fa92452010506e'
PREPARED_SHA256 = '0459b3120bcacd35044613ae89c653d01671344ae5bff28e701bd160cfc5c112'
EXPECTED_COUNT = 16817
EXPECTED_ACC_COUNT = 7525
DATA_DIR = Path(__file__).resolve().parent / 'data'

_OBJECT = re.compile(r'<c\d+,CAM_[A-Z_]+,-?\d+(?:\.\d+)?,-?\d+(?:\.\d+)?>')
YES_NO = frozenset({'Yes.', 'No.'})
NAMED_TEMPLATES = {
    'What is the future state of <OBJ>?': 'future_state',
    'What is the observed status of object <OBJ>?': 'observed_status',
    'What is the moving status of object <OBJ>?': 'moving_status',
    'Are <OBJ> and <OBJ> traffic signs?': 'traffic_signs_pair',
    'What is the traffic signal that the ego vehicle should pay attention to?': 'traffic_signal',
    'What is the target action of the ego vehicle?': 'target_action',
    'Is there any traffic element in the front view?': 'traffic_element_front',
}
ACC_TYPES = ('yes_no',) + tuple(NAMED_TEMPLATES.values())


def question_template(question):
    return _OBJECT.sub('<OBJ>', question)


def _check_rows(rows):
    seen = set()
    for i, row in enumerate(rows):
        if row['eval_id'] != i:
            raise ValueError(f'eval_id must be dense and ordered; row {i} has eval_id {row["eval_id"]!r}')
        if row['sample_id'] in seen:
            raise ValueError(f'Duplicate sample_id {row["sample_id"]!r}')
        seen.add(row['sample_id'])


def assign_acc_types(rows):
    """Return {sample_id: acc_type or None} using only questions and ground-truth answers."""
    answers = defaultdict(set)
    for row in rows:
        answers[question_template(row['question'])].add(row['answer'])
    types = {}
    for row in rows:
        template = question_template(row['question'])
        if template in NAMED_TEMPLATES:
            types[row['sample_id']] = NAMED_TEMPLATES[template]
        elif answers[template] <= YES_NO:
            types[row['sample_id']] = 'yes_no'
        else:
            types[row['sample_id']] = None
    return types


def build_key_rows(rows):
    rows = list(rows)
    _check_rows(rows)
    types = assign_acc_types(rows)
    return [dict(sample_id=r['sample_id'], eval_id=r['eval_id'], question=r['question'],
                 reference=r['answer'], acc_type=types[r['sample_id']]) for r in rows]


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_key_files(test_jsonl, out_dir):
    """Write test_key.jsonl and manifest.json; refuse anything but the pinned test file."""
    test_jsonl, out_dir = Path(test_jsonl), Path(out_dir)
    if _sha256(test_jsonl) != PREPARED_SHA256:
        raise ValueError('test.jsonl is not the pinned prepared test file (sha256 mismatch)')
    with test_jsonl.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) != EXPECTED_COUNT:
        raise ValueError(f'Expected {EXPECTED_COUNT} test rows, found {len(rows)}')
    key = build_key_rows(rows)
    counts = Counter(r['acc_type'] for r in key if r['acc_type'])
    if sum(counts.values()) != EXPECTED_ACC_COUNT:
        raise ValueError(f'Expected {EXPECTED_ACC_COUNT} ACC questions, found {sum(counts.values())}')
    out_dir.mkdir(parents=True, exist_ok=True)
    key_path = out_dir / 'test_key.jsonl'
    with key_path.open('w', encoding='utf-8', newline='\n') as stream:
        for row in key:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    manifest = dict(source=dict(repo=PREPARED_ID, revision=PREPARED_REVISION, file='test.jsonl',
                                sha256=PREPARED_SHA256),
                    count=len(key), acc_count=sum(counts.values()),
                    acc_type_counts={t: counts[t] for t in ACC_TYPES},
                    test_key_sha256=_sha256(key_path))
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n',
                                           encoding='utf-8', newline='\n')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-jsonl', type=Path, help='pinned prepared test.jsonl; downloaded if omitted')
    parser.add_argument('--out-dir', type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)
    path = args.test_jsonl
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(PREPARED_ID, 'test.jsonl', repo_type='dataset', revision=PREPARED_REVISION)
    print(json.dumps(build_key_files(path, args.out_dir), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
