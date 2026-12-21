"""Build DriveLM-format test_eval.json for the 90/5/5 test frames.

Selection: every QA of the test frames whose (category, question template) occurs in the official
val questions (v1_1_val_nus_q_only.json), tagged with the val tag, minus EXCLUDED_TEMPLATES.
Moving-status and behavior questions become multiple choice with DriveLM's own convert_data.py
rules (seeded). Ids follow evaluation.py: scene_frame_i over perception+prediction+planning+behavior.
"""
import copy
import hashlib
import importlib.util
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .config import (CATEGORIES, EXCLUDED_TEMPLATES, FIRST_QUESTION_PREFIX, MC_SEED, MC_SUFFIX, VENDOR_DIR)

_OBJECT = re.compile(r'<c\d+,CAM_[A-Z_]+,-?\d+(?:\.\d+)?,-?\d+(?:\.\d+)?>')
_TEST_CAMERAS = {'Front': 'CAM_FRONT', 'Front-Left': 'CAM_FRONT_LEFT', 'Front-Right': 'CAM_FRONT_RIGHT',
                 'Back': 'CAM_BACK', 'Back-Left': 'CAM_BACK_LEFT', 'Back-Right': 'CAM_BACK_RIGHT'}
FILES = ('test_eval.json', 'id_map.jsonl', 'mc_questions.jsonl')


def question_template(question):
    return _OBJECT.sub('<OBJ>', question.split(MC_SUFFIX)[0])


def load_convert_data():
    spec = importlib.util.spec_from_file_location('_drivelm_convert_data', VENDOR_DIR / 'convert_data.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def val_template_tags(val):
    tags = defaultdict(set)
    for scene in val.values():
        for frame in scene['key_frames'].values():
            for cat in CATEGORIES:
                for qa in frame['QA'][cat]:
                    tags[(cat, question_template(qa['Q']))].add(tuple(qa['tag']))
    multi = {k: v for k, v in tags.items() if len(v) != 1}
    if multi:
        raise ValueError(f'Val templates with more than one tag: {sorted(multi)[:3]}')
    return {k: list(next(iter(v))) for k, v in tags.items()}


def _name(path):
    return str(path).replace('\\', '/').rsplit('/', 1)[-1]


def _frame_name(paths, cameras):
    return tuple(_name(paths[k]) for k in cameras)


def build_eval_set(test_rows, train, val, *, seed=MC_SEED, excluded=EXCLUDED_TEMPLATES):
    tags = val_template_tags(val)
    excluded = set(excluded)
    groups = defaultdict(list)
    for row in test_rows:
        groups[_frame_name(row['camera_paths'], tuple(_TEST_CAMERAS))].append(row)
    convert = load_convert_data()
    random.seed(seed)
    test_eval, id_map, mc_questions, counts = {}, [], [], Counter()
    matched = set()
    for scene_id, scene in train.items():
        for frame_id, frame in scene['key_frames'].items():
            key = _frame_name(frame['image_paths'], tuple(_TEST_CAMERAS.values()))
            if key not in groups:
                continue
            if key in matched:
                raise ValueError(f'Test frame matches more than one train frame: {scene_id}_{frame_id}')
            matched.add(key)
            rows = groups[key]
            pool = defaultdict(list)
            for row in rows:
                pool[(row['question'], row['answer'])].append(row)
            all_qa = [(cat, qa) for cat in CATEGORIES for qa in frame['QA'][cat]]
            assigned = []
            for cat, qa in all_qa:
                bucket = pool.get((qa['Q'], qa['A']))
                if not bucket:
                    raise ValueError(f'Train QA not matched by a test row in {scene_id}_{frame_id}: {qa["Q"][:60]}')
                assigned.append(bucket.pop(0))
            if any(pool.values()) or len(rows) != len(all_qa):
                raise ValueError(f'Test rows not matched to train QA in {scene_id}_{frame_id}')
            out = {cat: [] for cat in CATEGORIES}
            for (cat, qa), row in zip(all_qa, assigned):
                template = question_template(qa['Q'])
                if (cat, template) not in tags or (cat, template) in excluded:
                    continue
                item = dict(copy.deepcopy(qa), tag=list(tags[(cat, template)]))
                kind = None
                if cat == 'perception' and 'What is the moving status of object'.lower() in item['Q'].lower():
                    item.update(convert.rule_based1(item['Q'], item['A'])); kind = 'moving_status'
                elif cat == 'behavior':
                    item.update(convert.rule_based2(item['Q'], item['A'])); kind = 'behavior'
                out[cat].append((cat, item, row, kind))
            ordered = [x for cat in CATEGORIES for x in out[cat]]
            if not ordered or not ordered[0][1]['Q'].startswith(FIRST_QUESTION_PREFIX):
                raise ValueError(f'first question of {scene_id}_{frame_id} is not "{FIRST_QUESTION_PREFIX}"')
            frame_out = {'image_paths': copy.deepcopy(frame['image_paths']),
                         'QA': {cat: [x[1] for x in out[cat]] for cat in CATEGORIES}}
            test_eval.setdefault(scene_id, {'key_frames': {}})['key_frames'][frame_id] = frame_out
            for i, (cat, item, row, kind) in enumerate(ordered):
                official_id = f'{scene_id}_{frame_id}_{i}'
                counts[f'{cat}/{",".join(map(str, item["tag"]))}'] += 1
                id_map.append(dict(official_id=official_id, eval_id=int(row['eval_id']), sample_id=row['sample_id'],
                                   category=cat, tag=list(item['tag']), mc=kind is not None,
                                   question=item['Q'], answer=item['A']))
                if kind:
                    mc_questions.append(dict(official_id=official_id, eval_id=int(row['eval_id']),
                                             sample_id=row['sample_id'], kind=kind, question=item['Q'],
                                             answer=item['A'], camera_paths=row['camera_paths']))
    missing = set(groups) - matched
    if missing:
        raise ValueError(f'{len(missing)} test frames not matched in train json')
    return dict(test_eval=test_eval, id_map=id_map, mc_questions=mc_questions, counts=dict(counts),
                seed=seed, excluded=sorted(map(list, excluded)))


def text_sha256(path):
    """SHA-256 of a text file with CRLF read as LF (git autocrlf changes line endings between machines)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


_sha = text_sha256


def _write(path, text):
    with open(path, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(text)


def _jsonl(path, rows):
    _write(path, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def write_eval_set(directory, result, *, sources=None):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    _write(root / 'test_eval.json', json.dumps(result['test_eval'], indent=4, ensure_ascii=False))
    _jsonl(root / 'id_map.jsonl', result['id_map'])
    _jsonl(root / 'mc_questions.jsonl', result['mc_questions'])
    manifest = dict(schema='internvl-drivelm-official-eval-set-v1', counts=result['counts'], seed=result['seed'],
                    excluded=result['excluded'], total=len(result['id_map']), mc=len(result['mc_questions']),
                    sources=sources or {}, files={name: _sha(root / name) for name in FILES})
    _write(root / 'manifest.json', json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def read_eval_set(directory):
    root = Path(directory)
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    for name in FILES:
        if _sha(root / name) != manifest['files'][name]:
            raise ValueError(f'Eval set checksum mismatch: {name}')
    read = lambda name: [json.loads(l) for l in (root / name).read_text(encoding='utf-8').splitlines() if l.strip()]
    return dict(manifest=manifest, test_eval=json.loads((root / 'test_eval.json').read_text(encoding='utf-8')),
                id_map=read('id_map.jsonl'), mc_questions=read('mc_questions.jsonl'))


def main(argv=None):
    import argparse
    from .config import (EXPECTED_COUNTS, EXPECTED_MC, EXPECTED_TOTAL, PREPARED_SHA256, TRAIN_JSON_SHA256,
                         VAL_JSON_SHA256)
    parser = argparse.ArgumentParser(description='Build DriveLM official-format eval set for the 90/5/5 test split.')
    parser.add_argument('--test-jsonl', required=True)
    parser.add_argument('--train-json', required=True, help='DriveLM v1_1_train_nus.json')
    parser.add_argument('--val-json', required=True, help='DriveLM v1_1_val_nus_q_only.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    pins = ((args.test_jsonl, PREPARED_SHA256), (args.train_json, TRAIN_JSON_SHA256), (args.val_json, VAL_JSON_SHA256))
    for path, digest in pins:
        if _sha(path) != digest:
            raise ValueError(f'Pinned source hash mismatch: {path}')
    rows = [json.loads(l) for l in Path(args.test_jsonl).read_text(encoding='utf-8').splitlines() if l.strip()]
    load = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
    result = build_eval_set(rows, load(args.train_json), load(args.val_json))
    if result['counts'] != EXPECTED_COUNTS or len(result['id_map']) != EXPECTED_TOTAL or len(result['mc_questions']) != EXPECTED_MC:
        raise ValueError(f'Unexpected selection counts: {result["counts"]}')
    manifest = write_eval_set(args.output, result, sources=dict(test_jsonl=PREPARED_SHA256, train_json=TRAIN_JSON_SHA256,
                                                                val_json=VAL_JSON_SHA256))
    print(json.dumps({k: manifest[k] for k in ('counts', 'total', 'mc', 'files')}, indent=2))


if __name__ == '__main__':
    main()
