"""Dataset adapters: prepared rows -> native InternVL prompt ids + projected-cache index.

Only DriveLM is implemented. A new dataset (e.g. DriveLMM-o1, MAPLM) needs a class with
the same interface: `rows(split)` returning dicts with `sample_id`, `eval_id`, `question`,
`answer`, `camera_paths`; `views`; and a compatible projected cache keyed by frame_key.
"""
from pathlib import Path

import numpy as np

from internvl_benchmark.store import digest, read_jsonl

from .map_method import REFERENCE_QUESTION


class DriveLMDataset:
    """DriveLM-nuScenes splits from the pinned prepared dataset (6 cameras)."""
    name = 'drivelm'
    views = 6

    def __init__(self, prepared_input=''):
        self.prepared_input = prepared_input

    def file(self, split):
        from internvl_lora.sources import PREPARED_HASHES
        from internvl_benchmark.artifacts import PREPARED_ID, PREPARED_REVISION
        if split not in PREPARED_HASHES:
            raise ValueError(f'Unknown split {split}')
        if self.prepared_input:
            found = list(Path(self.prepared_input).rglob(split + '.jsonl'))
            if len(found) != 1:
                raise ValueError(f'Expected exactly one {split}.jsonl under PREPARED_INPUT')
            path = found[0]
        else:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(PREPARED_ID, split + '.jsonl', repo_type='dataset', revision=PREPARED_REVISION))
        if digest(path) != PREPARED_HASHES[split]:
            raise ValueError(f'Pinned prepared hash mismatch: {split}')
        return path

    def rows(self, split):
        return read_jsonl(self.file(split))


DATASETS = {'drivelm': DriveLMDataset}


# Prune2Drive's own search data: scripts/test_llama.json, added in official commit 91396f7 and deleted in a483218
# (built by DriveLM challenge/extract_data.py from train_sample.json -> convert_data.py -> convert2llama.py).
LLAMA_SHA256 = 'c2656fc136d08bda4e1543486c9c30c4d335f4a97ce291dae6fa276b7fc48607'
LLAMA_CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')


def llama_file(llama_input):
    """test_llama.json: the file itself or a folder holding exactly one; sha256-pinned."""
    path = Path(llama_input)
    if path.is_dir():
        found = list(path.rglob('test_llama.json'))
        if len(found) != 1:
            raise ValueError('Expected exactly one test_llama.json under LLAMA_INPUT')
        path = found[0]
    if digest(path) != LLAMA_SHA256:
        raise ValueError(f'{path} is not the official Prune2Drive test_llama.json (sha256 mismatch)')
    return path


def llama_rows(llama_input):
    """All rows of test_llama.json in file order, in the prepared-row format.

    question = conversations[0].value[8:] (drive_nni.py:115 drops the leading '<image>\\n'), answer =
    conversations[1].value unchanged, camera_paths from `image` (order Front, Front-Left, Front-Right, Back,
    Back-Left, Back-Right, the order of the official multi_prompt, drive_nni.py:110-114)."""
    import json
    from internvl_benchmark.cache import CAMERAS
    with open(llama_file(llama_input), encoding='utf-8') as f:
        data = json.load(f)
    rows = []
    for i, item in enumerate(data):
        human, gpt = item['conversations'][0]['value'], item['conversations'][1]['value']
        if not human.startswith('<image>\n'):
            raise ValueError(f'test_llama row {i} does not start with "<image>\\n"')
        images = item['image']
        if len(images) != 6 or any(f'/{cam}/' not in p for cam, p in zip(LLAMA_CAMERAS, images)):
            raise ValueError(f'test_llama row {i}: unexpected camera order')
        rows.append(dict(sample_id=f'llama-{i}', eval_id=i, llama_id=item['id'], question=human[8:], answer=gpt,
                         camera_paths=dict(zip(CAMERAS, images)), split='test_llama'))
    return rows


def make_dataset(name, prepared_input=''):
    if name not in DATASETS:
        raise ValueError(f'Unknown dataset {name!r}; implemented: {sorted(DATASETS)}')
    return DATASETS[name](prepared_input)


def subset(rows, count, seed):
    """Deterministic random subset (by sample_id), returned in original order."""
    if count is None or count >= len(rows):
        return list(rows)
    ordered = sorted(r['sample_id'] for r in rows)
    picked = np.random.Generator(np.random.PCG64(seed)).choice(len(ordered), size=count, replace=False)
    keep = {ordered[i] for i in picked}
    return [r for r in rows if r['sample_id'] in keep]


def tokenize(rows, model_dir, cache_index, *, views=6, question_key='question'):
    """Native prompt ids and image positions for each row (same template as all benchmarks)."""
    from transformers import AutoTokenizer
    from internvl_benchmark.cache import frame_key
    from internvl_benchmark.inputs import conversation_factory, render_prompt
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=False, local_files_only=True)
    factory = conversation_factory(model_dir)
    result = []
    for row in rows:
        key = frame_key(row['camera_paths'])
        if key not in cache_index:
            raise ValueError(f"Frame of {row['sample_id']} missing from projected cache")
        ids = list(map(int, tokenizer(render_prompt(row[question_key], factory), add_special_tokens=True,
                                      truncation=False)['input_ids']))
        image = [j for j, v in enumerate(ids) if v == 92546]
        if len(image) != views * 256 or image[-1] == len(ids) - 1:
            raise ValueError('Native image/query positions invalid')
        result.append(dict(row, input_ids=ids, image_positions=image, feature_key=key,
                           feature_index=int(cache_index[key])))
    return result


def reference_rows(rows, question=None):
    """One reference-question row per frame (QCTS baseline is image-only)."""
    question = question or REFERENCE_QUESTION
    seen, result = set(), []
    for row in rows:
        key = row['feature_key']
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(sample_id='ref-' + key[:16], eval_id=len(result), question=question,
                           answer='', camera_paths=row['camera_paths']))
    return result
