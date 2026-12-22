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
