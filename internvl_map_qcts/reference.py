"""Reference-question prompt attention extractor with atomic resume cache."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import tempfile

import numpy as np

from internvl_benchmark.store import atomic_json, read_json
from .qcts import DEFAULT_REFERENCE_QUESTION, LAYERS, VISUAL

IMAGE_TOKEN_ID = 92546


def _validate_ref_attention(arr: np.ndarray, expected_frames: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    expected_shape = (expected_frames, LAYERS, VISUAL)
    if arr.shape != expected_shape:
        raise ValueError(f'Reference attention shape mismatch: {arr.shape} != {expected_shape}')
    if not np.all(np.isfinite(arr)):
        raise ValueError('Reference attention contains NaN or Inf values')
    if np.any(arr < 0.0):
        raise ValueError('Reference attention contains negative values')
    if expected_frames > 0 and np.any(arr.sum(axis=-1) > 1.0 + 1e-4):
        raise ValueError('Reference attention row sum exceeds 1.0 + 1e-4')
    return arr


def _atomic_npy(path: Path, array: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.save(stream, array)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return path


def extract_reference_attention(
    root,
    *,
    model_dir: str,
    cache_receipt: dict,
    rows: list[dict],
    reference_question: str = DEFAULT_REFERENCE_QUESTION,
    batch_size: int = 4,
    collector_fn=None,
) -> tuple[np.ndarray, dict[int, int]]:
    """Extract (or resume from cache) (F, 24, 1536) FP32 reference prompt attention for unique frames."""
    if batch_size < 1:
        raise ValueError(f'batch_size must be >= 1, got {batch_size}')

    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)

    unique_frames = sorted({int(r['feature_index']) for r in rows})
    frame_to_slot = {fidx: slot for slot, fidx in enumerate(unique_frames)}
    num_frames = len(unique_frames)

    ref_path = root_path / 'ref_attention.npy'
    meta_path = root_path / 'ref_meta.json'
    expected_shape = [num_frames, LAYERS, VISUAL]

    if ref_path.is_file() and meta_path.is_file():
        meta = read_json(meta_path)
        if (
            meta.get('reference_question') == reference_question
            and meta.get('model_dir') == str(model_dir)
            and meta.get('unique_frames') == unique_frames
            and meta.get('shape') == expected_shape
        ):
            cached = _validate_ref_attention(np.load(ref_path), num_frames)
            return cached, frame_to_slot

    out = np.empty((num_frames, LAYERS, VISUAL), dtype=np.float32)

    if collector_fn is not None:
        for start in range(0, num_frames, batch_size):
            b_frames = unique_frames[start:start + batch_size]
            vals = np.asarray(collector_fn(b_frames, reference_question), dtype=np.float32)
            if vals.shape != (len(b_frames), LAYERS, VISUAL):
                raise ValueError(
                    f'collector_fn returned shape {vals.shape}, expected {(len(b_frames), LAYERS, VISUAL)}'
                )
            out[start:start + len(b_frames)] = vals
    else:
        import torch
        from tqdm.auto import tqdm
        from transformers import AutoTokenizer

        from internvl_analysis.checkpoint import load_merged
        from internvl_analysis.collector import collect_prompt_attention
        from internvl_benchmark.adapter import fuse_and_compact
        from internvl_benchmark.cache import CacheReader
        from internvl_benchmark.inputs import conversation_factory, render_prompt

        model = None
        fused = None
        try:
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA required for default reference attention extraction')
            torch.cuda.set_device(0)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

            model = load_merged(model_dir, 'cuda:0')
            model.eval().requires_grad_(False)
            if hasattr(model, 'gradient_checkpointing_disable'):
                model.gradient_checkpointing_disable()

            tokenizer = AutoTokenizer.from_pretrained(
                model_dir, trust_remote_code=True, use_fast=False, local_files_only=True
            )
            factory = conversation_factory(model_dir)
            reader = CacheReader(cache_receipt)

            prompt = render_prompt(reference_question, factory)
            ids = tokenizer(prompt, add_special_tokens=True, truncation=False)['input_ids']
            image_positions = [j for j, v in enumerate(ids) if v == IMAGE_TOKEN_ID]
            if len(image_positions) != VISUAL:
                raise ValueError(
                    f'Expected {VISUAL} image token positions, found {len(image_positions)}'
                )
            if image_positions[-1] >= len(ids) - 1:
                raise ValueError('Reference prompt must have text tokens after image positions')

            layer_ids = list(range(LAYERS))
            starts = range(0, num_frames, batch_size)
            for start in tqdm(starts, desc=f'Ref attention ({num_frames} frames)', unit='batch'):
                b_frames = unique_frames[start:start + batch_size]
                batch_rows = [
                    {'input_ids': ids, 'image_positions': image_positions, 'feature_index': fidx}
                    for fidx in b_frames
                ]
                projected = [reader[fidx] for fidx in b_frames]
                fused = fuse_and_compact(model, batch_rows, projected, topk=False)
                if 'image_positions' not in fused and 'input_ids' in fused:
                    width = fused['input_ids'].shape[1]
                    fused['image_positions'] = [
                        [width - len(r['input_ids']) + p for p in r['image_positions']]
                        for r in batch_rows
                    ]
                vals = (
                    collect_prompt_attention(model, fused, layer_ids=layer_ids)
                    .numpy()
                    .astype(np.float32, copy=False)
                )
                out[start:start + len(b_frames)] = vals
                fused = None
        finally:
            fused = None
            model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    out = _validate_ref_attention(out, num_frames)
    _atomic_npy(ref_path, out)
    atomic_json(
        meta_path,
        dict(
            reference_question=reference_question,
            model_dir=str(model_dir),
            unique_frames=unique_frames,
            shape=expected_shape,
            dtype='float32',
        ),
    )
    return out, frame_to_slot
