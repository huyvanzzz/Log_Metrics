"""Full 24-layer question-mean attention extraction (MAP Eq. 1) and FP64 QCTS (MAP Eq. 2)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np

from internvl_benchmark.store import atomic_json
from internvl_map_qcts.qcts import _l1_normalize_f64, js_divergence_layers
from .config import COORD_RE, LAYERS, VISUAL


def _atomic_npy(path: Path, array: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.save(stream, array)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return path


def extract_mean_attention_batch(model, batch_rows: list[dict], projected: list[np.ndarray], *, query_chunk_size: int = 8) -> np.ndarray:
    """Exact MAP Eq. 1 across all 24 layers: head- and question-token-averaged attention (B, 24, 1536) FP32.

    Shifts both image_positions and question_positions by left-padding offset from fuse_and_compact.
    """
    import torch
    from internvl_analysis.collector import collect_replay_attention
    from internvl_benchmark.adapter import fuse_and_compact

    batch = fuse_and_compact(model, batch_rows, projected, topk=False)
    width = int(batch['attention_mask'].shape[1])
    queries, images = [], []
    for row in batch_rows:
        offset = width - len(row['input_ids'])
        q_pos = [offset + int(p) for p in row['question_positions']]
        i_pos = [offset + int(p) for p in row['image_positions']]
        if not q_pos:
            raise ValueError('Empty question_positions in attention extraction batch')
        queries.append(q_pos)
        images.append(i_pos)

    with torch.inference_mode():
        res = collect_replay_attention(
            model,
            batch,
            queries,
            images,
            layer_ids=tuple(range(LAYERS)),
            query_chunk_size=int(query_chunk_size),
        )
    arr = res['visual'].float().cpu().numpy()
    if not np.isfinite(arr).all() or (arr < 0.0).any() or (arr.sum(axis=-1, dtype=np.float64) > 1.0005).any():
        raise ValueError('Invalid extracted 24-layer mean attention')
    return arr


def run_extraction_chunks(
    chunks_dir,
    rows: list[dict],
    chunk_starts: list[int],
    chunk_size: int,
    model,
    reader,
    *,
    batch_size: int = 4,
    query_chunk_size: int = 8,
    extract_fn=None,
    progress=lambda **kw: None,
) -> int:
    """Extract assigned chunks of rows and save each atomically as FP16 (C, 24, 1536) .npy."""
    cdir = Path(chunks_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    fn = extract_mean_attention_batch if extract_fn is None else extract_fn

    processed = 0
    for start in chunk_starts:
        end = min(len(rows), int(start) + int(chunk_size))
        expected_len = end - int(start)
        cfile = cdir / f'chunk_{int(start):06d}.npy'
        if cfile.is_file():
            existing = np.load(cfile, mmap_mode='r')
            if existing.shape[0] == expected_len and existing.shape[1] == LAYERS:
                processed += expected_len
                progress(processed=processed)
                continue

        chunk_rows = rows[int(start):end]
        parts = []
        for b0 in range(0, len(chunk_rows), int(batch_size)):
            b_rows = chunk_rows[b0:b0 + int(batch_size)]
            projected = [reader[int(r['feature_index'])] for r in b_rows]
            vals = fn(model, b_rows, projected, query_chunk_size=query_chunk_size)
            parts.append(np.asarray(vals, dtype=np.float16))
        arr = np.concatenate(parts, axis=0) if parts else np.zeros((0, LAYERS, VISUAL), dtype=np.float16)
        _atomic_npy(cfile, arr)
        processed += len(chunk_rows)
        progress(processed=processed)
    return processed


def finalize_24layer_array(
    chunks_dir,
    total_rows: int,
    chunk_size: int,
    out_path,
    *,
    layers: int = LAYERS,
    visual: int = VISUAL,
) -> Path:
    """Stream all FP16 chunks into a single contiguous (total_rows, layers, visual) FP16 .npy via memmap."""
    cdir = Path(chunks_dir)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=dst.name + '.', suffix='.npy', dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        mm = np.lib.format.open_memmap(tmp_path, mode='w+', dtype=np.float16, shape=(int(total_rows), int(layers), int(visual)))
        for start in range(0, int(total_rows), int(chunk_size)):
            end = min(int(total_rows), start + int(chunk_size))
            cfile = cdir / f'chunk_{start:06d}.npy'
            if not cfile.is_file():
                raise FileNotFoundError(f'Missing attention chunk: {cfile}')
            chunk = np.load(cfile)
            if chunk.shape != (end - start, layers, visual):
                raise ValueError(f'{cfile}: shape {chunk.shape} != {(end - start, layers, visual)}')
            mm[start:end] = chunk.astype(np.float16, copy=False)
        mm.flush()
        del mm
        os.replace(tmp_path, dst)
    finally:
        tmp_path.unlink(missing_ok=True)
    return dst


def _layer_hist(indices: np.ndarray, layers: int = LAYERS) -> dict[str, int]:
    counts = np.bincount(indices, minlength=layers)
    return {str(l): int(counts[l]) for l in range(layers)}


def compute_qcts_from_24layer(
    train_attn_path,
    ref_attn_path,
    frame_slots: np.ndarray,
    *,
    out_dir,
    block_size: int = 256,
    questions: list[str] | None = None,
) -> dict:
    """Stream 24-layer FP16 mean attention -> exact FP64 MAP Eq. 2 QCTS (l_star, p_star, stats)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_mm = np.load(train_attn_path, mmap_mode='r')
    ref_arr = np.load(ref_attn_path, mmap_mode='r')
    if train_mm.ndim != 3 or ref_arr.ndim != 3:
        raise ValueError(f'Expected 3D arrays, got train={train_mm.shape}, ref={ref_arr.shape}')
    n, layers, visual = train_mm.shape
    num_frames, r_layers, r_visual = ref_arr.shape
    if (r_layers, r_visual) != (layers, visual):
        raise ValueError(f'Shape mismatch: train {(layers, visual)} vs ref {(r_layers, r_visual)}')

    slots = np.asarray(frame_slots, dtype=np.int64)
    if slots.shape != (n,):
        raise ValueError(f'frame_slots shape {slots.shape} != ({n},)')
    if n > 0 and (int(slots.min()) < 0 or int(slots.max()) >= num_frames):
        raise ValueError(f'frame_slots out of range [0, {num_frames - 1}]')

    ref_f64 = _l1_normalize_f64(np.asarray(ref_arr, dtype=np.float64))
    l_star = np.empty(n, dtype=np.int32)
    max_js = np.empty(n, dtype=np.float32)

    p_tmp_fd, p_tmp_name = tempfile.mkstemp(prefix='p_star.', suffix='.npy', dir=out_path)
    os.close(p_tmp_fd)
    p_tmp = Path(p_tmp_name)
    try:
        p_mm = np.lib.format.open_memmap(p_tmp, mode='w+', dtype=np.float32, shape=(n, visual))
        for start in range(0, n, int(block_size)):
            end = min(n, start + int(block_size))
            orig_blk = _l1_normalize_f64(np.asarray(train_mm[start:end], dtype=np.float64))
            ref_blk = ref_f64[slots[start:end]]
            js_blk = js_divergence_layers(orig_blk, ref_blk)
            best_l = np.argmax(js_blk, axis=1).astype(np.int32)
            row_idx = np.arange(end - start)
            l_star[start:end] = best_l
            max_js[start:end] = js_blk[row_idx, best_l].astype(np.float32)
            p_mm[start:end] = orig_blk[row_idx, best_l].astype(np.float32)
        p_mm.flush()
        del p_mm
        os.replace(p_tmp, out_path / 'p_star.npy')
    finally:
        p_tmp.unlink(missing_ok=True)

    _atomic_npy(out_path / 'l_star.npy', l_star)
    _atomic_npy(out_path / 'max_js.npy', max_js)

    stats: dict = dict(
        count=int(n),
        num_frames=int(num_frames),
        layers=int(layers),
        visual=int(visual),
        mean_l_star=round(float(np.mean(l_star)) if n else 0.0, 4),
        median_l_star=float(np.median(l_star)) if n else 0.0,
        mean_max_js=round(float(np.mean(max_js)) if n else 0.0, 6),
        layer_histogram=_layer_hist(l_star, layers),
    )
    if questions is not None and len(questions) == n:
        wc_mask = np.array([bool(COORD_RE.search(q or '')) for q in questions], dtype=bool)
        stats['with_coords_histogram'] = _layer_hist(l_star[wc_mask], layers)
        stats['no_cam_tag_histogram'] = _layer_hist(l_star[~wc_mask], layers)
        stats['with_coords_mean_l_star'] = round(float(np.mean(l_star[wc_mask])), 4) if wc_mask.any() else None
        stats['no_cam_tag_mean_l_star'] = round(float(np.mean(l_star[~wc_mask])), 4) if (~wc_mask).any() else None

    atomic_json(out_path / 'qcts_stats.json', stats)
    return stats
