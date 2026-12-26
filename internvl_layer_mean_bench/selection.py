"""Streaming pure Top-K selection per layer from 24-layer FP16 mean-query attention."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from internvl_benchmark.store import atomic_json
from internvl_map_predictor.extract import _atomic_npy
from .config import config_name


def select_topk_layers(
    attn_path,
    *,
    layers: list[int],
    top_k: int,
    out_root,
    block_size: int = 1024,
) -> dict:
    """Compute ascending-RoPE uint16 Top-K selections for each layer via memmap streaming."""
    root = Path(out_root)
    mm = np.load(attn_path, mmap_mode='r')
    if mm.ndim != 3:
        raise ValueError(f'Expected 3D attention array (N, L, V), got {mm.shape}')
    n, num_layers, visual = mm.shape
    if not (1 <= int(top_k) <= visual):
        raise ValueError(f'top_k={top_k} out of range 1..{visual}')

    summary = dict(count=int(n), layers=list(layers), top_k=int(top_k), visual=int(visual), configs={})
    for layer in layers:
        if not (0 <= int(layer) < num_layers):
            raise ValueError(f'Layer {layer} out of range 0..{num_layers - 1}')
        cname = config_name(layer, top_k)
        cdir = root / 'configs' / cname
        cdir.mkdir(parents=True, exist_ok=True)
        sel_path = cdir / 'selection.npy'

        if sel_path.is_file():
            existing = np.load(sel_path, mmap_mode='r')
            if existing.shape == (n, int(top_k)) and existing.dtype == np.uint16:
                summary['configs'][cname] = dict(layer=int(layer), top_k=int(top_k), reused=True)
                continue

        out = np.empty((n, int(top_k)), dtype=np.uint16)
        mass_sum = 0.0
        for s in range(0, n, int(block_size)):
            e = min(n, s + int(block_size))
            blk = np.asarray(mm[s:e, int(layer), :], dtype=np.float32)
            if not np.isfinite(blk).all() or (blk < 0.0).any():
                raise ValueError(f'Non-finite or negative attention in layer {layer} rows {s}:{e}')
            top = np.argsort(-blk, axis=-1, kind='stable')[:, :int(top_k)]
            row_idx = np.arange(e - s)[:, None]
            tot = blk.sum(axis=-1, dtype=np.float64)
            kept = blk[row_idx, top].sum(axis=-1, dtype=np.float64)
            mass_sum += float(np.where(tot > 0, kept / np.maximum(tot, 1e-12), 0.0).sum())
            out[s:e] = np.sort(top, axis=-1).astype(np.uint16)

        _atomic_npy(sel_path, out)
        summary['configs'][cname] = dict(
            layer=int(layer),
            top_k=int(top_k),
            mean_kept_attention_fraction=round(mass_sum / max(1, n), 6),
        )

    atomic_json(root / 'configs' / 'selection_stats.json', summary)
    return summary
