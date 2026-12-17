"""QCTS (Question Contrastive Teacher Selection, MAP Eq. 2) core computations."""

from __future__ import annotations

import re

import numpy as np

VISUAL = 1536
LAYERS = 24
EPS = 1e-12
DEFAULT_REFERENCE_QUESTION = 'What is shown in these images?'
CONFIG_NAMES = ('QCTS_top64', 'QCTS_div64')
COORD_RE = re.compile(r'<c\d+,CAM_[A-Z_]+,\d+\.\d+,\d+\.\d+>')


def _l1_normalize_f64(arr: np.ndarray, *, eps: float = EPS) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError(f'Expected non-empty array with ndim >= 1, got shape {x.shape}')
    if not np.all(np.isfinite(x)):
        raise ValueError('Input array contains NaN or Inf values')
    if np.any(x < 0.0):
        raise ValueError('Input array must be nonnegative')

    denom = x.sum(axis=-1, keepdims=True)
    uniform = 1.0 / float(x.shape[-1])
    safe_denom = np.where(denom > eps, denom, 1.0)
    normed = np.where(denom > eps, x / safe_denom, uniform)
    return normed


def l1_normalize(arr: np.ndarray, *, eps: float = EPS) -> np.ndarray:
    """Validate finite & nonnegative values, L1-normalize along last axis in float64, return float32."""
    return _l1_normalize_f64(arr, eps=eps).astype(np.float32)


def js_divergence_layers(
    p_all: np.ndarray,
    p_ref: np.ndarray,
    *,
    eps: float = EPS,
) -> np.ndarray:
    """Compute exact Jensen-Shannon divergence (natural log) over the last axis for (B, L, V) inputs."""
    p_in = np.asarray(p_all, dtype=np.float64)
    q_in = np.asarray(p_ref, dtype=np.float64)
    if p_in.ndim != 3 or q_in.ndim != 3:
        raise ValueError(f'Expected 3D arrays (B, L, V), got {p_in.shape} and {q_in.shape}')
    if p_in.shape != q_in.shape:
        raise ValueError(f'Shape mismatch: p_all {p_in.shape} vs p_ref {q_in.shape}')

    p = _l1_normalize_f64(p_in, eps=eps)
    q = _l1_normalize_f64(q_in, eps=eps)
    m = 0.5 * (p + q)

    p_mask = p > 0.0
    q_mask = q > 0.0

    ratio_p = np.ones_like(p)
    np.divide(p, m, out=ratio_p, where=p_mask)
    kl_pm = np.sum(np.where(p_mask, p * np.log(ratio_p), 0.0), axis=-1)

    ratio_q = np.ones_like(q)
    np.divide(q, m, out=ratio_q, where=q_mask)
    kl_qm = np.sum(np.where(q_mask, q * np.log(ratio_q), 0.0), axis=-1)

    js = 0.5 * (kl_pm + kl_qm)
    return np.maximum(js, 0.0)


def _layer_histogram(layer_indices: np.ndarray, num_layers: int) -> dict[str, int]:
    counts = np.bincount(layer_indices, minlength=num_layers)
    return {str(layer): int(counts[layer]) for layer in range(num_layers)}


def select_qcts_layers_and_top_k(
    attention_orig: np.ndarray,
    attention_ref_by_frame: np.ndarray,
    frame_slots: np.ndarray,
    *,
    k: int = 64,
    questions: list[str] | None = None,
    block_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Select QCTS layer l* via max JS divergence and top-k token indices (ascending RoPE order)."""
    if attention_orig.ndim != 3:
        raise ValueError(f'attention_orig must be 3D (N, L, V), got shape {attention_orig.shape}')
    if attention_ref_by_frame.ndim != 3:
        raise ValueError(
            f'attention_ref_by_frame must be 3D (F, L, V), got shape {attention_ref_by_frame.shape}'
        )

    n, layers, visual = attention_orig.shape
    num_frames, ref_layers, ref_visual = attention_ref_by_frame.shape
    if (ref_layers, ref_visual) != (layers, visual):
        raise ValueError(
            f'Layer/visual mismatch: orig {(layers, visual)} vs ref {(ref_layers, ref_visual)}'
        )

    slots = np.asarray(frame_slots, dtype=np.int64)
    if slots.ndim != 1 or slots.shape[0] != n:
        raise ValueError(f'frame_slots must have shape ({n},), got {slots.shape}')
    if n > 0 and (int(slots.min()) < 0 or int(slots.max()) >= num_frames):
        raise ValueError(f'frame_slots out of range [0, {num_frames - 1}]')

    if not (1 <= k <= visual):
        raise ValueError(f'k must satisfy 1 <= k <= {visual}, got {k}')
    if block_size < 1:
        raise ValueError(f'block_size must be >= 1, got {block_size}')
    if questions is not None and len(questions) != n:
        raise ValueError(f'questions length {len(questions)} != N ({n})')

    ref_f64 = _l1_normalize_f64(attention_ref_by_frame)

    l_star = np.empty(n, dtype=np.int32)
    p_star = np.empty((n, visual), dtype=np.float32)
    sel_top_k = np.empty((n, k), dtype=np.uint16)
    max_js = np.empty(n, dtype=np.float64)

    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        orig_blk_f64 = _l1_normalize_f64(attention_orig[start:end])
        ref_blk_f64 = ref_f64[slots[start:end]]

        js_blk = js_divergence_layers(orig_blk_f64, ref_blk_f64)
        best_l = np.argmax(js_blk, axis=1).astype(np.int32)
        row_idx = np.arange(end - start)

        l_star[start:end] = best_l
        max_js[start:end] = js_blk[row_idx, best_l]

        p_sel = orig_blk_f64[row_idx, best_l].astype(np.float32)
        p_star[start:end] = p_sel

        for j in range(end - start):
            top_idx = np.argsort(-p_sel[j], kind='stable')[:k]
            sel_top_k[start + j] = np.sort(top_idx).astype(np.uint16)

    qcts_stats: dict = {
        'count': int(n),
        'k': int(k),
        'mean_l_star': float(np.mean(l_star)) if n > 0 else 0.0,
        'median_l_star': float(np.median(l_star)) if n > 0 else 0.0,
        'mean_max_js': float(np.mean(max_js)) if n > 0 else 0.0,
        'layer_histogram': _layer_histogram(l_star, layers),
    }

    if questions is not None:
        with_coords_mask = np.array(
            [bool(COORD_RE.search(q or '')) for q in questions],
            dtype=bool,
        )
        no_cam_tag_mask = ~with_coords_mask
        wc_layers = l_star[with_coords_mask]
        nc_layers = l_star[no_cam_tag_mask]

        qcts_stats['with_coords_histogram'] = _layer_histogram(wc_layers, layers)
        qcts_stats['no_cam_tag_histogram'] = _layer_histogram(nc_layers, layers)
        qcts_stats['with_coords_mean_l_star'] = (
            float(np.mean(wc_layers)) if wc_layers.size > 0 else None
        )
        qcts_stats['no_cam_tag_mean_l_star'] = (
            float(np.mean(nc_layers)) if nc_layers.size > 0 else None
        )

    return l_star, p_star, sel_top_k, qcts_stats
