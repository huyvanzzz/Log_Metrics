"""Massive-activation sink dimension detection and threshold/fallback selection."""
import hashlib
import json
import numpy as np
import torch
from .config import DEFAULT_FALLBACK_MIN_K, DEFAULT_MAX_SINK_RATIO, DEFAULT_TAU, SEED


def detect_sink_dimensions(max_abs_per_dim, median_abs_per_dim, *, top_dims=4, min_ratio=5.0):
    """Identify hidden dimensions exhibiting massive activations across visual tokens.

    Args:
        max_abs_per_dim: 1D array/tensor [hidden_size] of max |h| across calibration tokens.
        median_abs_per_dim: 1D array/tensor [hidden_size] of median |h| across calibration tokens.
        top_dims: Maximum number of sink dimensions to select per layer.
        min_ratio: Minimum ratio against the layer's typical dimension peak to qualify.

    Returns:
        List of integer dimension indices sorted by descending peak activation.
    """
    peaks = np.asarray(max_abs_per_dim, dtype=np.float64)
    medians = np.asarray(median_abs_per_dim, dtype=np.float64)
    if peaks.ndim != 1 or medians.shape != peaks.shape or peaks.size == 0:
        raise ValueError("Expected matching 1D arrays for max_abs and median_abs")
    baseline = float(np.median(peaks))
    if baseline <= 0:
        baseline = 1e-6
    ratio = peaks / baseline
    # Prefer dimensions that are both massively spiked relative to typical dim peaks
    # and significantly above their own median.
    qualifying = np.where(ratio >= min_ratio)[0]
    order = np.argsort(-peaks, kind="stable")
    if qualifying.size > 0:
        selected = [int(i) for i in order if i in set(qualifying.tolist())][:top_dims]
    else:
        selected = [int(i) for i in order[:1]]
    return selected


def compute_sink_scores(hidden_states, sink_dims):
    """Compute per-token sink dimension score = max_{d in D_sink} |h[d]|."""
    if not sink_dims:
        raise ValueError("sink_dims must be non-empty")
    dims = torch.as_tensor(sink_dims, dtype=torch.long, device=hidden_states.device)
    return hidden_states.index_select(-1, dims).abs().amax(dim=-1)


def select_sink_tokens(
    scores,
    *,
    tau=DEFAULT_TAU,
    fallback_min_k=DEFAULT_FALLBACK_MIN_K,
    max_ratio=DEFAULT_MAX_SINK_RATIO,
):
    """Select visual sink token indices with threshold tau, fallback, and cap.

    Returns:
        (indices: list[int], mode: str in {'threshold', 'fallback_topk', 'capped_topk'})
    """
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    n_tokens = arr.size
    if n_tokens == 0 or not np.isfinite(arr).all():
        raise ValueError("scores must be non-empty and finite")

    max_k = max(1, int(np.floor(n_tokens * max_ratio)))
    min_k = min(fallback_min_k, max_k, n_tokens)
    above = np.where(arr >= tau)[0]

    if above.size == 0:
        order = np.argsort(-arr, kind="stable")[:min_k]
        return sorted(int(i) for i in order), "fallback_topk"

    if above.size > max_k:
        sub_order = np.argsort(-arr[above], kind="stable")[:max_k]
        return sorted(int(above[i]) for i in sub_order), "capped_topk"

    return sorted(int(i) for i in above), "threshold"


def sample_matched_random(visual_count, sink_indices, sample_id, layer_idx, *, seed=SEED, repeat=0):
    """Sample K = len(sink_indices) non-sink visual tokens deterministically."""
    k = len(sink_indices)
    if k == 0:
        return []
    sink_set = set(sink_indices)
    pool = [i for i in range(visual_count) if i not in sink_set]
    if k > len(pool):
        pool = list(range(visual_count))
    raw = json.dumps([seed, str(sample_id), int(layer_idx), int(repeat)], separators=(",", ":"), ensure_ascii=False).encode()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(raw).digest(), "big")))
    picked = rng.choice(len(pool), size=k, replace=False)
    return sorted(pool[int(i)] for i in picked)
