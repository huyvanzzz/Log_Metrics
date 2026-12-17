"""Exact paired positional-bias swap between Layer 17 (remove bias) and Layer 16 (inject bias)."""
from __future__ import annotations

import numpy as np

GRID = 16
TOKENS_PER_CAM = GRID * GRID  # 256
CAMERAS = 6
VISUAL = CAMERAS * TOKENS_PER_CAM  # 1536
PRIORTR_EPS = 1e-10
CONFIG_NAMES = ('L17_no_bias', 'L16_plus_bias')
CORE_REGISTER_CELLS = ((0, 15), (15, 0), (15, 1), (15, 6), (15, 15))


def compute_priortr_s_last(
    raw_prior_q: np.ndarray,
    raw_posterior_p_last: np.ndarray,
    *,
    eps: float = PRIORTR_EPS,
) -> np.ndarray:
    """Compute FP32 PriorTR S_last = P_hat * log((P_hat + eps) / (Q_hat + eps)) on shape (N, 1536)."""
    q = np.asarray(raw_prior_q, dtype=np.float32)
    p = np.asarray(raw_posterior_p_last, dtype=np.float32)
    if q.ndim != 2 or q.shape != p.shape or q.shape[1] != VISUAL:
        raise ValueError(f'Expected matching (N, {VISUAL}) arrays, got {q.shape} and {p.shape}')
    if not np.isfinite(q).all() or not np.isfinite(p).all():
        raise ValueError('Non-finite prior_q or posterior_p_last values')
    if (q < 0).any() or (p < 0).any():
        raise ValueError('Negative prior_q or posterior_p_last values')
    q_hat = q / (q.sum(axis=-1, keepdims=True) + eps)
    p_hat = p / (p.sum(axis=-1, keepdims=True) + eps)
    s = p_hat * np.log((p_hat + eps) / (q_hat + eps))
    s = np.nan_to_num(s, nan=0.0, posinf=1e6, neginf=-1e6)
    return np.clip(s, -65000.0, 65000.0).astype(np.float32)


def compute_topk_selection(scores: np.ndarray, *, k: int = 64) -> np.ndarray:
    """Select Top-K indices per row (stable descending) and sort ascending for original RoPE positions."""
    arr = np.asarray(scores, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != VISUAL:
        raise ValueError(f'Expected (N, {VISUAL}) array, got {arr.shape}')
    if not np.isfinite(arr).all():
        raise ValueError('Non-finite attention scores')
    if not (1 <= k <= VISUAL):
        raise ValueError(f'k={k} out of valid range [1, {VISUAL}]')
    top = np.argsort(-arr, axis=1, kind='stable')[:, :k]
    return np.sort(top, axis=1).astype(np.uint16)


def build_bias_mask() -> np.ndarray:
    """Boolean mask (1536,): True at (0, 15) and full bottom row (row == 15) for all 6 cameras (102 total)."""
    cam = np.zeros((GRID, GRID), dtype=bool)
    cam[0, 15] = True
    cam[15, :] = True
    return np.tile(cam.reshape(-1), CAMERAS)


def build_core_register_mask() -> np.ndarray:
    """Boolean mask (1536,): True at the 5 core register cells per camera (30 total)."""
    cam = np.zeros((GRID, GRID), dtype=bool)
    for r, c in CORE_REGISTER_CELLS:
        cam[r, c] = True
    return np.tile(cam.reshape(-1), CAMERAS)


def compute_paired_swap_selections(
    scores_l16: np.ndarray,
    scores_l17: np.ndarray,
    *,
    k: int = 64,
    bias_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute paired Top-K selections sorted ascending for original RoPE positions."""
    s16 = np.asarray(scores_l16, dtype=np.float32)
    s17 = np.asarray(scores_l17, dtype=np.float32)
    if s16.ndim != 2 or s16.shape != s17.shape or s16.shape[1] != VISUAL:
        raise ValueError(f'Expected matching (N, {VISUAL}) arrays, got {s16.shape} and {s17.shape}')
    if not np.isfinite(s16).all() or not np.isfinite(s17).all():
        raise ValueError('Non-finite attention scores')

    bmask = build_bias_mask() if bias_mask is None else np.asarray(bias_mask, dtype=bool)
    if bmask.shape != (VISUAL,):
        raise ValueError(f'bias_mask must have shape ({VISUAL},)')
    n_non_bias = int((~bmask).sum())
    if not (1 <= k <= n_non_bias):
        raise ValueError(f'k={k} out of valid range [1, {n_non_bias}]')

    n = s16.shape[0]
    out_l17 = np.empty((n, k), dtype=np.uint16)
    out_l16 = np.empty((n, k), dtype=np.uint16)

    m17_counts = np.zeros(n, dtype=np.int32)
    b16_counts = np.zeros(n, dtype=np.int32)
    added_counts = np.zeros(n, dtype=np.int32)

    order17 = np.argsort(-s17, axis=1, kind='stable')
    order16 = np.argsort(-s16, axis=1, kind='stable')

    for i in range(n):
        ord17 = order17[i]
        ord16 = order16[i]

        top17 = ord17[:k]
        r_i = top17[bmask[top17]]  # L17 bias tokens in descending L17 score order
        m17 = int(len(r_i))
        m17_counts[i] = m17

        # L17_no_bias: skip all bias tokens (including ranks 65, 66, ...) until k non-bias tokens filled
        non_bias_17 = ord17[~bmask[ord17]][:k]
        out_l17[i] = np.sort(non_bias_17).astype(np.uint16)

        # L16_plus_bias
        top16 = ord16[:k]
        is_bias_16 = bmask[top16]
        b16 = int(is_bias_16.sum())
        b16_counts[i] = b16

        if b16 >= m17:
            out_l16[i] = np.sort(top16).astype(np.uint16)
            continue

        d = m17 - b16
        top16_set = set(top16.tolist())
        candidates = [int(tok) for tok in r_i.tolist() if int(tok) not in top16_set]
        if len(candidates) < d:
            raise RuntimeError(f'Unexpected candidate shortage at row {i}: {len(candidates)} < {d}')
        to_add = candidates[:d]
        added_counts[i] = d

        keep_bias_16 = top16[is_bias_16].tolist()
        non_bias_16 = top16[~is_bias_16].tolist()
        if len(non_bias_16) < d:
            raise RuntimeError(f'Not enough non-bias tokens in L16 Top-K at row {i}')
        keep_non_bias_16 = non_bias_16[:-d]

        merged = keep_bias_16 + keep_non_bias_16 + to_add
        if len(merged) != k or len(set(merged)) != k:
            raise RuntimeError(f'Invalid merged selection at row {i}')
        out_l16[i] = np.sort(np.asarray(merged, dtype=np.uint16))

    stats = {
        'count': int(n),
        'k': int(k),
        'bias_positions_total': int(bmask.sum()),
        'bias_positions_per_cam': int(bmask.sum() // CAMERAS),
        'mean_l17_bias_removed': round(float(m17_counts.mean()), 3),
        'mean_l16_bias_original': round(float(b16_counts.mean()), 3),
        'mean_bias_injected_into_l16': round(float(added_counts.mean()), 3),
        'pct_l17_modified': round(float((m17_counts > 0).mean() * 100.0), 2),
        'pct_l16_modified': round(float((added_counts > 0).mean() * 100.0), 2),
        'pct_l16_already_ge_l17': round(float((b16_counts >= m17_counts).mean() * 100.0), 2),
    }
    return out_l17, out_l16, stats


def compute_self_ranked_bias_quota_selection(
    scores_target: np.ndarray,
    scores_quota_ref: np.ndarray,
    *,
    k: int = 64,
    bias_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Use scores_quota_ref (L17) ONLY for per-sample bias quota m_ref; rank BOTH bias & non-bias tokens by scores_target (L15)."""
    s_tgt = np.asarray(scores_target, dtype=np.float32)
    s_ref = np.asarray(scores_quota_ref, dtype=np.float32)
    if s_tgt.ndim != 2 or s_tgt.shape != s_ref.shape or s_tgt.shape[1] != VISUAL:
        raise ValueError(f'Expected matching (N, {VISUAL}) arrays, got {s_tgt.shape} and {s_ref.shape}')
    if not np.isfinite(s_tgt).all() or not np.isfinite(s_ref).all():
        raise ValueError('Non-finite attention scores')

    bmask = build_bias_mask() if bias_mask is None else np.asarray(bias_mask, dtype=bool)
    if bmask.shape != (VISUAL,):
        raise ValueError(f'bias_mask must have shape ({VISUAL},)')
    n_non_bias = int((~bmask).sum())
    if not (1 <= k <= n_non_bias):
        raise ValueError(f'k={k} out of valid range [1, {n_non_bias}]')

    n = s_tgt.shape[0]
    out = np.empty((n, k), dtype=np.uint16)
    m_ref_counts = np.zeros(n, dtype=np.int32)
    b_tgt_counts = np.zeros(n, dtype=np.int32)
    added_counts = np.zeros(n, dtype=np.int32)

    order_ref = np.argsort(-s_ref, axis=1, kind='stable')
    order_tgt = np.argsort(-s_tgt, axis=1, kind='stable')

    for i in range(n):
        m_ref = int(bmask[order_ref[i, :k]].sum())
        m_ref_counts[i] = m_ref

        ord_tgt = order_tgt[i]
        top_tgt = ord_tgt[:k]
        b_tgt = int(bmask[top_tgt].sum())
        b_tgt_counts[i] = b_tgt

        if b_tgt >= m_ref:
            out[i] = np.sort(top_tgt).astype(np.uint16)
            continue

        added_counts[i] = m_ref - b_tgt
        is_bias_ord = bmask[ord_tgt]
        top_bias_tgt = ord_tgt[is_bias_ord][:m_ref]
        top_non_bias_tgt = ord_tgt[~is_bias_ord][:k - m_ref]
        merged = np.concatenate([top_bias_tgt, top_non_bias_tgt])
        if len(merged) != k or len(np.unique(merged)) != k:
            raise RuntimeError(f'Invalid merged selection at row {i}')
        out[i] = np.sort(merged).astype(np.uint16)

    stats = {
        'count': int(n),
        'k': int(k),
        'bias_positions_total': int(bmask.sum()),
        'bias_positions_per_cam': int(bmask.sum() // CAMERAS),
        'bias_ranker': 'self (L15_priortr_s_last)',
        'quota_source': 'L17_last count m_17 only',
        'mean_l17_bias_quota': round(float(m_ref_counts.mean()), 3),
        'mean_l15_bias_original': round(float(b_tgt_counts.mean()), 3),
        'mean_bias_added_from_l15': round(float(added_counts.mean()), 3),
        'pct_l15_modified': round(float((added_counts > 0).mean() * 100.0), 2),
        'pct_l15_already_ge_l17': round(float((b_tgt_counts >= m_ref_counts).mean() * 100.0), 2),
    }
    return out, stats
