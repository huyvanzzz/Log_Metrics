"""MAP Orthogonal Residual Diversity selection (Eq. 4) via incremental Gram-Schmidt."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from tqdm.auto import tqdm


def _orthonormal_basis(columns: np.ndarray, *, tol: float = 1e-7) -> np.ndarray:
    """Return an orthonormal basis for the column space of `columns` (D, M) in FP32."""
    q_mat, r_mat = np.linalg.qr(columns, mode='reduced')
    diag = np.abs(np.diag(r_mat))
    if diag.size > 0 and np.all(diag > tol):
        return q_mat.astype(np.float32, copy=False)

    u_mat, s_vals, _ = np.linalg.svd(columns, full_matrices=False)
    keep = s_vals > tol
    return u_mat[:, keep].astype(np.float32, copy=False)


def select_diversity_single(
    scores: np.ndarray,
    visual_embeds: np.ndarray,
    *,
    k: int = 64,
    k0: int = 48,
) -> np.ndarray:
    """Exact MAP Eq. (4) diversity selection on raw FP32 visual_embeds (V, D).

    Visual embeddings are NOT L2-normalized beforehand, preserving original token norms.
    Returns `k` token indices sorted ascending as `uint16`.
    """
    s = np.asarray(scores, dtype=np.float32)
    v = np.asarray(visual_embeds, dtype=np.float32)

    if s.ndim != 1:
        raise ValueError(f'scores must be 1D (V,), got shape {s.shape}')
    if v.ndim != 2:
        raise ValueError(f'visual_embeds must be 2D (V, D), got shape {v.shape}')
    num_tokens = v.shape[0]
    if s.shape[0] != num_tokens:
        raise ValueError(f'scores length {s.shape[0]} != visual_embeds rows {num_tokens}')
    if not (1 <= k0 <= k <= num_tokens):
        raise ValueError(f'Expected 1 <= k0 <= k <= {num_tokens}, got k0={k0}, k={k}')

    r0 = np.argsort(-s, kind='stable')[:k0]
    if k0 == k:
        return np.sort(r0).astype(np.uint16)

    b0 = _orthonormal_basis(v[r0].T)
    if b0.shape[1] > 0:
        residual = v - (v @ b0) @ b0.T
    else:
        residual = v.copy()

    res_sq = np.einsum('ij,ij->i', residual, residual)

    chosen = r0.tolist()
    chosen_mask = np.zeros(num_tokens, dtype=bool)
    chosen_mask[r0] = True

    for _ in range(k - k0):
        cand = s * np.sqrt(np.maximum(res_sq, 0.0))
        cand[chosen_mask] = -1.0
        nxt = int(np.argmax(cand))

        chosen.append(nxt)
        chosen_mask[nxt] = True

        u = residual[nxt]
        norm_u = float(np.linalg.norm(u))
        if norm_u > 1e-8:
            q = u / norm_u
            proj = residual @ q
            residual = residual - proj[:, None] * q[None, :]
            res_sq = np.maximum(res_sq - proj * proj, 0.0)

    return np.sort(np.asarray(chosen, dtype=np.uint16))


def select_diversity_all(
    p_star: np.ndarray,
    frame_indices: np.ndarray,
    reader,
    *,
    k: int = 64,
    k0: int = 48,
) -> np.ndarray:
    """Compute QCTS_div64 selections for all samples, reading each unique frame once."""
    p_arr = np.asarray(p_star, dtype=np.float32)
    fidx = np.asarray(frame_indices, dtype=np.int64)

    if p_arr.ndim != 2:
        raise ValueError(f'p_star must be 2D (N, V), got shape {p_arr.shape}')
    if fidx.ndim != 1 or fidx.shape[0] != p_arr.shape[0]:
        raise ValueError(f'frame_indices must have shape ({p_arr.shape[0]},), got {fidx.shape}')

    n, visual = p_arr.shape
    out = np.empty((n, k), dtype=np.uint16)

    by_frame: dict[int, list[int]] = defaultdict(list)
    for sample_idx, frame_id in enumerate(fidx.tolist()):
        by_frame[int(frame_id)].append(sample_idx)

    for frame_id in tqdm(sorted(by_frame.keys()), desc='QCTS_div64', unit='frame'):
        raw = np.asarray(reader[frame_id], dtype=np.float32)
        visual_embeds = raw.reshape(-1, raw.shape[-1])
        if visual_embeds.shape[0] != visual:
            raise ValueError(
                f'Frame {frame_id} visual token count {visual_embeds.shape[0]} != {visual}'
            )
        for sample_idx in by_frame[frame_id]:
            out[sample_idx] = select_diversity_single(
                p_arr[sample_idx],
                visual_embeds,
                k=k,
                k0=k0,
            )

    return out
