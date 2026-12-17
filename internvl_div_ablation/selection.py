"""Exact MAP Eq. (4) Orthogonal Residual Diversity selection for L15_priortr_s & L17_last."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from tqdm.auto import tqdm

CONFIG_NAMES = (
    'L15_priortr_s_div64_k48',
    'L15_priortr_s_div64_k56',
    'L17_last_div64_k48',
    'L17_last_div64_k56',
)

GPU_ASSIGNMENTS: dict[int, tuple[str, ...]] = {
    0: ('L15_priortr_s_div64_k48', 'L15_priortr_s_div64_k56'),
    1: ('L17_last_div64_k48', 'L17_last_div64_k56'),
}

# (config name, score source, k0)
CONFIG_SPECS = (
    ('L15_priortr_s_div64_k48', 'L15_priortr_s', 48),
    ('L15_priortr_s_div64_k56', 'L15_priortr_s', 56),
    ('L17_last_div64_k48', 'L17_last', 48),
    ('L17_last_div64_k56', 'L17_last', 56),
)


def _validate(s: np.ndarray, v: np.ndarray, k: int, k0: int) -> None:
    if s.ndim != 1:
        raise ValueError(f'scores must be 1D (V,), got shape {s.shape}')
    if v.ndim != 2:
        raise ValueError(f'visual_embeds must be 2D (V, D), got shape {v.shape}')
    if s.shape[0] != v.shape[0]:
        raise ValueError(f'scores length {s.shape[0]} != visual_embeds rows {v.shape[0]}')
    if not np.isfinite(s).all():
        raise ValueError('Non-finite scores')
    if not (1 <= k0 <= k <= v.shape[0]):
        raise ValueError(f'Expected 1 <= k0 <= k <= {v.shape[0]}, got k0={k0}, k={k}')


def _orthonormal_basis_np(columns: np.ndarray, *, tol: float = 1e-7) -> np.ndarray:
    """Orthonormal basis for the column space of `columns` (D, M) in FP32."""
    q_mat, r_mat = np.linalg.qr(columns, mode='reduced')
    diag = np.abs(np.diag(r_mat))
    if diag.size > 0 and np.all(diag > tol):
        return q_mat.astype(np.float32, copy=False)
    u_mat, s_vals, _ = np.linalg.svd(columns, full_matrices=False)
    return u_mat[:, s_vals > tol].astype(np.float32, copy=False)


def select_diversity_single(
    scores: np.ndarray,
    visual_embeds: np.ndarray,
    *,
    k: int = 64,
    k0: int = 48,
) -> np.ndarray:
    """Exact MAP Eq. (4) on raw (NOT L2-normalized) FP32 visual_embeds (V, D).

    Step 1: R0 = Top-k0 by score. Step 2: greedily add argmax_i s_i * ||residual_i||
    where residual is the projection onto the orthogonal complement of span(selected).
    Chosen tokens are masked with -inf so signed scores (PriorTR S_last) never re-select.
    Returns `k` indices sorted ascending (original RoPE order) as uint16.
    """
    s = np.asarray(scores, dtype=np.float32)
    v = np.asarray(visual_embeds, dtype=np.float32)
    _validate(s, v, k, k0)
    num_tokens = v.shape[0]

    r0 = np.argsort(-s, kind='stable')[:k0]
    if k0 == k:
        return np.sort(r0).astype(np.uint16)

    b0 = _orthonormal_basis_np(v[r0].T)
    residual = v - (v @ b0) @ b0.T if b0.shape[1] > 0 else v.copy()
    res_sq = np.einsum('ij,ij->i', residual, residual)

    chosen = r0.tolist()
    chosen_mask = np.zeros(num_tokens, dtype=bool)
    chosen_mask[r0] = True

    for _ in range(k - k0):
        cand = s * np.sqrt(np.maximum(res_sq, 0.0))
        cand[chosen_mask] = -np.inf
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

    out = np.asarray(chosen, dtype=np.int64)
    if len(np.unique(out)) != k:
        raise RuntimeError('Duplicate token in diversity selection')
    return np.sort(out).astype(np.uint16)


def _select_diversity_single_torch(s_np: np.ndarray, s_t, v_t, *, k: int, k0: int, tol: float = 1e-7) -> np.ndarray:
    """Same algorithm as `select_diversity_single`, FP32 on GPU. R0 is computed in NumPy for identical ties."""
    import torch

    r0_np = np.argsort(-s_np, kind='stable')[:k0]
    if k0 == k:
        return np.sort(r0_np).astype(np.uint16)
    r0 = torch.from_numpy(r0_np.astype(np.int64)).to(v_t.device)

    cols = v_t[r0].T  # (D, k0)
    q_mat, r_mat = torch.linalg.qr(cols, mode='reduced')
    diag = torch.abs(torch.diagonal(r_mat))
    if diag.numel() > 0 and bool(torch.all(diag > tol)):
        b0 = q_mat
    else:
        u_mat, s_vals, _ = torch.linalg.svd(cols, full_matrices=False)
        b0 = u_mat[:, s_vals > tol]

    residual = v_t - (v_t @ b0) @ b0.T if b0.shape[1] > 0 else v_t.clone()
    res_sq = (residual * residual).sum(dim=-1)

    chosen = r0_np.tolist()
    chosen_mask = torch.zeros(v_t.shape[0], dtype=torch.bool, device=v_t.device)
    chosen_mask[r0] = True

    for _ in range(k - k0):
        cand = s_t * torch.sqrt(torch.clamp(res_sq, min=0.0))
        cand[chosen_mask] = float('-inf')
        nxt = int(torch.argmax(cand).item())
        chosen.append(nxt)
        chosen_mask[nxt] = True

        u = residual[nxt]
        norm_u = float(torch.linalg.norm(u).item())
        if norm_u > 1e-8:
            q = u / norm_u
            proj = residual @ q
            residual = residual - proj.unsqueeze(1) * q.unsqueeze(0)
            res_sq = torch.clamp(res_sq - proj * proj, min=0.0)

    out = np.asarray(chosen, dtype=np.int64)
    if len(np.unique(out)) != k:
        raise RuntimeError('Duplicate token in diversity selection (GPU)')
    return np.sort(out).astype(np.uint16)


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def select_diversity_all(
    scores: np.ndarray,
    frame_indices: np.ndarray,
    reader,
    *,
    k: int = 64,
    k0: int = 48,
    desc: str = 'div64',
    use_gpu: bool = True,
) -> np.ndarray:
    """MAP Eq. (4) selections for all samples (N, V), reading each unique frame once."""
    s_arr = np.asarray(scores, dtype=np.float32)
    fidx = np.asarray(frame_indices, dtype=np.int64)
    if s_arr.ndim != 2:
        raise ValueError(f'scores must be 2D (N, V), got shape {s_arr.shape}')
    if fidx.ndim != 1 or fidx.shape[0] != s_arr.shape[0]:
        raise ValueError(f'frame_indices must have shape ({s_arr.shape[0]},), got {fidx.shape}')
    if not np.isfinite(s_arr).all():
        raise ValueError('Non-finite scores')

    n, visual = s_arr.shape
    out = np.empty((n, k), dtype=np.uint16)
    by_frame: dict[int, list[int]] = defaultdict(list)
    for sample_idx, frame_id in enumerate(fidx.tolist()):
        by_frame[int(frame_id)].append(sample_idx)

    def _load(frame_id: int) -> np.ndarray:
        raw = np.asarray(reader[frame_id], dtype=np.float32)
        ve = raw.reshape(-1, raw.shape[-1])
        if ve.shape[0] != visual:
            raise ValueError(f'Frame {frame_id} visual token count {ve.shape[0]} != {visual}')
        return ve

    if use_gpu and _cuda_available():
        import torch

        device = torch.device('cuda:0')
        with torch.no_grad():
            for frame_id in tqdm(sorted(by_frame), desc=f'{desc} (GPU)', unit='frame'):
                v_t = torch.from_numpy(_load(frame_id)).to(device=device, dtype=torch.float32)
                for sample_idx in by_frame[frame_id]:
                    s_np = s_arr[sample_idx]
                    s_t = torch.from_numpy(s_np).to(device=device, dtype=torch.float32)
                    out[sample_idx] = _select_diversity_single_torch(s_np, s_t, v_t, k=k, k0=k0)
                del v_t
        torch.cuda.empty_cache()
        return out

    for frame_id in tqdm(sorted(by_frame), desc=f'{desc} (CPU)', unit='frame'):
        ve = _load(frame_id)
        for sample_idx in by_frame[frame_id]:
            out[sample_idx] = select_diversity_single(s_arr[sample_idx], ve, k=k, k0=k0)
    return out


def mean_overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Mean |set(a_i) ∩ set(b_i)| over rows."""
    if len(a) == 0:
        return 0.0
    return float(np.mean([len(set(x.tolist()) & set(y.tolist())) for x, y in zip(a, b)]))
