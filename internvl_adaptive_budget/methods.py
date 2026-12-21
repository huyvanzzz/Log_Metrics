"""Per-frame image-only complexity metrics for E-AdaPrune and PruneSID.

Inputs are the *projected* visual tokens (post-projector), because only the projected cache exists. E-AdaPrune
(arXiv 2603.05950) decomposes the vision-encoder output before the projector; this is a documented deviation.
`prunesid_sim_k` follows PruneSID Sec. 3.4, Eq. 7 (arXiv 2603.09480v2): phi = 1 - rho, kept tokens N' proportional to phi,
rho = mean pairwise cosine similarity (Eq. 4). The paper states no constant, clamp or budget matching, so the scale and
the [K_MIN, K_MAX] clamp are ours. Features here are post-projector; the paper does not say which layer it uses.
"""
from __future__ import annotations

import numpy as np

from .config import EPS, K_MAX, K_MIN


def _as_2d_f32(visual_embeds: np.ndarray) -> np.ndarray:
    arr = np.asarray(visual_embeds, dtype=np.float32)
    if arr.ndim != 2:
        arr = arr.reshape(-1, arr.shape[-1])
    if arr.shape[0] < 2 or not np.isfinite(arr).all():
        raise ValueError(f'Expected finite 2D visual embeddings with >=2 tokens, got shape {arr.shape}')
    return arr


def frame_svd_energy(visual_embeds: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact cumulative squared-singular-value energy E(k) and spectral entropy of Z (V, D), no centering.

    Uses the Gram matrix (V x V when V <= D, otherwise D x D) so eigenvalues equal sigma_i^2.
    Returns (cum_energy [min(V, D)] float64, spectral_entropy in nats).
    """
    z = _as_2d_f32(visual_embeds)
    v, d = z.shape
    gram = (z @ z.T).astype(np.float64, copy=False) if v <= d else (z.T @ z).astype(np.float64, copy=False)
    eigvals = np.linalg.eigvalsh(gram)[::-1]
    s2 = np.maximum(eigvals, 0.0)
    total = float(s2.sum())
    if total <= EPS:
        n = len(s2)
        return np.linspace(1.0 / n, 1.0, n, dtype=np.float64), 0.0
    p = s2 / total
    cum = np.cumsum(p)
    cum[-1] = 1.0
    nz = p[p > EPS]
    entropy = float(-(nz * np.log(nz)).sum())
    return cum, entropy


def e_adaprune_k(cum_energy: np.ndarray, tau: float, *, k_min: int = K_MIN, k_max: int = K_MAX) -> int:
    """Minimum k such that cum_energy[k-1] >= tau, clamped to [k_min, k_max]."""
    idx = int(np.searchsorted(cum_energy, float(tau), side='left')) + 1
    return int(max(k_min, min(idx, k_max)))


def _unit_rows(z: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(z, axis=-1, keepdims=True)
    return z / np.maximum(norms, np.float32(1e-12))


def frame_prunesid_sim_mean(visual_embeds: np.ndarray) -> float:
    """PruneSID `sim_mean`: mean strict-upper-triangular cosine similarity of L2-normalised tokens."""
    zn = _unit_rows(_as_2d_f32(visual_embeds))
    sim = (zn @ zn.T).astype(np.float64, copy=False)
    v = sim.shape[0]
    return float(np.triu(sim, k=1).sum() / (v * (v - 1) / 2.0))


def prunesid_sim_k(sim_mean: float, scale: float, *, k_min: int = K_MIN, k_max: int = K_MAX) -> int:
    """Diversity budget: k = clip(round(scale * max(1 - sim_mean, 1e-6)), k_min, k_max)."""
    diversity = max(1.0 - float(sim_mean), 1e-6)
    k = int(round(float(scale) * diversity))
    return int(max(k_min, min(k, k_max)))


def frame_prunesid_nms_count(visual_embeds: np.ndarray, *, num_groups: int = 16, theta_ratio: float = 2.0) -> int:
    """Diagnostic-only PSCA + intra-group NMS survivor count.

    Follows the released code's structure (sigmoid features, low-rank PCA with default centring, group = argmax
    |loading|, greedy NMS at theta_ratio * sim_mean) but not its budget allocation; it only counts survivors.
    """
    z = _as_2d_f32(visual_embeds)
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    a = sig.T - sig.T.mean(axis=0, keepdims=True)  # (D, V); torch.pca_lowrank centres by default
    _, _, vt = np.linalg.svd(a, full_matrices=False)
    loadings = np.abs(vt[:num_groups].T)  # (V, q)
    groups = np.argmax(loadings, axis=1)
    sim = _unit_rows(z) @ _unit_rows(z).T
    thresh = float(theta_ratio * frame_prunesid_sim_mean(z))
    kept = 0
    for g in range(loadings.shape[1]):
        idx = np.flatnonzero(groups == g)
        if idx.size == 0:
            continue
        order = idx[np.argsort(-loadings[idx, g], kind='stable')]
        suppressed = np.zeros(len(order), dtype=bool)
        for i in range(len(order)):
            if suppressed[i]:
                continue
            kept += 1
            if i + 1 < len(order):
                suppressed[i + 1:] |= sim[order[i], order[i + 1:]] > thresh
    return int(kept)
