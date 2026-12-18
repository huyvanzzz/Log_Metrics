"""Pre-LLM Global (G1: V-sink Norm / Outlier, G2: 1st-PCA) & Local (KL/JS) layer-selection metrics.

Pure NumPy: no torch, no model, no GPU. Every function is model-agnostic and works on any
``(..., V)`` visual-token axis, so nothing here hardcodes a particular layer or camera grid.
"""

from __future__ import annotations

import re

import numpy as np

EPS = 1e-10
GLOBAL_NAMES = ('g1_norm', 'g1_outlier', 'g2_pca')
# Same pattern as internvl_map_qcts.qcts.COORD_RE (kept local so this package stays standalone;
# tests/test_lg_probe.py asserts the two stay identical).
COORD_RE = re.compile(r'<c\d+,CAM_[A-Z_]+,\d+\.\d+,\d+\.\d+>')


def compute_frame_global_scores(
    visual_embeds: np.ndarray,
    *,
    outlier_z: float = 2.0,
    pca_iters: int = 10,
) -> dict[str, np.ndarray]:
    """Compute model-agnostic pre-LLM global token scores on raw visual_embeds (V, D).

    Returns dict with FP32 1D arrays of shape (V,):
      - `g1_norm`: L2 norm ||v_i||_2 (When Sinks Help or Hurt, ECCV 2026)
      - `g1_outlier`: binary indicator 1[||v_i||_2 > mean + outlier_z * std]
      - `g2_pca`: |v_centered_i . u_1| where u_1 is 1st PC via deterministic Power Iteration (StepVAR, ICMR 2026)
    """
    v = np.asarray(visual_embeds, dtype=np.float32)
    if v.ndim != 2:
        v = v.reshape(-1, v.shape[-1])
    if not np.isfinite(v).all():
        raise ValueError('Non-finite visual embeddings')
    if int(pca_iters) < 1:
        raise ValueError(f'pca_iters must be >= 1, got {pca_iters}')
    num_tokens, dim = v.shape

    norms = np.linalg.norm(v, axis=-1).astype(np.float32)
    thresh = float(norms.mean() + outlier_z * norms.std())
    outlier = (norms > thresh).astype(np.float32)

    vc = v - v.mean(axis=0, keepdims=True)
    # Deterministic initialization for reproducible 1st principal component
    rng = np.random.default_rng(0)
    u = rng.standard_normal(dim).astype(np.float32)
    u /= float(np.linalg.norm(u)) + EPS
    for _ in range(int(pca_iters)):
        w = vc.T @ (vc @ u)
        wn = float(np.linalg.norm(w))
        if wn <= EPS:
            break
        u = (w / wn).astype(np.float32)
    pca_score = np.abs(vc @ u).astype(np.float32)

    return dict(g1_norm=norms, g1_outlier=outlier, g2_pca=pca_score)


def l1_normalize_rows(x: np.ndarray, *, eps: float = EPS) -> np.ndarray:
    """FP32 `x / (sum(x) + eps)` along the last axis (P_last rows sum to <= 1 visual mass)."""
    arr = np.asarray(x, dtype=np.float32)
    return arr / (arr.sum(axis=-1, keepdims=True) + eps)


def compute_local_divergences(
    p_raw: np.ndarray,
    q_raw: np.ndarray,
    *,
    eps: float = EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute KL(P_hat || Q_hat) and JS(P_hat || Q_hat) on shape (..., V)."""
    p_hat = l1_normalize_rows(p_raw, eps=eps)
    q_hat = l1_normalize_rows(q_raw, eps=eps)
    kl = np.sum(p_hat * np.log((p_hat + eps) / (q_hat + eps)), axis=-1).astype(np.float32)
    m = 0.5 * (p_hat + q_hat)
    js = (
        0.5 * np.sum(p_hat * np.log((p_hat + eps) / (m + eps)), axis=-1)
        + 0.5 * np.sum(q_hat * np.log((q_hat + eps) / (m + eps)), axis=-1)
    ).astype(np.float32)
    return kl, js


def global_curve(p_raw: np.ndarray, g: np.ndarray, *, eps: float = EPS) -> np.ndarray:
    """Global layer curve `sum_i P_hat_i^(l) * g_i`: p_raw (N, L, V), g (N, V) -> (N, L) FP32."""
    p_hat = l1_normalize_rows(p_raw, eps=eps)
    g_arr = np.asarray(g, dtype=np.float32)
    if g_arr.shape != (p_hat.shape[0], p_hat.shape[-1]):
        raise ValueError(f'g must have shape {(p_hat.shape[0], p_hat.shape[-1])}, got {g_arr.shape}')
    return np.einsum('nlv,nv->nl', p_hat, g_arr, optimize=True).astype(np.float32)


def minmax_per_sample(x: np.ndarray, *, eps: float = EPS) -> np.ndarray:
    """Min-max normalize each sample's L-layer curve (N, L) into [0, 1].

    A flat curve (range <= eps) carries no layer preference, so it maps to all ones; otherwise
    it would zero the fused product and silently force argmax to layer 0.
    """
    arr = np.asarray(x, dtype=np.float32)
    mn = arr.min(axis=1, keepdims=True)
    mx = arr.max(axis=1, keepdims=True)
    rng = mx - mn
    out = (arr - mn) / np.where(rng > eps, rng, 1.0)
    return np.where(rng > eps, out, 1.0).astype(np.float32)


def fuse_scores(local_scores: np.ndarray, global_scores: np.ndarray) -> np.ndarray:
    """Parameter-free per-layer product `minmax(local) * minmax(global)`, shape (N, L)."""
    return (minmax_per_sample(local_scores) * minmax_per_sample(global_scores)).astype(np.float32)


def fuse_local_global(local_scores: np.ndarray, global_scores: np.ndarray) -> np.ndarray:
    """Parameter-free geometric fusion: argmax_l (minmax(local) * minmax(global))."""
    return np.argmax(fuse_scores(local_scores, global_scores), axis=1).astype(np.int64)


def histogram_24_layers(
    l_star: np.ndarray,
    is_coord: np.ndarray,
    *,
    num_layers: int = 24,
) -> dict:
    """Build exact 24-layer histogram dictionary (ALL, WITH_COORDS, NO_CAM_TAG)."""
    ls = np.asarray(l_star, dtype=np.int64)
    ic = np.asarray(is_coord, dtype=bool)
    if ls.ndim != 1 or ls.shape != ic.shape:
        raise ValueError(f'l_star and is_coord must be matching 1D arrays, got {ls.shape} and {ic.shape}')
    if ls.size and (ls.min() < 0 or ls.max() >= num_layers):
        raise ValueError(f'l_star outside [0, {num_layers - 1}]')
    n = int(len(ls))
    n_w = int(ic.sum())
    n_n = n - n_w
    layers = {}
    for l in range(num_layers):
        c_all = int((ls == l).sum())
        c_w = int((ls[ic] == l).sum())
        c_n = int((ls[~ic] == l).sum())
        layers[l] = dict(
            all=c_all,
            pct=round(100.0 * c_all / max(1, n), 2),
            with_coords=c_w,
            with_coords_pct=round(100.0 * c_w / max(1, n_w), 2),
            no_cam_tag=c_n,
            no_cam_tag_pct=round(100.0 * c_n / max(1, n_n), 2),
        )
    return dict(
        count=n,
        count_with_coords=n_w,
        count_no_cam_tag=n_n,
        mean_l_star=round(float(ls.mean()), 3) if n else 0.0,
        median_l_star=round(float(np.median(ls)), 1) if n else 0.0,
        with_coords_mean_l_star=round(float(ls[ic].mean()), 3) if n_w else None,
        with_coords_median_l_star=round(float(np.median(ls[ic])), 1) if n_w else None,
        no_cam_tag_mean_l_star=round(float(ls[~ic].mean()), 3) if n_n else None,
        no_cam_tag_median_l_star=round(float(np.median(ls[~ic])), 1) if n_n else None,
        layers=layers,
    )
