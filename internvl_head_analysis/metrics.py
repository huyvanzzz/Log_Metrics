"""CPU-only per-head attention metrics: Visual Mass, Entropy, Spatial Entropy, Positional Bias, KL, Localization."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import label as ndimage_label

from internvl_analysis.localization import _center, _geometry, _inside, bbox_contains_grid_center

from .config import (
    CAMERA_KEYS,
    EPS,
    GRID_SIZE,
    QUERIES,
    SPATIAL_ENTROPY_THRESHOLD,
    TOKENS_PER_CAMERA,
    VISUAL_TOKENS,
    ZERO_MASS_TOL,
)

_CAM_TO_IDX = {cam: idx for idx, cam in enumerate(CAMERA_KEYS)}
_STRUCT_8 = np.ones((3, 3), dtype=np.int32)
_LOG_VISUAL = math.log(float(VISUAL_TOKENS))
_UNIFORM_VAL = 1.0 / float(VISUAL_TOKENS)


def build_bbox_masks(targets: Sequence[dict]) -> Tuple[np.ndarray, np.ndarray, bool, int]:
    """Build (peak_center_mask, inclusive_cell_mask, is_reachable, cell_count) over 1,536 visual tokens."""
    peak_mask = np.zeros(VISUAL_TOKENS, dtype=bool)
    cell_mask = np.zeros(VISUAL_TOKENS, dtype=bool)
    reachable_any = False

    for target in targets:
        width, height, bbox = _geometry(target)
        x1, y1, x2, y2 = [float(v) for v in bbox]
        cam_idx = _CAM_TO_IDX[target['camera']]
        base = cam_idx * TOKENS_PER_CAMERA
        if bbox_contains_grid_center(target):
            reachable_any = True

        cell_w = width / float(GRID_SIZE)
        cell_h = height / float(GRID_SIZE)
        for local_i in range(TOKENS_PER_CAMERA):
            row, col = divmod(local_i, GRID_SIZE)
            if _inside(_center(local_i, width, height), bbox):
                peak_mask[base + local_i] = True
            cx1, cx2 = col * cell_w, (col + 1) * cell_w
            cy1, cy2 = row * cell_h, (row + 1) * cell_h
            if cx2 >= x1 and cx1 <= x2 and cy2 >= y1 and cy1 <= y2:
                cell_mask[base + local_i] = True

    return peak_mask, cell_mask, reachable_any, int(cell_mask.sum())


def compute_spatial_entropy(
    vis_norm_1536: np.ndarray,
    *,
    threshold: float = SPATIAL_ENTROPY_THRESHOLD,
) -> float:
    """CVPR 2025 (seilk/LocalizationHeads) Spatial Entropy over 6 separate 16x16 camera grids.

    Returns NaN when no token exceeds the threshold (flat/dead attention map).
    """
    s = np.asarray(vis_norm_1536, dtype=np.float64).reshape(len(CAMERA_KEYS), GRID_SIZE, GRID_SIZE)
    mean_val = float(s.mean())
    rectified = np.maximum(s - 2.0 * mean_val, 0.0)
    active = rectified > float(threshold)
    if not active.any():
        return float('nan')

    weights: List[float] = []
    for cam_i in range(len(CAMERA_KEYS)):
        cam_mask = active[cam_i]
        if not cam_mask.any():
            continue
        labeled, num_comp = ndimage_label(cam_mask, structure=_STRUCT_8)
        cam_s = s[cam_i]
        for comp_id in range(1, num_comp + 1):
            w = float(cam_s[labeled == comp_id].sum())
            if w > 0.0:
                weights.append(w)

    total = sum(weights)
    if total <= 0.0:
        return float('nan')
    probs = np.asarray(weights, dtype=np.float64) / total
    return float(-np.sum(probs * np.log(probs)))


def _normalize_visual(raw_visual: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (visual_mass [L, H], visual_norm [L, H, 1536], is_zero_mass [L, H]) in float64.

    Dead heads (visual_mass <= ZERO_MASS_TOL) fall back to uniform 1/1536 so they are never
    misclassified as ultra-sharp (entropy=0) or positional-sink (bias=1) heads.
    """
    arr = np.asarray(raw_visual, dtype=np.float64)
    mass = arr.sum(axis=-1)
    is_zero = mass <= ZERO_MASS_TOL
    safe_mass = np.where(is_zero, 1.0, mass)
    norm = arr / safe_mass[..., None]
    if is_zero.any():
        norm = np.where(is_zero[..., None], _UNIFORM_VAL, norm)
    return mass, norm, is_zero


def _token_entropy_norm(vis_norm: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Normalized Shannon entropy H(a) / ln(1536) in [0, 1] with shape [L, H]."""
    p = np.clip(vis_norm, 0.0, 1.0)
    ent = -np.sum(p * np.log(p + eps), axis=-1)
    return np.clip(ent / _LOG_VISUAL, 0.0, 1.0)


def _kl_divergence(p_norm: np.ndarray, q_norm: np.ndarray, eps: float = EPS) -> np.ndarray:
    """KL(P || Q) = sum(P * log((P + eps) / (Q + eps))) with shape [L, H]."""
    p = np.clip(p_norm, 0.0, 1.0)
    q = np.clip(q_norm, 0.0, 1.0)
    kl = np.sum(p * np.log((p + eps) / (q + eps)), axis=-1)
    return np.maximum(kl, 0.0)


class SplitAccumulator:
    """Streaming online accumulator for all 4 per-head metric groups on one dataset split."""

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        *,
        has_localization: bool = False,
        track_spatial: bool = False,
        eps: float = EPS,
        spatial_threshold: float = SPATIAL_ENTROPY_THRESHOLD,
    ):
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.has_localization = bool(has_localization)
        self.track_spatial = bool(track_spatial)
        self.eps = float(eps)
        self.spatial_threshold = float(spatial_threshold)

        shape = (self.num_layers, self.num_heads)
        self.count = 0
        self.reachable_count = 0
        self.spatial_sample_count = 0

        self._mass_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._mass_sq = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._zero_mass_count = {q: np.zeros(shape, dtype=np.int64) for q in QUERIES}
        self._ent_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._ent_sq = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._map_sum = {q: np.zeros((*shape, VISUAL_TOKENS), dtype=np.float64) for q in QUERIES}

        self._kl_sum = {q: np.zeros(shape, dtype=np.float64) for q in ('P_last', 'P_mean')}
        self._kl_sq = {q: np.zeros(shape, dtype=np.float64) for q in ('P_last', 'P_mean')}

        self._peak_hits_all = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._peak_hits_reach = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._in_bbox_norm_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._in_bbox_raw_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._bbox_lift_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}

        self._sp_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._sp_valid = {q: np.zeros(shape, dtype=np.int64) for q in QUERIES}

    def update(
        self,
        raw_visual: Dict[str, np.ndarray],
        *,
        targets: Optional[Sequence[dict]] = None,
        compute_spatial: bool = False,
    ) -> None:
        """Accumulate metrics for a single sample with raw_visual[q] of shape [L, H, 1536]."""
        self.count += 1
        norms: Dict[str, np.ndarray] = {}
        raws: Dict[str, np.ndarray] = {}
        zero_masks: Dict[str, np.ndarray] = {}

        for q in QUERIES:
            raw_arr = np.asarray(raw_visual[q], dtype=np.float64)
            if raw_arr.shape != (self.num_layers, self.num_heads, VISUAL_TOKENS):
                raise ValueError(
                    f'Expected raw_visual[{q!r}] shape {(self.num_layers, self.num_heads, VISUAL_TOKENS)}, got {raw_arr.shape}'
                )
            mass, norm, is_zero = _normalize_visual(raw_arr)
            ent = _token_entropy_norm(norm, eps=self.eps)

            self._mass_sum[q] += mass
            self._mass_sq[q] += mass * mass
            self._zero_mass_count[q] += is_zero.astype(np.int64)
            self._ent_sum[q] += ent
            self._ent_sq[q] += ent * ent
            self._map_sum[q] += norm
            norms[q] = norm
            raws[q] = raw_arr
            zero_masks[q] = is_zero

        for q in ('P_last', 'P_mean'):
            kl = _kl_divergence(norms[q], norms['Q'], eps=self.eps)
            self._kl_sum[q] += kl
            self._kl_sq[q] += kl * kl

        if self.has_localization and targets:
            peak_mask, cell_mask, reachable, cell_count = build_bbox_masks(targets)
            if reachable:
                self.reachable_count += 1
            area_frac = float(cell_count) / float(VISUAL_TOKENS)
            for q in QUERIES:
                peaks = np.argmax(norms[q], axis=-1)
                hits = (peak_mask[peaks] & ~zero_masks[q]).astype(np.float64)
                self._peak_hits_all[q] += hits
                if reachable:
                    self._peak_hits_reach[q] += hits
                in_norm = norms[q][:, :, cell_mask].sum(axis=-1)
                in_raw = raws[q][:, :, cell_mask].sum(axis=-1)
                self._in_bbox_norm_sum[q] += in_norm
                self._in_bbox_raw_sum[q] += in_raw
                self._bbox_lift_sum[q] += in_norm / area_frac

        if self.track_spatial and compute_spatial:
            self.spatial_sample_count += 1
            for q in QUERIES:
                norm_q = norms[q]
                for li in range(self.num_layers):
                    for hi in range(self.num_heads):
                        val = compute_spatial_entropy(norm_q[li, hi], threshold=self.spatial_threshold)
                        if math.isfinite(val):
                            self._sp_sum[q][li, hi] += val
                            self._sp_valid[q][li, hi] += 1

    def finalize(self) -> Dict[str, object]:
        """Return finalized per-query metric arrays and split counts."""
        if self.count == 0:
            raise ValueError('Cannot finalize empty SplitAccumulator')
        n = float(self.count)
        out: Dict[str, object] = {
            'count': self.count,
            'reachable_count': self.reachable_count,
            'spatial_sample_count': self.spatial_sample_count,
        }
        for q in QUERIES:
            mass_mean = self._mass_sum[q] / n
            mass_var = np.maximum(self._mass_sq[q] / n - mass_mean * mass_mean, 0.0)
            ent_mean = self._ent_sum[q] / n
            ent_var = np.maximum(self._ent_sq[q] / n - ent_mean * ent_mean, 0.0)

            mean_map = self._map_sum[q] / n
            mean_map = mean_map / (mean_map.sum(axis=-1, keepdims=True) + self.eps)
            pos_bias = 1.0 - _token_entropy_norm(mean_map, eps=self.eps)

            entry: Dict[str, np.ndarray] = {
                'visual_mass_mean': mass_mean.astype(np.float32),
                'visual_mass_std': np.sqrt(mass_var).astype(np.float32),
                'zero_mass_count': self._zero_mass_count[q].astype(np.int32),
                'token_entropy_mean': ent_mean.astype(np.float32),
                'token_entropy_std': np.sqrt(ent_var).astype(np.float32),
                'positional_bias': pos_bias.astype(np.float32),
                'mean_map': mean_map.astype(np.float32),
            }
            if q in ('P_last', 'P_mean'):
                kl_mean = self._kl_sum[q] / n
                kl_var = np.maximum(self._kl_sq[q] / n - kl_mean * kl_mean, 0.0)
                entry['kl_from_q_mean'] = kl_mean.astype(np.float32)
                entry['kl_from_q_std'] = np.sqrt(kl_var).astype(np.float32)
            if self.has_localization:
                entry['peak_acc_all'] = (self._peak_hits_all[q] / n).astype(np.float32)
                if self.reachable_count > 0:
                    entry['peak_acc_reachable'] = (self._peak_hits_reach[q] / float(self.reachable_count)).astype(np.float32)
                else:
                    entry['peak_acc_reachable'] = np.full((self.num_layers, self.num_heads), np.nan, dtype=np.float32)
                entry['in_bbox_energy_norm'] = (self._in_bbox_norm_sum[q] / n).astype(np.float32)
                entry['in_bbox_energy_raw'] = (self._in_bbox_raw_sum[q] / n).astype(np.float32)
                entry['bbox_lift'] = (self._bbox_lift_sum[q] / n).astype(np.float32)
            if self.track_spatial and self.spatial_sample_count > 0:
                valid = self._sp_valid[q]
                sp_mean = np.where(valid > 0, self._sp_sum[q] / np.maximum(valid, 1), np.nan)
                entry['spatial_entropy_mean'] = sp_mean.astype(np.float32)
                entry['spatial_entropy_valid_count'] = valid.astype(np.int32)
            out[q] = entry
        return out


def _safe_float(val: float, default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else default


def rank_heads(
    *,
    with_coords_summary: Dict[str, object],
    random_test_summary: Dict[str, object],
    layer_ids: Sequence[int],
    query: str = 'P_last',
    top_k: int = 10,
) -> Dict[str, object]:
    """Rank Localization Heads vs Positional-Bias / Sink Heads across all measured (layer, head) pairs."""
    wc = with_coords_summary[query]
    rnd = random_test_summary[query]
    num_layers, num_heads = wc['visual_mass_mean'].shape

    records: List[Dict[str, float]] = []
    for li in range(num_layers):
        layer_id = int(layer_ids[li])
        for hi in range(num_heads):
            peak = _safe_float(wc['peak_acc_reachable'][li, hi], 0.0)
            lift = _safe_float(wc['bbox_lift'][li, hi], 0.0)
            in_norm = _safe_float(wc['in_bbox_energy_norm'][li, hi], 0.0)
            mass = _safe_float(wc['visual_mass_mean'][li, hi], 0.0)
            pos_bias = _safe_float(rnd['positional_bias'][li, hi], 0.0)
            kl = _safe_float(rnd['kl_from_q_mean'][li, hi], 0.0) if 'kl_from_q_mean' in rnd else 0.0
            sp_ent = float(wc['spatial_entropy_mean'][li, hi]) if 'spatial_entropy_mean' in wc else float('nan')

            loc_score = (peak + 0.25 * math.log(max(lift, 1.0))) * (1.0 - pos_bias)
            sink_score = pos_bias / (1.0 + max(kl, 0.0))

            records.append(
                {
                    'layer': layer_id,
                    'layer_axis': li,
                    'head': hi,
                    'kv_group': hi // 2,
                    'peak_acc_reachable': peak,
                    'bbox_lift': lift,
                    'in_bbox_energy_norm': in_norm,
                    'visual_mass': mass,
                    'positional_bias': pos_bias,
                    'kl_from_q': kl,
                    'spatial_entropy': sp_ent,
                    'loc_score': loc_score,
                    'sink_score': sink_score,
                }
            )

    loc_ranked = sorted(records, key=lambda r: (r['loc_score'], r['peak_acc_reachable'], r['bbox_lift']), reverse=True)
    sink_ranked = sorted(records, key=lambda r: (r['sink_score'], r['positional_bias'], -r['kl_from_q']), reverse=True)
    return {
        'query': query,
        'localization_heads': loc_ranked[:top_k],
        'bias_sink_heads': sink_ranked[:top_k],
    }
