"""Label-free monotonic bisection to match sample-weighted Mean K = TARGET_MEAN_K."""
from __future__ import annotations

import numpy as np

from .config import BISECTION_ITERS, K_MAX, K_MIN, TARGET_MEAN_K
from .methods import e_adaprune_k, prunesid_sim_k


def _weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    return float(np.dot(np.asarray(values, dtype=np.float64), w) / w.sum())


def _bisect_monotone(eval_fn, low: float, high: float, weights: np.ndarray, target: float, iters: int) -> dict:
    """Find the parameter in [low, high] whose weighted mean K is closest to target (eval_fn non-decreasing)."""
    def measure(p):
        ks = np.asarray(eval_fn(p), dtype=np.int32)
        return _weighted_mean(ks, weights), ks

    lo_val, lo_ks = measure(low)
    hi_val, hi_ks = measure(high)
    best = min([(abs(lo_val - target), float(low), lo_val, lo_ks), (abs(hi_val - target), float(high), hi_val, hi_ks)],
               key=lambda c: c[0])
    bracketed = lo_val <= target <= hi_val
    lo, hi = float(low), float(high)
    if bracketed:
        for _ in range(int(iters)):
            mid = 0.5 * (lo + hi)
            mk, ks = measure(mid)
            if abs(mk - target) < best[0]:
                best = (abs(mk - target), mid, mk, ks)
            if mk < target:
                lo = mid
            else:
                hi = mid
    err, param, mk, ks = best
    return dict(param=float(param), mean_k=float(mk), target_mean_k=float(target), error=float(err),
                bracketed=bool(bracketed), ks_per_frame=ks)


def calibrate_e_adaprune_tau(cum_energies, frame_weights, *, target_mean_k: float = TARGET_MEAN_K,
                             k_min: int = K_MIN, k_max: int = K_MAX, iters: int = BISECTION_ITERS) -> dict:
    """Calibrate the energy threshold tau in [0, 1] so the sample-weighted Mean K matches target_mean_k."""
    res = _bisect_monotone(lambda tau: [e_adaprune_k(e, tau, k_min=k_min, k_max=k_max) for e in cum_energies],
                           low=0.0, high=1.0, weights=frame_weights, target=target_mean_k, iters=iters)
    res['tau'] = res.pop('param')
    return res


def calibrate_prunesid_scale(sim_means, frame_weights, *, target_mean_k: float = TARGET_MEAN_K,
                             k_min: int = K_MIN, k_max: int = K_MAX, iters: int = BISECTION_ITERS) -> dict:
    """Calibrate the positive scale alpha so the sample-weighted Mean K matches target_mean_k."""
    sims = [float(x) for x in sim_means]
    divs = [max(1.0 - s, 1e-6) for s in sims]
    high = float(k_max / min(divs)) * 1.1
    low = float(k_min / max(divs)) * 0.5
    res = _bisect_monotone(lambda scale: [prunesid_sim_k(s, scale, k_min=k_min, k_max=k_max) for s in sims],
                           low=low, high=high, weights=frame_weights, target=target_mean_k, iters=iters)
    res['scale'] = res.pop('param')
    return res
