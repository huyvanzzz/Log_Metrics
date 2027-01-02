"""Exhaustive integer-grid allocation with validation-only staircase calibration."""
import math
import numpy as np
from . import K7


def grid(name):
    if name == 'discrete_7':
        return np.asarray(K7, dtype=np.int64)
    if name in ('dense_integer', 'log_k_linear'):
        return np.arange(8, 513, dtype=np.int64)
    raise ValueError(name)


def cost_matrix(prompt_length, budgets=K7):
    from internvl_router.flops import physical_tokens, llm_prefill_flops
    prompt = np.asarray(prompt_length)
    k = np.asarray(budgets)
    if prompt.ndim != 1 or not np.isfinite(prompt).all() or (prompt < 1536).any() or not np.equal(prompt, np.floor(prompt)).all():
        raise ValueError('Expected full prompt lengths including 1536 visual tokens')
    return llm_prefill_flops(physical_tokens(prompt[:, None], k[None])) / 1e12


def validate(pred, cost, budgets, feasible=None):
    p, c, k = np.asarray(pred), np.asarray(cost), np.asarray(budgets)
    if p.ndim != 2 or len(p) == 0 or p.shape != c.shape or p.shape[1] != len(k):
        raise ValueError('Invalid policy matrices')
    if k.ndim != 1 or (k[1:] <= k[:-1]).any() or not np.equal(k, np.floor(k)).all() or (k < 8).any() or (k > 512).any():
        raise ValueError('Invalid integer grid')
    if not np.isfinite(p).all() or not np.isfinite(c).all() or (c < 0).any() or (np.diff(c, axis=1) < 0).any():
        raise ValueError('Nonfinite predictions or invalid cost')
    f = np.ones(p.shape, dtype=bool) if feasible is None else np.asarray(feasible, bool)
    if f.shape != p.shape or not f.any(1).all():
        raise ValueError('Every QA must have at least one feasible candidate')
    return p, c, k, f


def choose(pred, cost, lam, budgets=K7, feasible=None):
    p, c, _, f = validate(pred, cost, budgets, feasible)
    if not np.isfinite(lam) or lam < 0:
        raise ValueError('Lambda must be finite and nonnegative')
    return np.where(f, p.astype('float64') + lam*c, np.inf).argmin(1)


def calibrate(pred, cost, target, budgets=K7, *, mode='mean_k', feasible=None, iterations=80):
    """No labels accepted. Best sampled feasible plateau, not exact constrained optimum."""
    p, c, k, f = validate(pred, cost, budgets, feasible)
    if mode not in ('mean_k', 'mean_prefill_tflops') or not np.isfinite(target) or target <= 0:
        raise ValueError('Invalid calibration target/mode')
    seen = []
    def probe(lam):
        idx = choose(p, c, lam, k, f)
        mean_k, mean_cost = float(k[idx].mean()), float(c[np.arange(len(c)), idx].mean())
        value = mean_k if mode == 'mean_k' else mean_cost
        item = dict(lam=float(lam), mean_k=mean_k, mean_cost=mean_cost, value=value)
        seen.append(item)
        return item
    zero = probe(0.)
    lo, hi = 1e-12, 1.
    low, high = probe(lo), probe(hi)
    while low['value'] <= target and lo > 1e-30:
        lo /= 100
        low = probe(lo)
    while high['value'] > target and hi < 1e30:
        hi *= 100
        high = probe(hi)
    bracketed = low['value'] >= target >= high['value']
    if bracketed:
        for _ in range(iterations):
            mid = math.exp((math.log(lo)+math.log(hi))/2)
            trial = probe(mid)
            if trial['value'] > target:
                lo, low = mid, trial
            else:
                hi, high = mid, trial
    valid = [x for x in seen if x['value'] <= target]
    if not valid:
        raise ValueError(f'No feasible budget <= {target}; smallest probed value {high["value"]}')
    best = max(valid, key=lambda x: (x['value'], -x['lam']))
    return dict(best, target=float(target), mode=mode, source='validation',
                bracketed=bool(bracketed), bracket=[low, high], iterations=iterations if bracketed else 0,
                deviation=best['value']-float(target), exact=bool(best['value'] == target),
                zero_lambda=zero, rule='largest_sampled_feasible_plateau')
