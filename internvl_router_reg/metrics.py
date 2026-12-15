"""Offline metrics of a predicted degradation curve on rows with measured NLL (numpy only).

Every "router" number is the policy `choose(d_hat, cost, lambda)` with lambda calibrated on the same rows so that the mean K
reaches the target (predictions only, no labels). "fixed_k" is the same measurement with one K for all rows, and the gain
compares the router with the fixed-K curve interpolated at the router's own total FLOPs (router overhead included)."""
import numpy as np
from internvl_router.config import K_VALUES
from internvl_router.labels import cvar, degradation
from .config import SWEEP_LAMBDAS
from .policy import K_ARRAY, calibrate_lambda, choose, cost_matrix, flops_summary


def policy_summary(selected, delta, prompt_length, question_tokens, *, cells, with_router=True):
    selected = np.asarray(selected)
    deg = degradation(np.asarray(delta)[np.arange(len(selected)), selected])
    return dict(mean_k=float(K_ARRAY[selected].mean()), deg_pct=float(deg.mean() * 100), cvar95_pct=float(cvar(deg) * 100),
                flops=flops_summary(prompt_length, K_ARRAY[selected], question_tokens, cells=cells, with_router=with_router))


def fixed_curve(delta, prompt_length, question_tokens, *, cells):
    return {str(K_VALUES[j]): policy_summary(np.full(len(delta), j), delta, prompt_length, question_tokens, cells=cells, with_router=False)
            for j in range(len(K_VALUES))}


def gain_vs_fixed(router, fixed):
    """Percent less degradation than the fixed-K curve at the router's total FLOPs (positive = better than a fixed K)."""
    xs = [fixed[str(k)]['flops']['total'] for k in K_VALUES]
    ys = [fixed[str(k)]['deg_pct'] for k in K_VALUES]
    reference = float(np.interp(router['flops']['total'], xs, ys))
    return float(100.0 * (reference - router['deg_pct']) / reference) if reference > 0 else float('nan')


def r2_per_k(d_hat, d):
    d_hat, d = np.asarray(d_hat), np.asarray(d)
    total = ((d - d.mean(0)) ** 2).sum(0)
    return (1.0 - ((d_hat - d) ** 2).sum(0) / np.where(total > 0, total, np.nan)).tolist()


def curve_metrics(d_hat, delta, prompt_length, question_tokens, *, cells, target_mean_k):
    d_hat, delta = np.asarray(d_hat, dtype=np.float64), np.asarray(delta, dtype=np.float64)
    d = degradation(delta)
    cost = cost_matrix(prompt_length)
    calibrated = calibrate_lambda(d_hat, cost, target_mean_k)
    router = policy_summary(calibrated['classes'], delta, prompt_length, question_tokens, cells=cells)
    oracle_cal = calibrate_lambda(d, cost, target_mean_k)
    oracle = policy_summary(oracle_cal['classes'], delta, prompt_length, question_tokens, cells=cells, with_router=False)
    fixed = fixed_curve(delta, prompt_length, question_tokens, cells=cells)
    return dict(rows=int(len(d)), mse=float(((d_hat - d) ** 2).mean()), mse_per_k=((d_hat - d) ** 2).mean(0).tolist(), r2_per_k=r2_per_k(d_hat, d),
                lam=calibrated['lam'], reached=calibrated['reached'], router=router, oracle=oracle, oracle_lam=oracle_cal['lam'],
                fixed_k=fixed, gain_vs_fixed_pct=gain_vs_fixed(router, fixed),
                histogram=np.bincount(calibrated['classes'], minlength=len(K_VALUES)).tolist())


def lambda_sweep(d_hat, delta, prompt_length, question_tokens, *, cells, lambdas=SWEEP_LAMBDAS):
    """Pareto points of the policy over a lambda grid (reporting only)."""
    cost = cost_matrix(prompt_length)
    return [dict(lam=float(lam), **policy_summary(choose(d_hat, cost, lam), delta, prompt_length, question_tokens, cells=cells,
                                                  with_router=True))
            for lam in lambdas]


def oracle_sweep(delta, prompt_length, question_tokens, *, cells, lambdas=SWEEP_LAMBDAS):
    d = degradation(delta)
    cost = cost_matrix(prompt_length)
    return [dict(lam=float(lam), **policy_summary(choose(d, cost, lam), delta, prompt_length, question_tokens, cells=cells,
                                                  with_router=False))
            for lam in lambdas]
