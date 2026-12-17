"""Comparison of attention measured here with the rows of the official-test export (numpy only)."""
import numpy as np
from .config import MAX_RELATIVE_L1, MIN_TOP_K_OVERLAP, VERIFY_TOP_K


def top_k(values, k):
    """Positions of the K largest scores per row (stable descending order, ties to the source order), as sets of ints."""
    order = np.argsort(-np.asarray(values), axis=1, kind='stable')[:, :k]
    return [set(row.tolist()) for row in order]


def compare(got, expected, *, k=VERIFY_TOP_K):
    got, expected = np.asarray(got, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if got.shape != expected.shape or got.ndim != 2:
        raise ValueError(f'Shapes differ: {got.shape} vs {expected.shape}')
    if not (np.isfinite(got).all() and np.isfinite(expected).all()):
        raise ValueError('Non-finite attention')
    difference = np.abs(got - expected)
    relative = difference.sum(1) / expected.sum(1)
    overlap = np.array([len(a & b) / k for a, b in zip(top_k(got, k), top_k(expected, k))])
    return dict(rows=int(len(got)), top_k=k, max_abs=float(difference.max()), mean_abs=float(difference.mean()),
                mean_relative_l1=float(relative.mean()), max_relative_l1=float(relative.max()),
                mean_top_k_overlap=float(overlap.mean()), min_top_k_overlap=float(overlap.min()),
                exact_top_k_rows=int((overlap == 1.0).sum()))


def passed(report, *, min_overlap=MIN_TOP_K_OVERLAP, max_relative_l1=MAX_RELATIVE_L1):
    return bool(report['mean_top_k_overlap'] >= min_overlap and report['mean_relative_l1'] <= max_relative_l1)
