"""CPU-only empirical threshold calibration shared by sampling and Kaggle."""

import numpy as np


def choose_oracle(delta, desired_mean_k, k_values):
    """Search empirical threshold breakpoints for the closest attainable mean K."""
    budgets = np.asarray(k_values)
    if (delta.ndim != 2 or delta.shape[1] != len(budgets) or not len(delta)
            or not np.isfinite(delta).all() or not budgets[0] <= desired_mean_k <= budgets[-1]):
        raise ValueError('Oracle requires finite [QA, K] deltas and a valid mean token budget')
    cutoffs = np.unique(np.clip(delta, 0, -np.log(np.finfo(float).tiny)))

    def at(cutoff):
        eligible = delta <= cutoff
        index = np.where(eligible.any(axis=1), eligible.argmax(axis=1), len(budgets) - 1)
        return index, eligible.any(axis=1)

    low, high = 0, len(cutoffs)
    while low < high:
        mid = (low + high) // 2
        if budgets[at(cutoffs[mid])[0]].mean() > desired_mean_k:
            low = mid + 1
        else:
            high = mid
    candidates = cutoffs[np.unique(np.clip([low - 1, low], 0, len(cutoffs) - 1))]
    best = None
    for proposed in candidates:
        tau = float(np.exp(-proposed))
        cutoff = -np.log(tau)
        while cutoff < proposed:
            tau = float(np.nextafter(tau, 0))
            cutoff = -np.log(tau)
        indices, passed = at(cutoff)
        selected = budgets[indices]
        mean = float(selected.mean())
        key = (abs(mean - desired_mean_k), mean)
        if best is None or key < best[0]:
            ratio = np.exp(-np.maximum(delta[np.arange(len(delta)), indices], 0))
            best = (key, selected, dict(tau=tau, mean_k=mean, fallback_count=int((~passed).sum()),
                                        mean_confidence_ratio=float(ratio.mean()),
                                        histogram={str(k): int((selected == k).sum()) for k in budgets}))
    return best[1:]
