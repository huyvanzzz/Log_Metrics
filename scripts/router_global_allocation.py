"""Global allocation for InternVL router targets. Embedded in the Kaggle notebook."""
import heapq
import numpy as np


def validate_budget(budget):
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not 8 <= budget <= 512:
        raise ValueError('BUDGET must be between 8 and 512 tokens per QA')
    return float(budget)


def allocate(delta, budget=64, k_values=(8, 16, 32, 64, 128, 256, 512)):
    """Return ordinal labels and diagnostics for the whole measured train subset."""
    budget = validate_budget(budget)
    k = np.asarray(k_values, dtype=np.int64)
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 2 or not len(delta) or delta.shape[1] != len(k) or not np.isfinite(delta).all():
        raise ValueError('Expected a nonempty finite delta-NLL matrix with one column per K')
    limit = int(budget * len(delta))
    confidence = np.exp(-np.maximum(delta, 0.0))
    # First maximum wins ties in ascending K order.
    labels = confidence.argmax(axis=1)
    price = 0.0
    if k[labels].sum() > limit:
        low, price = 0.0, 1.0
        labels = np.zeros(len(delta), dtype=np.int64)
        for _ in range(60):
            mid = (low + price) / 2
            trial = (confidence - mid * k).argmax(axis=1)
            if k[trial].sum() > limit:
                low = mid
            else:
                price, labels = mid, trial

    remaining = limit - int(k[labels].sum())
    # Rank all affordable improvements by gain per token, including jumps
    # across non-monotone levels. Recompute a row after each accepted upgrade.
    queue = []

    def enqueue(i):
        old = labels[i]
        for new in range(old + 1, len(k)):
            cost = int(k[new] - k[old])
            if cost > remaining:
                break
            gain = confidence[i, new] - confidence[i, old]
            if gain > 0:
                heapq.heappush(queue, (-gain / cost, cost, i, old, new))

    if remaining >= 8 and price > 0:
        for i in range(len(labels)):
            enqueue(i)
    upgrades = 0
    while queue and remaining >= 8:
        _, cost, i, old, new = heapq.heappop(queue)
        if labels[i] == old and cost <= remaining:
            labels[i] = new
            remaining -= cost
            upgrades += 1
            enqueue(i)
    degradation = 1 - confidence[np.arange(len(labels)), labels]
    return labels, dict(token_limit=limit, tokens_used=limit - remaining, unused_tokens=remaining,
                        token_price=price, upgrades=upgrades, mean_degradation=float(degradation.mean()))
