"""Prune2Drive entropy-importance fusion, token budget conversion, and MAPLM objective."""
import math
from typing import Sequence

from . import ALPHA, NUM_VIEWS, PATCHES_PER_VIEW, PENALTY_WEIGHT, RETENTION_RATIO, REWARD_WEIGHT, TOTAL_VISUAL_TOKENS


def normalize_entropy(entropy_sum: Sequence[float]) -> list[float]:
    """Normalize per-view entropy sums so they sum to 1.0, matching Prune2Drive."""
    values = [float(x) for x in entropy_sum]
    if not values:
        raise ValueError('entropy_sum must be non-empty')
    if any(x < 0 for x in values):
        raise ValueError(f'entropy_sum values must be non-negative, got {values}')
    total = sum(values)
    if total <= 0.0:
        return [1.0 / len(values)] * len(values)
    return [x / total for x in values]


def compute_fastv_r(
    entropy_sum: Sequence[float],
    view_importance: Sequence[float],
    *,
    alpha: float = ALPHA,
    retention_ratio: float = RETENTION_RATIO,
) -> list[float]:
    """Optional frame-dependent entropy experiment.

    Formula:
        entropy_sums = [x / sum(entropy_sum) for x in entropy_sum]
        fused_metric = [alpha * x + (1 - alpha) * y for x, y in zip(entropy_sums, view_importance)]
        fastv_r = [x * retention_ratio * len(fused_metric) for x in fused_metric]
    """
    if len(entropy_sum) != len(view_importance):
        raise ValueError(
            f'entropy_sum length ({len(entropy_sum)}) must match view_importance length ({len(view_importance)})'
        )
    if not entropy_sum:
        raise ValueError('Expected at least one view')
    entropy_sums = normalize_entropy(entropy_sum)
    fused_metric = [
        alpha * x + (1.0 - alpha) * float(y)
        for x, y in zip(entropy_sums, view_importance)
    ]
    num_views = len(fused_metric)
    return [x * retention_ratio * num_views for x in fused_metric]


def compute_view_token_counts(
    fastv_r: Sequence[float],
    patches_per_view: int = PATCHES_PER_VIEW,
    *,
    min_tokens: int = 1,
) -> list[int]:
    """Convert per-view retention ratios fastv_r into integer token counts int(N * r)."""
    counts = []
    for r in fastv_r:
        k = int(patches_per_view * float(r))
        k = max(min_tokens, min(patches_per_view, k))
        counts.append(k)
    return counts


def budget_for_ratio(pruning_ratio: float, depth: int = 32, cut: int = 1) -> int:
    """Match a target mean visual token count across all decoder layers."""
    if not 0 <= cut < depth or not 0 <= pruning_ratio <= 1:
        raise ValueError('Invalid pruning ratio or decoder layer')
    budget = round(TOTAL_VISUAL_TOKENS * (depth * (1 - pruning_ratio) - cut) / (depth - cut))
    if not 1 <= budget <= TOTAL_VISUAL_TOKENS:
        raise ValueError('Target cannot be reached at this pruning layer')
    return budget


def allocate_view_tokens(weights: Sequence[float], budget: int) -> list[int]:
    """Apportion a fixed test budget by largest remainder, breaking ties in P1 order."""
    total = sum(weights)
    if (len(weights) != NUM_VIEWS or not math.isfinite(total) or total <= 0
            or any(w < 0 for w in weights) or not 1 <= budget <= PATCHES_PER_VIEW):
        raise ValueError('Expected positive total weight and a valid test budget')
    quotas = [budget * (w / total) for w in weights]
    counts = [math.floor(q) for q in quotas]
    order = sorted(range(NUM_VIEWS), key=lambda i: quotas[i] - counts[i], reverse=True)
    for i in order[:budget - sum(counts)]:
        counts[i] += 1
    return counts


def token_plan(weights: Sequence[float], *, budget: int | None = None,
               entropy: Sequence[float] | None = None, alpha: float = ALPHA,
               retention_ratio: float = RETENTION_RATIO) -> list[int]:
    """Search with raw weights. Only benchmark plans have a fixed budget."""
    total = sum(weights)
    if (len(weights) != NUM_VIEWS or not math.isfinite(total) or total <= 0
            or any(not math.isfinite(w) or w < 0 for w in weights)):
        raise ValueError('Expected four finite nonnegative weights with positive sum')
    if budget is not None:
        if entropy is not None:
            normalized = [w / total for w in weights]
            weights = compute_fastv_r(entropy, normalized, alpha=alpha, retention_ratio=retention_ratio)
        return allocate_view_tokens(weights, budget)
    if entropy is None:
        ratios = [w * retention_ratio * NUM_VIEWS for w in weights]
    else:
        ratios = compute_fastv_r(entropy, weights, alpha=alpha, retention_ratio=retention_ratio)
    return compute_view_token_counts(ratios)


def compute_objective(
    accuracy: float,
    view_importance: Sequence[float],
    *,
    reward_weight: float = REWARD_WEIGHT,
    penalty_weight: float = PENALTY_WEIGHT,
) -> dict[str, float]:
    """Compute M(w) = Accuracy - penalty_weight * sum(w_i) with Accuracy in [0, 1]."""
    weights = [float(w) for w in view_importance]
    if len(weights) != NUM_VIEWS:
        raise ValueError(f'Expected {NUM_VIEWS} view importance weights, got {len(weights)}')
    if not (0.0 <= float(accuracy) <= 1.0):
        raise ValueError(f'QNS accuracy must be in [0, 1], got {accuracy}')
    sum_w = sum(weights)
    penalty = penalty_weight * sum_w
    objective = reward_weight * float(accuracy) - penalty
    return {
        'accuracy': float(accuracy),
        'sum_view_importance': sum_w,
        'penalty': penalty,
        'objective': objective,
    }
