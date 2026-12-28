"""PruneSID (ICLR 2026), Dyn version, on the projected features of one frame (all cameras together). CPU.

Our own implementation of the steps of the released Qwen2-VL variant (github.com/ZhengyaoFang/PruneSID, prunesid_qwen/modeling_qwen2_vl.py):
  1. PCA of sigmoid(features), the tokens as variables; every token joins the component with its largest |loading|;
  2. inside a group, from the largest |loading| down, tokens more similar than the threshold to a kept one are dropped;
  3. every group gets 1 token + a share in proportion to its survivors, at most 5 * ceil(N / 64) while the limits allow N;
  4. the survivors of a group are taken in the order of step 2, then (only when they run out) the dropped ones by |loading|.
Decided differently from that code: the mean similarity is the paper's Eq. 4 (the code averages the upper triangle WITH its zero half),
and the kept tokens stay in image order for every budget. The per-image budget (paper Sec. 3.4, Eq. 7: more tokens for a more varied image)
is not in the released code; `dynamic_budgets` follows the formula, and the budget of a frame replaces N in every step.
"""
import math

import numpy as np
import torch
from torch.nn import functional as F


def similarity_mean(features):
    """Eq. 4: mean cosine similarity over all pairs i < j."""
    unit = F.normalize(torch.as_tensor(features).double(), dim=-1)
    count, total = len(unit), unit.sum(0)
    return float((total @ total - unit.square().sum()) / (count * (count - 1)))


def dynamic_budgets(similarities, questions, target):
    """N' = round(scale * (1 - similarity)) per frame, with the scale that brings the mean over the questions closest to `target`.
    `questions`: number of questions of every frame. Returns (budgets, scale)."""
    varied = 1.0 - np.asarray(similarities, dtype=np.float64)
    if not (np.isfinite(varied) & (varied > 0)).all():
        raise ValueError('the mean similarities must be below 1')
    budgets = lambda scale: np.rint(scale * varied).astype(np.int64)                                       # noqa: E731
    mean = lambda scale: float(np.average(budgets(scale), weights=questions))                              # noqa: E731
    low, high = 0.0, 2.0 * (target + 1) / varied.min()
    for _ in range(100):
        middle = (low + high) / 2
        low, high = (middle, high) if mean(middle) < target else (low, middle)
    scale = min((low, high), key=lambda s: abs(mean(s) - target))
    return budgets(scale), scale


def components(features, count, seed):
    """|loadings| [tokens, count] of the randomised PCA, with its own seed: the global random state is left as it was."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return torch.pca_lowrank(torch.sigmoid(features).T, q=count)[2].abs()


def suppress(similarity, strength, threshold):
    """Positions kept in a group, strongest first; a kept token removes the ones more similar to it than `threshold`."""
    left, kept = strength.copy(), []
    while left.max(initial=0) > 0:
        best = int(left.argmax())
        kept.append(best)
        left[similarity[best] > threshold] = 0
        left[best] = 0
    return kept


def quotas(members, survivors, budget):
    """Tokens per group, `budget` in total."""
    if int(members.sum()) < budget:
        raise ValueError(f'{int(members.sum())} tokens cannot fill a budget of {budget}')
    lower = members.clamp(max=1)
    upper = torch.minimum(survivors, members).clamp(max=5 * math.ceil(budget / 64))
    while int(upper.sum()) < budget:
        upper = torch.minimum(upper + 1, members)
    share = ((survivors / survivors.sum()).cumsum(0) * (budget - int(lower.sum()))).round().long()
    counts = torch.minimum(share.diff(prepend=share.new_zeros(1)) + lower, upper)
    for group in survivors.argsort(descending=True, stable=True).tolist():
        counts[group] += min(int(upper[group] - counts[group]), budget - int(counts.sum()))
    return counts


def select_frame(features, budget, seed, similarity=None):
    """`budget` token ids of one frame, increasing. `features` [tokens, hidden]; `similarity`: its `similarity_mean` when already known."""
    x = torch.as_tensor(features).float()
    similarity = similarity_mean(x) if similarity is None else similarity
    loadings = components(x, max(budget // 4, 4), seed)
    group = loadings.argmax(1)
    unit = F.normalize(x, dim=-1)
    cosine = (unit @ unit.T).numpy()
    threshold = max(budget / (len(x) / 18), 1) * similarity
    order, members, survivors = [], [], []
    for g in range(loadings.shape[1]):
        ids = torch.where(group == g)[0].numpy()
        strength = loadings[ids, g].numpy()
        kept = suppress(cosine[np.ix_(ids, ids)], strength, threshold)
        rest = [i for i in np.argsort(-strength, kind='stable') if i not in set(kept)]
        order.append(ids[kept + rest])
        members.append(len(ids))
        survivors.append(len(kept))
    counts = quotas(torch.tensor(members), torch.tensor(survivors), budget).tolist()
    return np.sort(np.concatenate([ids[:count] for ids, count in zip(order, counts)]))
