"""Prune2Drive T-FPS, per camera view.

Same greedy rule as `farway_point_sampling_backup` of the author's DriveLMM-o1 modeling file (issue #3): distance
1 - cosine, start from a random token, then repeatedly take the token whose smallest distance to the chosen set is largest.
Differences: distances are computed in fp32 (the author uses the model dtype), the random start is seeded by
(seed, question row, view) so it does not depend on batching or resuming, and a chosen token cannot be chosen again (the
author's code can repeat identical tokens, which would keep fewer than requested).
"""
import random

import torch
from torch.nn import functional as F


def first_tokens(rows, views, tokens_per_view, seed):
    """[len(rows) * views] start indices, row-major."""
    return torch.tensor([random.Random(f'{seed}:{row}:{view}').randrange(tokens_per_view) for row in rows for view in range(views)],
                        dtype=torch.long)


def farthest_point_sampling(features, counts, first):
    """features [G, N, C]; returns for every group the first counts[g] picks in selection order (all groups run together)."""
    groups, tokens, _ = features.shape
    if len(counts) != groups or not all(1 <= c <= tokens for c in counts) or first.shape != (groups,):
        raise ValueError('counts/first do not match the features')
    normalized = F.normalize(features.float(), p=2, dim=-1)
    distance = 1.0 - normalized @ normalized.transpose(1, 2)
    group = torch.arange(groups, device=features.device)
    current = first.to(features.device)
    picked = [current]
    nearest = distance[group, current].clone()
    nearest[group, current] = float('-inf')
    for _ in range(max(counts) - 1):
        current = nearest.argmax(1)
        picked.append(current)
        nearest = torch.minimum(nearest, distance[group, current])
        nearest[group, current] = float('-inf')
    order = torch.stack(picked, 1)
    return [order[g, :count] for g, count in enumerate(counts)]


def select_views(visual, rows, counts, seed):
    """visual [B, views * n, C] in image order, `rows` the question row of every batch entry, `counts` per view.
    Returns [B, sum(counts)] visual ids in image order."""
    batch, total, channels = visual.shape
    views = len(counts)
    if total % views or len(rows) != batch:
        raise ValueError('visual tokens must split evenly over the views, one row per batch entry')
    per_view = total // views
    picked = farthest_point_sampling(visual.reshape(batch * views, per_view, channels), list(counts) * batch,
                                     first_tokens(rows, views, per_view, seed))
    return torch.stack([torch.cat([picked[b * views + v] + v * per_view for v in range(views)]).sort().values for b in range(batch)])
