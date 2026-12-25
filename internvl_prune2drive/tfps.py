"""Temporal farthest point sampling of all camera views at once.

Same greedy rule as the sequential T-FPS of Prune2Drive (official code and origin/duong-ablation): distance
1 - cosine in the dtype of the features, diagonal +inf, start at the most isolated token, then repeatedly take the
token whose smallest distance to the chosen set is largest. The views run together in one batch and no value is read
back to the host, so on a GPU the loop never waits.
"""
import torch
from torch.nn import functional as F


def farthest_point_sampling(features, counts):
    """features [G, N, C]; for every group the first counts[g] picks, in selection order."""
    groups, tokens, _ = features.shape
    if len(counts) != groups or not all(1 <= c <= tokens for c in counts):
        raise ValueError(f'counts {counts} do not fit {groups} views of {tokens} tokens')
    normalized = F.normalize(features, p=2, dim=-1)
    distance = 1 - normalized @ normalized.transpose(1, 2)
    distance.diagonal(dim1=1, dim2=2).fill_(float('inf'))
    group = torch.arange(groups, device=features.device)
    current = distance.min(dim=2).values.argmax(1)                    # most isolated token of every view
    picked = [current]
    nearest = distance[group, current]
    nearest[group, current] = float('-inf')
    for _ in range(max(counts) - 1):
        current = nearest.argmax(1)
        picked.append(current)
        nearest = torch.minimum(nearest, distance[group, current])
        nearest[group, current] = float('-inf')                       # a chosen token is never chosen again
    order = torch.stack(picked, 1)
    return [order[g, :count] for g, count in enumerate(counts)]


def select_views(visual, counts):
    """visual [B, views * n, C] in image order, `counts` per view. Returns [B, sum(counts)] visual ids, ascending."""
    batch, total, channels = visual.shape
    views = len(counts)
    if total % views:
        raise ValueError('visual tokens must split evenly over the views')
    per_view = total // views
    picked = farthest_point_sampling(visual.reshape(batch * views, per_view, channels), list(counts) * batch)
    return torch.stack([torch.cat([picked[b * views + v] + v * per_view for v in range(views)]).sort().values
                        for b in range(batch)])
