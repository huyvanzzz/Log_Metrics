"""DriveMM MVPruner, adapted from CHD-ZhanwenLiu-Group/MVPruner (53ecc44).

Select independently per question and per view. Budgets are floored and
clamped per view, so the two sequence lengths may vary within a batch.
"""
import torch
from torch.nn import functional as F

from . import VIEWS


def _shares(values):
    values = values.float()
    high = values.amax(-1, keepdim=True)
    return ((values - high) / (high - values.amin(-1, keepdim=True) + 1e-5)).softmax(-1)


def _budget(capacities, ratios):
    return torch.minimum((capacities * ratios).floor().long().clamp_min(1), capacities)


def stage1(features, questions, valid, ratio):
    """Shared [4,N,D] projected frame, [B,Q,D] text embeddings. Return a [B,4*N] mask and quotas."""
    views, patches, dim = features.shape
    if views != VIEWS or patches < 2 or questions.shape[2] != dim or not 0 < ratio <= 1:
        raise ValueError('Expected four views with matching embeddings and a valid keep ratio')
    if valid.dtype != torch.bool or valid.shape != questions.shape[:2] or not valid.any(1).all():
        raise ValueError('Each question must have at least one valid query')
    unit = F.normalize(features, dim=-1)
    distances = 1 - unit @ unit.transpose(1, 2)
    distances.diagonal(dim1=1, dim2=2).fill_(torch.inf)
    diversity = distances.amin(-1).mean(-1)
    budgets = _budget(torch.full_like(diversity, patches, dtype=torch.long), ratio * views * _shares(diversity))

    # The official DriveMM CCTS score is the average raw dot product across instruction tokens.
    dots = torch.einsum('vnd,bqd->bvnq', features, questions)
    relevance = torch.stack([row[..., mask].mean(-1) for row, mask in zip(dots, valid, strict=True)])
    if not (torch.isfinite(diversity).all() and torch.isfinite(relevance).all()):
        raise FloatingPointError('Non-finite diversity or query score')
    selected = torch.zeros_like(relevance, dtype=torch.bool)
    chosen = relevance.argmax(-1)
    selected.scatter_(-1, chosen[..., None], True)
    view_ids = torch.arange(views, device=features.device)
    seed = chosen
    nearest = distances[view_ids, chosen]
    for step in range(1, int(budgets.max())):
        next_scores = (nearest * relevance).masked_fill(selected, -torch.inf)
        chosen = next_scores.argmax(-1)
        # Finished views must retain their earlier selections even on a tie.
        chosen = torch.where(step < budgets, chosen, seed)
        selected.scatter_(-1, chosen[..., None], True)
        nearest = torch.minimum(nearest, distances[view_ids, chosen])
    return selected.flatten(1), budgets.expand(len(questions), -1)


def stage2(scores, visual_ids, patches, ratio):
    """Question attention and original patch IDs in compacted sequence order, -1 for non-patches."""
    camera = visual_ids // patches
    by_view = camera[:, None, :] == torch.arange(VIEWS, device=scores.device)[None, :, None]
    counts = by_view.sum(-1)
    if (counts == 0).any() or not torch.isfinite(scores[visual_ids >= 0]).all():
        raise ValueError('Every view needs finite patch scores after stage 1')
    means = scores[:, None, :].masked_fill(~by_view, 0).float().sum(-1) / counts
    proportions = counts.float() / counts.sum(-1, keepdim=True)
    budgets = _budget(counts, ratio * (1 + _shares(means) - proportions))
    # Stable order resolves equal scores by the original patch index.
    order = scores[:, None, :].masked_fill(~by_view, -torch.inf).argsort(dim=-1, descending=True, stable=True)
    ranks = torch.arange(scores.size(1), device=scores.device)
    keep = torch.zeros_like(by_view).scatter_(2, order, ranks < budgets[..., None])
    return keep.any(1), budgets
