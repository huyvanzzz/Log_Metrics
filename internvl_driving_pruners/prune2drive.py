"""Prune2Drive (CVPR 2026): per-view T-FPS inside the LLM + view-adaptive ratios.

Follows the official code (github.com/MinhaoXiong/Prune2Drive, commit af5b0ec,
transformers/.../llama/modeling_llama.py `farway_point_sampling` and `fastv_forward`):

* selection runs per camera view on the hidden states entering decoder layer `fastv_k`
  (official inference.py uses fastv_k=1);
* distance = 1 - cosine, diagonal = +inf;
* first token = "most isolated" token (argmax over rows of the row minimum), not random;
* then greedily add the token farthest (max of min distance) from the selected set;
* kept tokens are re-sorted into original order and keep original RoPE positions;
* distances are computed in the dtype of the hidden states (FP16 on GPU), as in the official code.
"""
import torch
from torch.nn import functional as F

from .common import TOKENS_PER_VIEW, allocate, view_count


@torch.inference_mode()
def farthest_point_sampling(states, k):
    """Official T-FPS on one view. Returns indices (selection order) into `states`."""
    n = states.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f'k={k} outside 1..{n}')
    normalized = F.normalize(states, p=2, dim=1)  # official: no upcast, same dtype as the hidden states
    dist = 1 - normalized @ normalized.T
    dist.fill_diagonal_(float('inf'))
    selected = torch.zeros(n, dtype=torch.bool, device=states.device)
    result = []
    # find_most_isolated_point: row minimum over all columns, argmax over rows.
    first = int(dist.min(dim=1).values.argmax())
    selected[first] = True
    result.append(first)
    for _ in range(k - 1):
        # find_farthest_point: min distance to the selected set, excluded -> -inf.
        nearest = dist[selected].min(dim=0).values
        nearest[selected] = float('-inf')
        nxt = int(nearest.argmax())
        selected[nxt] = True
        result.append(nxt)
    return torch.tensor(result, dtype=torch.long, device=states.device)


def view_counts(ratios, total, tokens_per_view=TOKENS_PER_VIEW):
    """Per-view kept counts proportional to `ratios`, summing exactly to `total`."""
    return allocate(ratios, total, tokens_per_view, minimum=1)


def make_plan(layer, counts, tokens_per_view=TOKENS_PER_VIEW):
    """Plan callback: keep counts[p] tokens of view p chosen by T-FPS at `layer`."""
    counts = [int(c) for c in counts]

    def select(ctx):
        keep = []
        for row in range(ctx.batch):
            phys, ids = ctx.visual(row)
            views = view_count(int(ids.numel()), tokens_per_view)
            if views != len(counts):
                raise ValueError('counts must have one entry per view (all views must be intact)')
            chosen = []
            for p in range(views):
                mine = (ids // tokens_per_view) == p
                local = farthest_point_sampling(ctx.hidden[row, phys[mine]], counts[p])
                chosen.append(ids[mine][local])
            keep.append(torch.cat(chosen))
        return keep

    return {int(layer): select}
