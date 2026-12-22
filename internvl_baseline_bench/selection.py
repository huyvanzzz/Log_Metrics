"""Token selection: FastV top-k, plus the MVPruner selectors reused read-only."""
import torch
from internvl_online_pruning.selection import allocate_bounded_budget, stage1_indices, stage2_indices  # noqa: F401


@torch.no_grad()
def fastv_indices(scores, keep):
    """Top-``keep`` visual tokens by last-token attention, in original visual order.

    Ties keep the lower token index first, so the choice is deterministic. Re-sorting the chosen IDs keeps
    their relative order, which keeps causal order and RoPE positions monotonic after compaction.
    """
    if not torch.is_tensor(scores) or scores.ndim != 2 or not scores.is_floating_point() or not all(scores.shape):
        raise ValueError('scores must be a non-empty floating [B,N] tensor')
    if not bool(torch.isfinite(scores).all()):
        raise ValueError('scores contain NaN/Inf')
    if type(keep) is not int or not 1 <= keep <= scores.shape[1]:
        raise ValueError('keep must be an integer within 1..N')
    ranked = scores.argsort(dim=1, descending=True, stable=True)[:, :keep]
    return ranked.sort(dim=1).values
