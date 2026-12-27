"""Token-level Farthest Point Sampling (T-FPS) ported from Prune2Drive."""
from typing import Sequence

import torch
import torch.nn.functional as F


def farway_point_sampling(hidden_states: torch.Tensor, k: int, *, generator: torch.Generator | None = None) -> torch.Tensor:
    """Select k diverse visual tokens via cosine-distance T-FPS (Prune2Drive modeling_llama.py).

    1. Build pairwise cosine distance matrix D_ij = 1 - cos(h_i, h_j) with diag = +inf.
    2. Initialize with the most isolated token: argmax_i min_j D_ij.
    3. Iteratively add the token maximizing min_{s in S} D_{i, s} until k tokens are selected.

    Returns:
        1D LongTensor of length k containing selected token indices in [0, N - 1].
    """
    states = hidden_states[0] if hidden_states.ndim == 3 else hidden_states
    if states.ndim != 2:
        raise ValueError(f'Expected 2D or 3D hidden_states, got shape {tuple(hidden_states.shape)}')
    n = states.shape[0]
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=states.device)
    if k >= n:
        return torch.arange(n, dtype=torch.long, device=states.device)

    # FP16 rounds the default epsilon (1e-12) to zero for an all-zero patch.
    normalized = F.normalize(states, p=2, dim=1, eps=max(torch.finfo(states.dtype).tiny, 1e-12))
    cosine_sim = torch.matmul(normalized, normalized.T)
    distances = 1.0 - cosine_sim
    distances.fill_diagonal_(float('inf'))

    if generator is None:
        current = distances.min(dim=1).values.argmax()
    else:
        current = torch.randint(n, (), device=states.device, generator=generator)
    selected = torch.empty(k, dtype=torch.long, device=states.device)
    selected[0] = current
    nearest = distances.index_select(0, current.view(1))[0]
    nearest.scatter_(0, current.view(1), float('-inf'))
    for i in range(1, k):
        current = nearest.argmax()
        selected[i] = current
        nearest = torch.minimum(nearest, distances.index_select(0, current.view(1))[0])
        nearest.scatter_(0, current.view(1), float('-inf'))
    return selected


def select_tfps_mask(
    hidden_states: torch.Tensor,
    image_map: torch.Tensor,
    per_view_counts: Sequence[int],
    patches_per_view: int,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, list[list[int]]]:
    """Apply T-FPS per view for each sequence in the batch.

    Args:
        hidden_states: [B, L, D] decoder hidden states at layer FASTV_K.
        image_map: [B, L] tensor with visual patch ids in [0, V * P - 1] and -1 for non-visual tokens.
        per_view_counts: Sequence of V integer token budgets [k_0, ..., k_{V-1}].
        patches_per_view: Number of visual tokens per view (729 for SigLIP-SO400M).

    Returns:
        keep_patches: [B, L] bool mask where True marks retained visual tokens.
        retained_counts: list[list[int]] of actual retained token counts per view for each row.
    """
    batch_size, seq_len, _ = hidden_states.shape
    keep_patches = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=hidden_states.device)
    retained_counts: list[list[int]] = []

    for row in range(batch_size):
        row_counts = []
        row_map = image_map[row]
        for view_idx, k in enumerate(per_view_counts):
            lo = view_idx * patches_per_view
            hi = (view_idx + 1) * patches_per_view
            positions = torch.nonzero((row_map >= lo) & (row_map < hi), as_tuple=False).squeeze(-1)
            if positions.numel() == 0 or k <= 0:
                row_counts.append(0)
                continue
            k_eff = min(int(k), int(positions.numel()))
            view_hidden = hidden_states[row, positions, :]
            chosen_local = farway_point_sampling(view_hidden, k_eff, generator=generator)
            chosen_positions = positions[chosen_local]
            keep_patches[row, chosen_positions] = True
            row_counts.append(int(chosen_local.numel()))
        retained_counts.append(row_counts)

    return keep_patches, retained_counts
