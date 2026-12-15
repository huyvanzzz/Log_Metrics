"""CDPruner: Conditional Diversity Determinantal Point Process token selection.

Implements the training-free CDPruner algorithm (arXiv:2506.10967):
1. Pairwise visual token cosine similarity kernel L.
2. Instruction relevance r via cosine similarity between normalized visual tokens
   and mean of normalized instruction token embeddings, min-max normalized to r_tilde.
3. Conditional kernel L_tilde = diag(r_tilde) @ L @ diag(r_tilde).
4. Fast greedy MAP inference for DPP (incremental Cholesky updates) to select
   top-k diverse and instruction-relevant visual tokens.
"""
import numpy as np
import torch
from torch.nn import functional as F

from .config import DEFAULT_RELEVANCE_SIGN, PRE_LLM, normalize_layer

# InternVL2.5-2B special token IDs excluded from instruction mean pooling when content tokens exist.
SPECIAL_TOKEN_IDS = frozenset({1, 2, 92542, 92543, 92544, 92545, 92546})


class _StopAtLayer(Exception):
    """Internal control-flow signal to stop LLM forward right after target layer."""


def instruction_positions(row):
    """Return sequence positions of the instruction tokens after the visual block."""
    ids = row['input_ids']
    image_pos = row['image_positions']
    start = int(image_pos[-1]) + 1
    if start >= len(ids):
        raise ValueError('No text tokens after image_positions')
    content = [j for j in range(start, len(ids)) if int(ids[j]) not in SPECIAL_TOKEN_IDS]
    return content if content else list(range(start, len(ids)))


@torch.inference_mode()
def fast_greedy_dpp(kernel, k):
    """Fast exact greedy MAP inference for Determinantal Point Process (FaX).

    Args:
        kernel: Positive semi-definite matrix of shape (N, N) in FP32.
        k: Number of items to select (1 <= k <= N).

    Returns:
        Sorted 1D numpy uint16 array of k unique selected indices.
    """
    n = kernel.shape[0]
    if k < 1 or k > n:
        raise ValueError(f'k={k} out of bounds for N={n}')
    cis = torch.zeros((k, n), dtype=kernel.dtype, device=kernel.device)
    di2s = torch.diagonal(kernel).clone()
    selected = []
    selected_mask = torch.zeros(n, dtype=torch.bool, device=kernel.device)

    first = int(torch.argmax(di2s).item())
    selected.append(first)
    selected_mask[first] = True

    for step in range(1, k):
        t = step - 1
        prev = selected[-1]
        d_prev = torch.sqrt(torch.clamp(di2s[prev], min=1e-12))
        if t > 0:
            e = (kernel[:, prev] - torch.matmul(cis[:t, prev], cis[:t, :])) / d_prev
        else:
            e = kernel[:, prev] / d_prev
        cis[t, :] = e
        di2s = di2s - e * e
        di2s[selected_mask] = -float('inf')
        nxt = int(torch.argmax(di2s).item())
        selected.append(nxt)
        selected_mask[nxt] = True

    return np.sort(np.asarray(selected, dtype=np.uint16))


@torch.inference_mode()
def cdpruner_select_sample(visual_embeds, text_embeds, k, relevance_sign=DEFAULT_RELEVANCE_SIGN):
    """Select top-k visual token indices for one sample using CDPruner."""
    h_v = F.normalize(visual_embeds.float(), p=2, dim=-1)
    if text_embeds.ndim == 2:
        t_norm = F.normalize(text_embeds.float(), p=2, dim=-1)
        h_q = t_norm.mean(dim=0)
    elif text_embeds.ndim == 1:
        h_q = text_embeds.float()
    else:
        raise ValueError(f'Unexpected text_embeds shape: {tuple(text_embeds.shape)}')
    h_q = F.normalize(h_q, p=2, dim=-1)

    r = float(relevance_sign) * torch.matmul(h_v, h_q)
    r_min = r.min()
    r_max = r.max()
    r_tilde = (r - r_min + 1e-6) / (r_max - r_min + 1e-6)

    kernel = torch.matmul(h_v, h_v.t())
    cond_kernel = kernel * (r_tilde[:, None] * r_tilde[None, :])
    return fast_greedy_dpp(cond_kernel, k)


@torch.inference_mode()
def extract_layer_hidden_states(model, fused, layer):
    """Extract hidden states before LLM ('pre_llm') or at output of decoder layer `layer`."""
    layer = normalize_layer(layer)
    if layer == PRE_LLM:
        return fused['inputs_embeds']

    captured = {}

    def hook(_module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured['hidden'] = hidden
        raise _StopAtLayer()

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        try:
            model.model(
                inputs_embeds=fused['inputs_embeds'],
                attention_mask=fused['attention_mask'],
                position_ids=fused['prompt_positions'],
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        except _StopAtLayer:
            pass
    finally:
        handle.remove()

    if 'hidden' not in captured:
        raise RuntimeError(f'Failed to capture hidden states at layer {layer}')
    return captured['hidden']


@torch.inference_mode()
def select_batch(model, rows, projected, layer, k, relevance_sign=DEFAULT_RELEVANCE_SIGN):
    """Compute CDPruner top-k visual indices for a batch of samples."""
    from internvl_benchmark.adapter import fuse_and_compact

    fused = fuse_and_compact(model, rows, projected, topk=False)
    hidden = extract_layer_hidden_states(model, fused, layer)
    width = fused['input_ids'].shape[1]
    device = hidden.device
    selections = np.empty((len(rows), k), dtype=np.uint16)
    for i, row in enumerate(rows):
        offset = width - len(row['input_ids'])
        vis_pos = torch.as_tensor([offset + p for p in row['image_positions']], dtype=torch.long, device=device)
        txt_pos = torch.as_tensor([offset + p for p in instruction_positions(row)], dtype=torch.long, device=device)
        vis_embeds = hidden[i, vis_pos]
        txt_embeds = hidden[i, txt_pos]
        selections[i] = cdpruner_select_sample(vis_embeds, txt_embeds, k, relevance_sign=relevance_sign)
    return selections
