"""DriveMM/Llama prefill with Prune2Drive T-FPS at layer FASTV_K and greedy decoding."""
from dataclasses import dataclass
from typing import Sequence

import torch
from transformers.cache_utils import DynamicCache

from drivemm_baseline.sources import EOS_IDS
from maplm_drivemm.mvpruner.prompt import State, fuse

from . import FASTV_K, NUM_VIEWS
from .fusion import compute_view_token_counts
from .tfps import select_tfps_mask


def _causal_mask(valid: torch.Tensor, dtype: torch.dtype):
    if bool(valid.all()):
        return None  # LlamaSdpaAttention infers causal attention for unpadded prefill.
    cols = torch.arange(valid.size(1), device=valid.device)
    allowed = valid[:, None, :] & (cols <= cols[:, None])
    allowed |= ~valid[:, :, None]
    return torch.zeros_like(allowed[:, None], dtype=dtype).masked_fill_(~allowed[:, None], torch.finfo(dtype).min)


def _prefill_group(decoder, state: State, cache: DynamicCache, start: int, end: int) -> None:
    """Run decoder layers [start, end) keeping original RoPE positions."""
    hidden = state.hidden
    rotary = decoder.rotary_emb(hidden, state.pos)
    mask = _causal_mask(state.valid, hidden.dtype)
    slots = torch.arange(hidden.size(1), device=hidden.device)
    for i in range(start, end):
        layer = decoder.layers[i]
        hidden = layer(
            hidden,
            attention_mask=mask,
            position_ids=state.pos,
            past_key_value=cache,
            use_cache=True,
            cache_position=slots,
            position_embeddings=rotary,
        )[0]
    state.hidden = hidden


@dataclass
class DecodeState:
    cache: DynamicCache
    masks: list[torch.Tensor]
    next_position: torch.Tensor
    prune_layer: int | None


def _logits(model, hidden: torch.Tensor) -> torch.Tensor:
    return model.lm_head(model.model.norm(hidden[:, -1:]))[:, 0].float()


def prefill(
    model,
    state: State,
    features: torch.Tensor,
    *,
    fastv_r: Sequence[float] | None = None,
    view_counts: Sequence[int] | None = None,
    generator: torch.Generator | None = None,
    fastv_k: int = FASTV_K,
):
    """Run full-token prefill (fastv_r=None) or Prune2Drive T-FPS prefill at layer fastv_k."""
    decoder = model.model
    depth = len(decoder.layers)
    cache = DynamicCache()
    cursor = state.valid.sum(1, keepdim=True)
    patches_per_view = int(features.size(1))
    batch_size = int(state.hidden.size(0))

    if fastv_r is not None and view_counts is not None:
        raise ValueError('Pass either view_counts or fastv_r')
    if view_counts is None and fastv_r is None:
        _prefill_group(decoder, state, cache, 0, depth)
        full_counts = [[patches_per_view] * NUM_VIEWS for _ in range(batch_size)]
        return _logits(model, state.hidden), DecodeState(cache, [state.valid], cursor, None), full_counts

    if not (0 <= fastv_k < depth):
        raise ValueError(f'fastv_k={fastv_k} must be in [0, {depth - 1}]')

    masks = []
    if fastv_k > 0:
        masks.append(state.valid)
        _prefill_group(decoder, state, cache, 0, fastv_k)

    if view_counts is None:
        view_counts = compute_view_token_counts(fastv_r, patches_per_view)
    if len(view_counts) != NUM_VIEWS or any(c < 0 or c > patches_per_view for c in view_counts):
        raise ValueError(f'Invalid token counts: {view_counts}')
    keep_patches, retained_counts = select_tfps_mask(
        state.hidden, state.image, view_counts, patches_per_view, generator=generator
    )
    state = state.compact(keep_patches)
    masks.append(state.valid)
    _prefill_group(decoder, state, cache, fastv_k, depth)
    return _logits(model, state.hidden), DecodeState(cache, masks, cursor, fastv_k), retained_counts


def decode(model, token: torch.Tensor, context: DecodeState) -> torch.Tensor:
    """Append one decoded token per layer with per-stage KV cache lengths."""
    decoder = model.model
    hidden = model.get_input_embeddings()(token[:, None])
    rotary = decoder.rotary_emb(hidden, context.next_position)
    groups = []
    for i, old in enumerate(context.masks):
        valid = torch.cat((old, old.new_ones((len(token), 1))), dim=1)
        context.masks[i] = valid
        mask = hidden.new_zeros(valid.shape).masked_fill_(~valid, torch.finfo(hidden.dtype).min)
        groups.append((mask[:, None, None, :], torch.tensor([old.size(1)], device=token.device)))

    for i, layer in enumerate(decoder.layers):
        if context.prune_layer is None or len(groups) == 1:
            mask, slot = groups[0]
        else:
            mask, slot = groups[-1] if i >= context.prune_layer else groups[0]
        hidden = layer(
            hidden,
            attention_mask=mask,
            position_ids=context.next_position,
            past_key_value=context.cache,
            use_cache=True,
            cache_position=slot,
            position_embeddings=rotary,
        )[0]
    context.next_position += 1
    return _logits(model, hidden)


@torch.inference_mode()
def generate(
    model,
    prompts,
    features: torch.Tensor,
    *,
    fastv_r: Sequence[float] | None = None,
    view_counts: Sequence[int] | None = None,
    generator: torch.Generator | None = None,
    fastv_k: int = FASTV_K,
    max_new_tokens: int = 48,
):
    """Greedy generation for one shared frame (4 views) and a batch of prompts."""
    if not prompts or max_new_tokens < 1:
        raise ValueError('Expected a nonempty prompt batch and a positive max_new_tokens')
    if features.ndim != 3 or features.size(0) != NUM_VIEWS:
        raise ValueError(f'Expected projected features [4, P, D], got {tuple(features.shape)}')

    state = fuse(model, prompts, features)
    logits, context, retained_counts = prefill(
        model, state, features, fastv_r=fastv_r, fastv_k=fastv_k,
        view_counts=view_counts, generator=generator,
    )
    stops = torch.tensor(EOS_IDS, device=features.device)
    stopped = torch.zeros(len(prompts), device=features.device, dtype=torch.bool)
    outputs = []
    for step in range(max_new_tokens):
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Non-finite logits during Prune2Drive generation')
        token = logits.argmax(-1)
        outputs.append(token)
        stopped |= torch.isin(token, stops)
        if stopped.all() or step + 1 == max_new_tokens:
            break
        logits = decode(model, token, context)

    results = []
    for row, tokens in enumerate(torch.stack(outputs, 1).tolist()):
        end = next((i + 1 for i, tok in enumerate(tokens) if tok in EOS_IDS), None)
        results.append((tokens[:end], end is not None, retained_counts[row]))
    return results
