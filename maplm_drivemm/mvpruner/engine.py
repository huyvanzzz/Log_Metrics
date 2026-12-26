"""DriveMM/Llama prefill with two patch selections, then greedy decoding with per-layer KV."""
from dataclasses import dataclass
from math import sqrt

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.llama.modeling_llama import repeat_kv, rotate_half

from drivemm_baseline.sources import EOS_IDS

from . import SECOND_STAGE, VIEWS
from .prompt import State, fuse, rows
from .selection import stage1, stage2


def _gather(states, indices):
    return states.gather(1, indices[..., None].expand(-1, -1, states.size(-1)))


def _query_slice(state):
    ix, valid = rows(state.question)
    return _gather(state.hidden, ix), ix, valid


def question_attention(layer, state, embeddings, keys, chunk=8):
    """Reconstruct just the question rows of layer-15 attention using its cached post-RoPE keys."""
    attn = layer.self_attn
    hidden, ix, valid = _query_slice(state)
    b, q_len = ix.shape
    q = attn.q_proj(layer.input_layernorm(hidden)).view(b, q_len, attn.num_heads, attn.head_dim)
    cos, sin = (_gather(value, ix)[:, :, None, :] for value in embeddings)
    q = (q * cos + rotate_half(q) * sin).transpose(1, 2)
    k = repeat_kv(keys, attn.num_key_value_groups).transpose(-1, -2)
    positions = torch.arange(keys.size(2), device=ix.device)
    means = []
    for start in range(0, q_len, chunk):
        end = start + chunk
        logits = (q[:, :, start:end] @ k) / sqrt(attn.head_dim)
        allowed = state.valid[:, None, :] & (positions <= ix[:, start:end, None])
        logits.masked_fill_(~allowed[:, None], torch.finfo(logits.dtype).min)
        # Include every visible text key and image separator in the softmax denominator.
        weights = logits.softmax(-1, dtype=torch.float32).to(q.dtype)
        means.append(weights.mean(1))
    per_query = torch.cat(means, dim=1)
    return torch.stack([row[mask].mean(0) for row, mask in zip(per_query, valid, strict=True)])


def _causal_mask(valid, dtype):
    if bool(valid.all()):
        return None  # LlamaSdpaAttention infers causal attention for prefill.
    cols = torch.arange(valid.size(1), device=valid.device)
    allowed = valid[:, None, :] & (cols <= cols[:, None])
    allowed |= ~valid[:, :, None]  # avoid fully masked padding rows
    return torch.zeros_like(allowed[:, None], dtype=dtype).masked_fill_(~allowed[:, None], torch.finfo(dtype).min)


def _prefill_group(decoder, state, cache, start, end, *, rank=False):
    """All layers in this group see the same physical key length and original RoPE positions."""
    hidden = state.hidden
    rotary = decoder.rotary_emb(hidden, state.pos)
    mask = _causal_mask(state.valid, hidden.dtype)
    slots = torch.arange(hidden.size(1), device=hidden.device)
    scores = None
    for i in range(start, end):
        layer = decoder.layers[i]
        before = hidden
        hidden = layer(hidden, attention_mask=mask, position_ids=state.pos, past_key_value=cache,
                       use_cache=True, cache_position=slots, position_embeddings=rotary)[0]
        if rank and i == end - 1:
            scores = question_attention(layer, state, rotary, cache.key_cache[i])
    state.hidden = hidden
    return scores


@dataclass
class DecodeState:
    cache: DynamicCache
    masks: list
    next_position: torch.Tensor


def _logits(model, hidden):
    return model.lm_head(model.model.norm(hidden[:, -1:]))[:, 0].float()


def prefill(model, state, features, ratio):
    """Use ratio=None for the no-pruning parity check. Features belong to one shared frame."""
    decoder = model.model
    depth = len(decoder.layers)
    cache = DynamicCache()
    cursor = state.valid.sum(1, keepdim=True)
    if ratio is None:
        _prefill_group(decoder, state, cache, 0, depth)
        return _logits(model, state.hidden), DecodeState(cache, [state.valid], cursor), []
    if depth <= SECOND_STAGE:
        raise ValueError('MVPruner requires a decoder with more than 16 layers')
    questions, _, question_mask = _query_slice(state)
    selected, first = stage1(features, questions, question_mask, ratio)
    state = state.compact(selected.gather(1, state.image.clamp_min(0)))
    masks = [state.valid]
    scores = _prefill_group(decoder, state, cache, 0, SECOND_STAGE, rank=True)
    keep, second = stage2(scores, state.image, features.size(1), ratio)
    state = state.compact(keep)
    masks.append(state.valid)
    _prefill_group(decoder, state, cache, SECOND_STAGE, depth)
    budgets = torch.stack((first, second), dim=1).tolist()
    return _logits(model, state.hidden), DecodeState(cache, masks, cursor), budgets


def decode(model, token, context):
    """Append one physical slot per layer. RoPE continues at the unpruned length of each prompt."""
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
        mask, slot = groups[-1] if i >= SECOND_STAGE else groups[0]
        hidden = layer(hidden, attention_mask=mask, position_ids=context.next_position,
                       past_key_value=context.cache, use_cache=True, cache_position=slot,
                       position_embeddings=rotary)[0]
    context.next_position += 1
    return _logits(model, hidden)


@torch.inference_mode()
def generate(model, prompts, features, ratio, max_new_tokens):
    if not prompts or max_new_tokens < 1:
        raise ValueError('Expected a nonempty prompt batch and a positive generation length')
    if features.ndim != 3 or features.size(0) != VIEWS:
        raise ValueError('One frame with four projected views is required')
    state = fuse(model, prompts, features)
    logits, context, budgets = prefill(model, state, features, ratio)
    stops = torch.tensor(EOS_IDS, device=features.device)
    stopped = torch.zeros(len(prompts), device=features.device, dtype=torch.bool)
    outputs = []
    for step in range(max_new_tokens):
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Invalid logits during MVPruner generation')
        token = logits.argmax(-1)
        outputs.append(token)
        stopped |= torch.isin(token, stops)
        if stopped.all() or step + 1 == max_new_tokens:
            break
        logits = decode(model, token, context)
    results = []
    for row, tokens in enumerate(torch.stack(outputs, 1).tolist()):
        end = next((i + 1 for i, token in enumerate(tokens) if token in EOS_IDS), None)
        results.append((tokens[:end], end is not None, budgets[row] if budgets else []))
    return results
