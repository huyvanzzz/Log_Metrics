"""Batched (left-padded) InternLM2 prefill/decode with visual-token pruning inside the LLM.

A *plan* maps a decoder-layer index `l` to a callback. Before layer `l` runs, the
callback receives a `PruneContext` (the hidden states entering layer `l`) and returns,
per row, the original visual-token ids to keep (or None to keep everything / only
observe). Pruned tokens are physically removed for layers >= l:

* layers < l keep their full KV cache, layers >= l keep only surviving tokens;
* every segment of layers has its own padding mask, extended by one per decode step;
* surviving tokens keep their original RoPE positions; text tokens are never pruned.

Masks come from the model's own `_prepare_decoder_attention_mask`, so with a plan that
keeps everything this reproduces the existing native generation path.
"""
import importlib
from dataclasses import dataclass
import time

import torch

from .common import EOS, PAD, question_positions


@dataclass
class TokenState:
    mask: torch.Tensor  # [b, T] long, 1 = real token
    positions: torch.Tensor  # [b, T] long, original RoPE positions
    visual: torch.Tensor  # [b, T] long, original visual id or -1
    question: torch.Tensor  # [b, T] bool, user-question tokens


class PruneContext:
    """What a pruning callback may read at the entrance of decoder layer `layer`."""

    def __init__(self, model, layer, hidden, state, rows=None):
        self.model, self.layer, self.hidden, self.state = model, layer, hidden, state
        self.rows = rows  # the batch's input rows (eval_id etc.), for plans with precomputed scores

    @property
    def batch(self):
        return self.hidden.shape[0]

    def visual(self, row):
        """(physical positions, original visual ids) of surviving visual tokens, in order."""
        phys = torch.nonzero(self.state.visual[row] >= 0).flatten()
        return phys, self.state.visual[row, phys]

    def question(self, row):
        return torch.nonzero(self.state.question[row]).flatten()

    @torch.inference_mode()
    def attention(self, row, queries):
        """Head-averaged FP32 attention probabilities of this layer, rows=`queries`, cols=all keys.

        Recomputed from this layer's input (attention_norm -> wqkv -> RoPE), with the same
        causal + padding mask as the forward pass.
        """
        layer = self.model.model.layers[self.layer]
        attn = layer.attention
        x = layer.attention_norm(self.hidden[row:row + 1])
        b, t, _ = x.shape
        g, d, h = attn.num_key_value_groups, attn.head_dim, attn.num_key_value_heads
        packed = attn.wqkv(x).view(b, t, h, g + 2, d)
        q = packed[..., :g, :].reshape(b, t, h * g, d).transpose(1, 2)
        k = packed[..., -2, :].transpose(1, 2)
        module = importlib.import_module(type(attn).__module__)
        seq_len = max(t, getattr(attn, '_rope_seq_len', attn.max_position_embeddings))
        cos, sin = attn.rotary_emb(k, seq_len=seq_len)
        q, k = module.apply_rotary_pos_emb(q, k, cos, sin, self.state.positions[row:row + 1])
        k = module.repeat_kv(k, g)
        queries = torch.as_tensor(queries, dtype=torch.long, device=x.device).flatten()
        scores = (q[0, :, queries].float() @ k[0].float().transpose(-2, -1)) * (d ** -0.5)
        keys = torch.arange(t, device=x.device)
        allowed = self.state.mask[row].bool()[None, :] & (keys[None, :] <= queries[:, None])
        probs = scores.masked_fill(~allowed[None], float('-inf')).softmax(-1)
        return probs.mean(0)


def initial_state(fused, rows):
    """Token roles for a batch produced by fuse_and_compact(..., topk=False)."""
    mask = fused['attention_mask']
    b, width = mask.shape
    visual = torch.full((b, width), -1, dtype=torch.long)
    question = torch.zeros((b, width), dtype=torch.bool)
    for i, row in enumerate(rows):
        offset = width - len(row['input_ids'])
        image = torch.as_tensor(row['image_positions'], dtype=torch.long) + offset
        visual[i, image] = torch.arange(image.numel())
        question[i, torch.as_tensor(question_positions(row['input_ids'], row['image_positions'])) + offset] = True
    device = mask.device
    return TokenState(mask=mask, positions=fused['prompt_positions'], visual=visual.to(device), question=question.to(device))


def compact(hidden, state, keep):
    """Physically drop visual tokens not in keep[i] (original ids); preserve left padding."""
    b, width = state.mask.shape
    rows = []
    for i in range(b):
        real = state.mask[i].bool()
        if keep[i] is None:
            chosen = real
        else:
            ids = torch.as_tensor(keep[i], dtype=torch.long, device=state.visual.device).flatten()
            alive = state.visual[i][state.visual[i] >= 0]
            if ids.numel() == 0 or ids.unique().numel() != ids.numel() or not torch.isin(ids, alive).all():
                raise ValueError('Kept visual ids must be unique, non-empty and still alive')
            chosen = real & ((state.visual[i] < 0) | torch.isin(state.visual[i], ids))
        rows.append(torch.nonzero(chosen).flatten())
    new_width = max(int(r.numel()) for r in rows)
    device = hidden.device
    out_hidden = torch.zeros((b, new_width, hidden.shape[-1]), dtype=hidden.dtype, device=device)
    mask = torch.zeros((b, new_width), dtype=state.mask.dtype, device=device)
    positions = torch.zeros((b, new_width), dtype=state.positions.dtype, device=device)
    visual = torch.full((b, new_width), -1, dtype=torch.long, device=device)
    question = torch.zeros((b, new_width), dtype=torch.bool, device=device)
    for i, idx in enumerate(rows):
        n = idx.numel()
        out_hidden[i, new_width - n:] = hidden[i, idx]
        mask[i, new_width - n:] = 1
        positions[i, new_width - n:] = state.positions[i, idx]
        visual[i, new_width - n:] = state.visual[i, idx]
        question[i, new_width - n:] = state.question[i, idx]
    return out_hidden, TokenState(mask=mask, positions=positions, visual=visual, question=question)


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def prefill(model, fused, rows, plan):
    """Run the prompt through all layers. Returns (logits, caches, segment masks, layer->segment, info)."""
    plan = dict(plan or {})
    layers = model.model.layers
    if any(type(k) is not int or not 0 <= k < len(layers) for k in plan):
        raise ValueError('Plan layers must be integers 0..num_layers-1')
    hidden = fused['inputs_embeds']
    state = initial_state(fused, rows)
    caches, layer_segment = [], []
    segments = [state.mask]
    info = dict(kept={}, visual_alive=[], selection_seconds=0.0)
    for index, layer in enumerate(layers):
        if index in plan:
            _sync(hidden.device)
            started = time.perf_counter()
            keep = plan[index](PruneContext(model, index, hidden, state, rows))
            _sync(hidden.device)
            info['selection_seconds'] += time.perf_counter() - started
            if keep is not None:
                if len(keep) != hidden.shape[0]:
                    raise ValueError('Plan callback must return one entry per row')
                hidden, state = compact(hidden, state, keep)
                segments.append(state.mask)
                info['kept'][index] = [None if k is None else sorted(int(v) for v in torch.as_tensor(k).flatten().tolist()) for k in keep]
        info['visual_alive'].append((state.visual >= 0).sum(-1).tolist())
        mask4d = model.model._prepare_decoder_attention_mask(state.mask, hidden.shape[:2], hidden, 0)
        out = layer(hidden, attention_mask=mask4d, position_ids=state.positions, past_key_value=None,
                    output_attentions=False, use_cache=True)
        hidden = out[0]
        caches.append(out[-1])
        layer_segment.append(len(segments) - 1)
    hidden = model.model.norm(hidden)
    logits = model.output(hidden[:, -1:, :]).float()
    return logits, caches, segments, layer_segment, info


@torch.inference_mode()
def decode_step(model, token, position, caches, segments, layer_segment):
    """One cached decode step for every row. Mutates caches/segments in place."""
    hidden = model.model.tok_embeddings(token)
    ones = torch.ones_like(token, dtype=segments[0].dtype)
    for s in range(len(segments)):
        segments[s] = torch.cat([segments[s], ones], dim=1)
    for index, layer in enumerate(model.model.layers):
        mask = segments[layer_segment[index]]
        past = caches[index]
        mask4d = model.model._prepare_decoder_attention_mask(mask, hidden.shape[:2], hidden, past[0].shape[-2])
        out = layer(hidden, attention_mask=mask4d, position_ids=position, past_key_value=past,
                    output_attentions=False, use_cache=True)
        hidden = out[0]
        caches[index] = out[-1]
    hidden = model.model.norm(hidden)
    return model.output(hidden[:, -1:, :]).float()


@torch.inference_mode()
def generate(model, fused, rows, plan, *, max_new_tokens=512, eos=EOS, pad=PAD):
    """Greedy natural-EOS generation (same semantics as HF greedy with pad after EOS)."""
    logits, caches, segments, layer_segment, info = prefill(model, fused, rows, plan)
    device = logits.device
    lengths = fused['original_lengths'].to(device)
    finished = torch.zeros(len(rows), dtype=torch.bool, device=device)
    tokens = []
    for step in range(max_new_tokens):
        token = logits[:, -1].argmax(-1)
        token = torch.where(finished, torch.full_like(token, pad), token)
        tokens.append(token)
        finished |= token.eq(eos)
        if finished.all() or step == max_new_tokens - 1:
            break
        logits = decode_step(model, token[:, None], (lengths + step)[:, None], caches, segments, layer_segment)
    generated = torch.stack(tokens, dim=1).cpu().tolist()
    return generated, info


def records(tokenizer, generated, eos=EOS):
    result = []
    for ids in generated:
        stopped = eos in ids
        if stopped:
            ids = ids[:ids.index(eos) + 1]
        result.append(dict(prediction=tokenizer.decode(ids, skip_special_tokens=True), generated_ids=ids,
                           generated_length=len(ids), stop_reason='eos' if stopped else 'length'))
    return result
