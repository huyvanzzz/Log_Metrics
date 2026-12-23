"""Pruning session on the vendored InternLM2 blocks: layer-local KV, prefill-only selection, original RoPE positions.

Ported from the 2B repo (branch internvl2-5-2b-benchmark):
  * internvl_online_pruning/engine.py  : LayerBuffers, _gather, _positions, _queries, _compact, _bias, question_attention and
                                         PruningSession (activate/close, _input, _attention, _head, prefill, decode, recompute,
                                         attention_diagnostics)
  * internvl_baseline_bench/engine.py  : BaselinePruningSession (one prefill loop for base / mvpruner / fastv, _last_query_mask,
                                         _last_query_for) and generate_batch. The two classes are merged into one here.
  * internvl_benchmark/adapter.py      : efficient_attention, aligned_attention_bias, fuse_and_compact (topk=False path only)
Adaptations:
  * the session wraps `InternVLChatModel.language_model` as built by `drivelmm_o1.model.load_model` (LoRA merged, SDPA
    attention of drivelmm_o1.attention, LastPositionHead); the 2B `build_adapter` is not needed: the session replaces the LLM's
    forward / prepare_inputs_for_generation / attention forwards itself and `close()` puts the previous ones back;
  * `generate_batch` calls `language_model.generate(input_ids, inputs_embeds, attention_mask, ...)` with the base run's
    keyword arguments (drivelmm_o1.runner.Engine.generate); `InternVLChatModel.generate` does nothing more than build the same
    embeddings and call it (user decision 2026-12-23);
  * the RoPE table is read with seq_len = max_position_embeddings and the session refuses prompt + new tokens above it, so the
    checkpoint's dynamic-NTK rotary embedding never rescales (the 2B code took max(prompt + new, max_position_embeddings));
  * camera of a visual token = index // (visual_tokens // num_views), as in the 2B repo (cache rows are 6 views x 256 in
    camera order).
RoPE: every kept token keeps its original position, also after stage 2; decoding continues at original_length + step - 1
(user decision 2026-12-23; the original MVPruner code re-numbers after stage 2 and while decoding).
"""
import contextlib
import math
import types

import torch
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

from drivelmm_o1.remote import modeling_internlm2 as internlm2

from .config import EOS_TEXT, NUM_VIEWS, VISUAL, validate_method
from .selection import fastv_indices, stage1_indices, stage2_indices


# ------------------------------------------------------------------ from internvl_benchmark/adapter.py

def efficient_attention(device):
    if torch.device(device).type != 'cuda':
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])


def aligned_attention_bias(bias, alignment=8):
    """Align physical row strides for CUTLASS without adding logical KV tokens."""
    if bias is None or bias.ndim < 2 or (bias.stride(-1) == 1 and bias.stride(-2) % alignment == 0):
        return bias
    width = bias.shape[-1]
    storage = torch.empty((*bias.shape[:-1], ((width + alignment - 1) // alignment) * alignment), device=bias.device, dtype=bias.dtype)
    logical = storage[..., :width]
    logical.copy_(bias)
    return logical


def fuse(language_model, rows, projected, pad_id):
    """Left-padded prompt embeddings with the visual features scattered at `image_positions` (fuse_and_compact, topk=False).

    `projected`: [B, visual, C] features of the rows, in the order of their image positions. Padded embeddings are zero."""
    embed = language_model.get_input_embeddings()
    device, dtype = embed.weight.device, embed.weight.dtype
    if not torch.is_tensor(projected) or projected.ndim != 3 or projected.shape[0] != len(rows) or not len(rows):
        raise ValueError('projected must be [B, visual, C] with one row per prompt')
    visual = projected.shape[1]
    width = max(len(row['input_ids']) for row in rows)
    ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    positions = torch.zeros_like(ids)
    target = []
    for i, row in enumerate(rows):
        n = len(row['input_ids'])
        image = torch.as_tensor(row['image_positions'], dtype=torch.long)
        if image.numel() != visual or image.unique().numel() != visual or bool((image < 0).any()) or bool((image >= n).any()):
            raise ValueError('image_positions must uniquely match projected visual tokens')
        ids[i, width - n:] = torch.as_tensor(row['input_ids'], dtype=torch.long)
        mask[i, width - n:] = 1
        positions[i, width - n:] = torch.arange(n)
        target.append(i * width + width - n + image)
    ids, mask, positions = ids.to(device), mask.to(device), positions.to(device)
    values = embed(ids).masked_fill(~mask.bool()[..., None], 0)
    values.view(-1, values.shape[-1])[torch.cat(target).to(device)] = projected.reshape(-1, projected.shape[-1]).to(device=device, dtype=dtype)
    return dict(input_ids=ids, inputs_embeds=values, attention_mask=mask, prompt_positions=positions,
                original_lengths=torch.tensor([len(row['input_ids']) for row in rows], dtype=torch.long, device=device))


# ------------------------------------------------------------------ from internvl_online_pruning/engine.py

class LayerBuffers:
    def __init__(self, batch_capacity, capacities):
        self.batch_capacity = batch_capacity
        self.capacities = list(capacities)
        self.buffers = {}
        self.reset()

    def reset(self):
        self.used = [0] * len(self.capacities)
        self.batches = [0] * len(self.capacities)

    def append(self, layer, k, v):
        b, h, t, d = k.shape
        end = self.used[layer] + t
        if k.shape != v.shape or b > self.batch_capacity or end > self.capacities[layer]:
            raise ValueError('Layer KV capacity/shape exceeded')
        if self.used[layer] and self.batches[layer] != b:
            raise ValueError('KV batch changed without reset')
        if layer not in self.buffers:
            shape = (self.batch_capacity, h, self.capacities[layer], d)
            self.buffers[layer] = (k.new_empty(shape), v.new_empty(shape))
        target = self.buffers[layer]
        if target[0].dtype != k.dtype or target[0].device != k.device or target[0].shape[1::2] != (h, d):
            raise ValueError('KV geometry changed')
        target[0][:b, :, self.used[layer]:end].copy_(k)
        target[1][:b, :, self.used[layer]:end].copy_(v)
        self.used[layer] = end
        self.batches[layer] = b
        return self.views(layer)

    def adopt(self, layer, pair):
        if layer in self.buffers and pair[0].data_ptr() == self.buffers[layer][0].data_ptr():
            if pair[0].shape[-2] != self.used[layer]:
                raise ValueError('Unexpected KV view length')
            return self.views(layer)
        self.used[layer] = 0
        return self.append(layer, *pair)

    def views(self, layer):
        return tuple(a[:self.batches[layer], :, :self.used[layer]] for a in self.buffers[layer])


def _gather(x, ix):
    return x.gather(1, ix[..., None].expand(-1, -1, x.shape[-1])) if x.ndim == 3 else x.gather(1, ix)


def _positions(mask):
    counts = mask.sum(1)
    if not bool((counts == counts[0]).all()):
        raise ValueError('Unequal visual token budgets')
    return mask.nonzero()[:, 1].reshape(mask.shape[0], int(counts[0]))


def _queries(mask):
    counts = mask.sum(1)
    width = int(counts.max())
    if not bool((counts > 0).all()):
        raise ValueError('Empty question span')
    valid = torch.arange(width, device=mask.device)[None] < counts[:, None]
    index = torch.zeros_like(valid, dtype=torch.long)
    index[valid] = mask.nonzero()[:, 1]
    return index, valid, counts


def _compact(state, selected, total):
    """Drop the visual tokens not in `selected` (original visual ids); every other field, `pos` included, moves with its token."""
    chosen = torch.zeros((selected.shape[0], total), device=selected.device, dtype=torch.bool).scatter_(1, selected, True)
    keep = state['valid'] & ((state['image'] < 0) | chosen.gather(1, state['image'].clamp_min(0)))
    counts = keep.sum(1)
    width = int(counts.max())
    valid = torch.arange(width, device=keep.device)[None] >= width - counts[:, None]
    ix = torch.zeros_like(valid, dtype=torch.long)
    ix[valid] = keep.nonzero()[:, 1]
    result = {k: _gather(v, ix) for k, v in state.items()}
    result['valid'] = valid
    result['question'] &= valid
    for name in ('image', 'camera'):
        result[name] = result[name].masked_fill(~valid, -1)
    result['pos'] = result['pos'].masked_fill(~valid, 0)
    result['hidden'] = result['hidden'].masked_fill(~valid[..., None], 0)
    return result


def _bias(valid, dtype):
    t = valid.shape[1]
    positions = torch.arange(t, device=valid.device)
    allowed = valid[:, None, None, :] & (positions[None, :] <= positions[:, None])[None, None]
    # Only fully padded query rows are unmasked; they remain invalid keys.
    allowed = allowed | ~allowed.any(-1, keepdim=True)
    return aligned_attention_bias(torch.zeros(allowed.shape, device=valid.device, dtype=dtype).masked_fill(~allowed, torch.finfo(dtype).min))


def question_attention(q, k, bias, question, image, chunk=8):
    """Attention of the question queries on the visual keys: head mean first, then one query mean (MVPruner order,
    modeling_internlm2_mvpruner.py:1119,1125). Softmax in fp32, reductions in the model dtype."""
    b, h, t, d = q.shape
    ix, _, counts = _queries(question)
    all_means = []
    for start in range(0, ix.shape[1], chunk):
        selected = ix[:, start:start + chunk]
        c = selected.shape[1]
        query = q.gather(2, selected[:, None, :, None].expand(-1, h, -1, d))
        mask = bias.gather(2, selected[:, None, :, None].expand(-1, 1, -1, t))
        logits = (query @ k.transpose(-1, -2)) / math.sqrt(d)
        p = (logits + mask).softmax(-1, dtype=torch.float32).to(q.dtype)
        columns = p.gather(3, image[:, None, None, :].expand(-1, h, c, -1))
        all_means.append(columns.mean(1))
    means = torch.cat(all_means, 1)
    return torch.stack([means[row, :count].mean(0) for row, count in enumerate(counts.cpu().tolist())])


class PruningSession:
    """One session per (language model, method). `rows`: dicts with input_ids, image_positions, question_positions, query_position."""

    def __init__(self, model, method, *, batch_capacity, max_prompt_length, max_new_tokens, visual_tokens=VISUAL, num_views=NUM_VIEWS, pad_id=2):
        validate_method(method)
        if visual_tokens % num_views:
            raise ValueError('visual tokens must split evenly over the views')
        self.model, self.method, self.family = model, method, method['family']
        self.total, self.num_views, self.pad_id = visual_tokens, num_views, pad_id
        self.schedule = {s['before']: s['keep'] for s in method['stages']}
        layers = len(model.model.layers)
        if any(b >= layers for b in self.schedule):
            raise ValueError('stage after the last layer')
        count = visual_tokens
        for before in sorted(self.schedule):
            if not num_views <= self.schedule[before] <= count:
                raise ValueError('every stage keeps between num_views and the previous count of visual tokens')
            count = self.schedule[before]
        self.rope_len = int(model.config.max_position_embeddings)
        if max_prompt_length + max_new_tokens > self.rope_len:
            raise ValueError(f'prompt + new tokens ({max_prompt_length + max_new_tokens}) exceed max_position_embeddings '
                             f'({self.rope_len}): dynamic rope scaling would change the positions')
        self.batch_capacity, self.max_prompt_length, self.max_new_tokens = batch_capacity, max_prompt_length, max_new_tokens
        n, capacities = self.total, []
        for i in range(layers):
            n = self.schedule.get(i, n)
            capacities.append(max_prompt_length - self.total + n + max_new_tokens - 1)
        if min(capacities) < 1:
            raise ValueError('Invalid maximum prompt length')
        self.cache = LayerBuffers(batch_capacity, capacities)
        self._context, self._oracle, self._pairs, self._probe = None, False, [], None
        self._groups, self.stages, self.layer_counts, self._last_query = {}, {}, [], None
        self._saved = None
        self.activate()

    # -------------------------------------------------------------- patching
    def activate(self):
        session, model = self, self.model
        self._saved = dict(forward=model.__dict__.get('forward'), prepare=model.__dict__.get('prepare_inputs_for_generation'),
                           attention=[layer.attention.__dict__.get('forward') for layer in model.model.layers])

        def forward(model, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None,
                    use_cache=True, return_dict=True, **kwargs):
            if not use_cache:
                raise ValueError('Use session.recompute for the uncached oracle')
            if past_key_values is None:
                logits, past = session._prefill_active()
            else:
                if len(past_key_values) != len(session.cache.used) or any(
                        p[0].shape[-2] != session.cache.used[i] or p[0].data_ptr() != session.cache.views(i)[0].data_ptr()
                        for i, p in enumerate(past_key_values)):
                    raise ValueError('Foreign/stale layer cache')
                logits = session.decode(input_ids, positions=position_ids)
                past = tuple(session.cache.views(i) for i in range(len(session.cache.used)))
            result = CausalLMOutputWithPast(logits=logits, past_key_values=past)
            return result if return_dict else result.to_tuple()

        def prepare(model, input_ids, past_key_values=None, inputs_embeds=None, attention_mask=None, **kwargs):
            if past_key_values is None:
                return dict(inputs_embeds=inputs_embeds, input_ids=None, attention_mask=attention_mask, use_cache=True)
            step = input_ids.shape[1] - session.prompt_width
            return dict(input_ids=input_ids[:, -1:], position_ids=session.original_lengths[:, None] + step - 1,
                        past_key_values=past_key_values, use_cache=True)

        model.forward = types.MethodType(forward, model)
        model.prepare_inputs_for_generation = types.MethodType(prepare, model)
        for i, layer in enumerate(model.model.layers):
            previous = layer.attention.forward

            def attention(attn, hidden_states, attention_mask=None, position_ids=None, past_key_value=None, output_attentions=False,
                          use_cache=False, _i=i, _previous=previous, **kw):
                if session._context is None:
                    return _previous(hidden_states, attention_mask=attention_mask, position_ids=position_ids, past_key_value=past_key_value,
                                     output_attentions=output_attentions, use_cache=use_cache, **kw)
                return session._attention(_i, attn, hidden_states, attention_mask, position_ids, use_cache)
            layer.attention.forward = types.MethodType(attention, layer.attention)

    def close(self):
        if self._saved is None:
            return
        model = self.model
        for name, value in (('forward', self._saved['forward']), ('prepare_inputs_for_generation', self._saved['prepare'])):
            if value is None:
                model.__dict__.pop(name, None)
            else:
                setattr(model, name, value)
        for layer, value in zip(model.model.layers, self._saved['attention']):
            if value is None:
                layer.attention.__dict__.pop('forward', None)
            else:
                layer.attention.forward = value
        self._saved, self._context = None, None

    # -------------------------------------------------------------- inputs
    def _input(self, rows, projected):
        fused = fuse(self.model, rows, projected, self.pad_id)
        valid = fused['attention_mask'].bool()
        b, t = valid.shape
        device = valid.device
        image = torch.full((b, t), -1, device=device, dtype=torch.long)
        question = torch.zeros_like(valid)
        for i, row in enumerate(rows):
            offset = t - len(row['input_ids'])
            p = torch.as_tensor(row['image_positions'], device=device) + offset
            if p.numel() != self.total:
                raise ValueError('Visual geometry mismatch')
            image[i, p] = torch.arange(self.total, device=device)
            q = torch.as_tensor(row['question_positions'], device=device, dtype=torch.long) + offset
            if q.numel() == 0 or (q < offset).any() or (q >= t).any() or (image[i, q] >= 0).any():
                raise ValueError('Invalid question positions')
            question[i, q] = True
        state = dict(hidden=fused['inputs_embeds'], valid=valid, pos=fused['prompt_positions'], question=question, image=image,
                     camera=torch.where(image >= 0, image // (self.total // self.num_views), -1))
        if self.family == 'fastv':
            self._last_query = self._last_query_mask(rows, state)
        return state, fused

    @staticmethod
    def _last_query_mask(rows, state):
        """True only at the last prompt token of every row (left padding is accounted for)."""
        valid, image = state['valid'], state['image']
        b, t = valid.shape
        mask = torch.zeros_like(valid)
        for i, row in enumerate(rows):
            if 'query_position' not in row:
                raise ValueError('FastV needs query_position in every row')
            length, query = len(row['input_ids']), row['query_position']
            if type(query) is not int or query != length - 1:
                raise ValueError(f'Invalid last-query position {query!r}; expected {length - 1}')
            position = query + t - length
            if not 0 <= position < t or not bool(valid[i, position]) or int(image[i, position]) >= 0:
                raise ValueError('Invalid last-query position: padded or visual token')
            mask[i, position] = True
        return mask

    def _last_query_for(self, state):
        """The prompt-width mask, zero-extended over generated tokens when recomputing uncached."""
        mask, width = self._last_query, state['valid'].shape[1]
        if mask.shape[1] > width:
            raise ValueError('Last-query mask is wider than the sequence')
        return torch.cat((mask, mask.new_zeros(mask.shape[0], width - mask.shape[1])), 1)

    # -------------------------------------------------------------- layers
    def _attention(self, index, attn, hidden, bias, pos, use_cache):
        b, t, _ = hidden.shape
        g, d, h = attn.num_key_value_groups, attn.head_dim, attn.num_key_value_heads
        packed = attn.wqkv(hidden).view(b, t, h, g + 2, d)
        q = packed[..., :g, :].reshape(b, t, h * g, d).transpose(1, 2)
        k, v = packed[..., -2, :].transpose(1, 2), packed[..., -1, :].transpose(1, 2)
        cos, sin = attn.rotary_emb(v, seq_len=self.rope_len)
        q, k = internlm2.apply_rotary_pos_emb(q, k, cos, sin, pos)
        if use_cache:
            k, v = self.cache.append(index, k, v)
        present = (k, v) if use_cache else None
        k, v = internlm2.repeat_kv(k, g), internlm2.repeat_kv(v, g)
        context = self._context
        if context.get('capture') and index == self._attention_layer:
            state = context['state']
            image = _positions(state['image'] >= 0)
            self._ranking = question_attention(q, k, bias, state['question'], image)
            if not torch.isfinite(self._ranking).all():
                raise ValueError('Nonfinite ranking attention')
            if self._oracle:
                weights = ((q @ k.transpose(-1, -2)) / math.sqrt(d) + bias).softmax(-1, dtype=torch.float32).to(q.dtype).mean(1)
                expected = torch.stack([weights[row, state['question'][row]][:, image[row]].mean(0) for row in range(b)])
                self._pairs.append((self._ranking.detach().cpu(), expected.detach().cpu()))
        with efficient_attention(hidden.device):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False, dropout_p=0.)
        return attn.wo(out.transpose(1, 2).reshape(b, t, attn.hidden_size)), None, present

    def _head(self, hidden):
        logits = self.model.output(self.model.model.norm(hidden[:, -1:])).float()
        self._bad_logits |= ~torch.isfinite(logits).all()
        return logits

    def _run_prefill(self, state, *, use_cache, frozen_stages=None, disable_pruning=False, record=True):
        stages, counts, past, biases = {}, [], [], {}
        schedule = {} if disable_pruning else self.schedule
        ranked = bool(schedule) and self.family in ('mvpruner', 'fastv')
        self._attention_layer = self.method['attention_layer'] if ranked else -1
        self._bad_logits = torch.zeros((), dtype=torch.bool, device=state['hidden'].device)
        first, count = (min(schedule) if schedule else None), self.total
        try:
            for i, layer in enumerate(self.model.model.layers):
                if i in schedule:
                    keep = schedule[i]
                    if frozen_stages is not None:
                        selected = frozen_stages[str(i)].to(state['hidden'].device)
                    else:
                        visual = _positions(state['image'] >= 0)
                        if self.family == 'mvpruner' and i == first:
                            question, valid, _ = _queries(state['question'])
                            selected, _, _ = stage1_indices(_gather(state['hidden'], visual), _gather(state['hidden'], question), valid,
                                                            keep=keep, num_views=self.num_views)
                        else:
                            original = _gather(state['image'], visual)
                            if self.family == 'mvpruner':
                                local, _, _ = stage2_indices(self._ranking, _gather(state['camera'], visual), keep=keep, num_views=self.num_views)
                            else:
                                local = fastv_indices(self._ranking, keep)
                            selected = original.gather(1, local)
                    stages[str(i)] = selected
                    state, count = _compact(state, selected, self.total), keep
                counts.append(count)
                if count not in biases:
                    biases[count] = _bias(state['valid'], state['hidden'].dtype)
                    if use_cache:
                        b, t = state['valid'].shape
                        mask = state['hidden'].new_zeros((self.batch_capacity, 1, 1, ((self.cache.capacities[i] + 7) // 8) * 8))
                        mask[:b, 0, 0, :t].masked_fill_(~state['valid'], torch.finfo(mask.dtype).min)
                        self._groups[count] = dict(bias=mask, prefix=t, batch=b)
                capture = ranked and frozen_stages is None
                seen = state
                if capture and self.family == 'fastv' and i == self._attention_layer:
                    seen = dict(state, question=self._last_query_for(state))
                self._context = dict(state=seen, capture=capture)
                output = layer(state['hidden'], attention_mask=biases[count], position_ids=state['pos'], use_cache=use_cache)
                state = dict(state, hidden=output[0])
                if use_cache:
                    past.append(self.cache.adopt(i, output[-1]))
            logits = self._head(state['hidden'])
        finally:
            self._context = None
        if record:
            self.stages, self.layer_counts = stages, counts
        return logits, tuple(past)

    def _prefill_active(self):
        self.cache.reset()
        self._groups, self._steps = {}, 0
        return self._run_prefill(self._source, use_cache=True, disable_pruning=self._disable_pruning)

    def _begin(self, rows, projected, disable_pruning=False):
        if len(rows) > self.batch_capacity or max(len(r['input_ids']) for r in rows) > self.max_prompt_length:
            raise ValueError('batch above the session capacity')
        state, fused = self._input(rows, projected)
        self.original_lengths, self.prompt_width = fused['original_lengths'], fused['input_ids'].shape[1]
        self._source, self._disable_pruning = state, disable_pruning
        if len(rows) == 1:
            self._probe = (rows, projected)
        return state, fused

    @torch.inference_mode()
    def prefill(self, rows, projected, *, frozen_stages=None, use_cache=True, disable_pruning=False):
        state, _ = self._begin(rows, projected, disable_pruning)
        self.cache.reset()
        self._groups, self._steps = {}, 0
        return self._run_prefill(state, use_cache=use_cache, frozen_stages=frozen_stages, disable_pruning=disable_pruning)

    @torch.inference_mode()
    def decode(self, token, positions=None):
        if token.ndim == 1:
            token = token[:, None]
        b = token.shape[0]
        positions = self.original_lengths[:, None] + self._steps if positions is None else positions
        hidden = self.model.get_input_embeddings()(token)
        masks = {group: g['bias'][:b, :, :, :g['prefix'] + self._steps + 1] for group, g in self._groups.items()}
        try:
            self._context = dict(capture=False)
            for i, layer in enumerate(self.model.model.layers):
                output = layer(hidden, attention_mask=masks[self.layer_counts[i]], position_ids=positions, past_key_value=self.cache.views(i), use_cache=True)
                hidden = output[0]
                self.cache.adopt(i, output[-1])
            logits = self._head(hidden)
            self._steps += 1
        finally:
            self._context = None
        return logits

    @torch.inference_mode()
    def recompute(self, rows, projected, generated_ids, *, frozen_stages, disable_pruning=False):
        state, fused = self._input(rows, projected)
        b, n = generated_ids.shape
        device = state['hidden'].device
        ids = generated_ids.to(device)
        state = dict(state)
        state['hidden'] = torch.cat((state['hidden'], self.model.get_input_embeddings()(ids)), 1)
        for key in ('valid', 'question', 'image', 'camera', 'pos'):
            if key == 'valid':
                tail = torch.ones((b, n), device=device, dtype=torch.bool)
            elif key == 'question':
                tail = torch.zeros((b, n), device=device, dtype=torch.bool)
            elif key == 'pos':
                tail = fused['original_lengths'][:, None] + torch.arange(n, device=device)[None]
            else:
                tail = torch.full((b, n), -1, device=device, dtype=torch.long)
            state[key] = torch.cat((state[key], tail), 1)
        return self._run_prefill(state, use_cache=False, frozen_stages=frozen_stages, disable_pruning=disable_pruning, record=False)[0]

    @torch.inference_mode()
    def attention_diagnostics(self):
        """(chunked, full-matrix) attention pairs from the ranking layer of the last single-row prefill."""
        if self.family not in ('mvpruner', 'fastv'):
            return []
        if self._probe is None:
            raise ValueError('Run a single-row prefill first')
        self._pairs, self._oracle = [], True
        try:
            self.prefill(*self._probe)
        finally:
            self._oracle = False
        return self._pairs


@torch.inference_mode()
def generate_batch(session, tokenizer, rows, projected, *, eos_id, pad_id, max_new_tokens, min_new_tokens):
    """Greedy generation with the base run's arguments. One record per row: answer / new_tokens / eos / prompt_tokens decoded
    exactly like drivelmm_o1.runner.Engine.generate, plus the selected visual ids per stage and the per-layer token counts."""
    if max_new_tokens > session.max_new_tokens:
        raise ValueError('Generation exceeds KV capacity')
    _, fused = session._begin(rows, projected)
    try:
        out = session.model.generate(input_ids=fused['input_ids'], inputs_embeds=fused['inputs_embeds'], attention_mask=fused['attention_mask'],
                                     do_sample=False, num_beams=1, max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
                                     eos_token_id=eos_id, pad_token_id=pad_id, use_cache=True)
        if bool(session._bad_logits):
            raise ValueError('Nonfinite generation logits')
        generated = out[:, session.prompt_width:].cpu().tolist()
        stages = {key: value.cpu().tolist() for key, value in session.stages.items()}
        per_view, counts = session.total // session.num_views, list(session.layer_counts)
    finally:
        session._context = session._source = None
    records = []
    for row, tokens in zip(range(len(rows)), generated):
        stop = tokens.index(eos_id) + 1 if eos_id in tokens else len(tokens)
        text = tokenizer.decode(tokens[:stop], skip_special_tokens=True).split(EOS_TEXT)[0].strip()
        info = [dict(before=int(key), keep=len(value[row]), indices=value[row],
                     camera_counts=[sum(v // per_view == c for v in value[row]) for c in range(session.num_views)])
                for key, value in sorted(stages.items(), key=lambda item: int(item[0]))]
        records.append(dict(answer=text, new_tokens=stop, eos=eos_id in tokens, prompt_tokens=len(rows[row]['input_ids']),
                            stages=info, layer_counts=counts))
    return records
