"""Offline in-layer physical pruning for InternLM2 using precomputed visual token indices.

Layers 0..prune_after_layer run with all 1,536 visual tokens and full KV cache.
Right before layer prune_after_layer + 1, visual tokens are physically compacted to the
precomputed Top-K indices while preserving exact original RoPE position_ids.
Layers prune_after_layer + 1..23 run prefill and decode with compacted KV cache.
"""
import gc
import importlib
import types

import torch
from torch.nn import functional as F
from transformers import GenerationConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

from internvl_benchmark.adapter import build_adapter, efficient_attention, fuse_and_compact
from internvl_online_pruning.engine import LayerBuffers, _bias, _compact
from .config import GENERATION, MAX_PRUNE_LAYER, VISUAL

LOGIT_ATOL = 0.1
LOGIT_RTOL = 0.01


class InLayerPruningSession:
    def __init__(self, model, prune_after_layer, keep, *, batch_capacity, max_prompt_length,
                 max_new_tokens=512, visual_tokens=VISUAL):
        if type(prune_after_layer) is not int or not 0 <= prune_after_layer <= MAX_PRUNE_LAYER:
            raise ValueError(f'prune_after_layer must be an int in 0..{MAX_PRUNE_LAYER}')
        if type(keep) is not int or not 1 <= keep <= visual_tokens:
            raise ValueError(f'keep must be an int in 1..{visual_tokens}')
        self.model = build_adapter(model)
        self.prune_after_layer = prune_after_layer
        self.prune_before = prune_after_layer + 1
        self.keep = keep
        self.total = visual_tokens
        self.batch_capacity = batch_capacity
        self.max_prompt_length = max_prompt_length
        self.max_new_tokens = max_new_tokens
        self.saved_forward = model.forward
        self.saved_prepare = model.prepare_inputs_for_generation
        self.saved_attention = [layer.attention.forward for layer in model.model.layers]

        capacities = []
        for i in range(len(model.model.layers)):
            n_vis = self.total if i < self.prune_before else self.keep
            capacities.append(max_prompt_length - self.total + n_vis + max_new_tokens - 1)
        if min(capacities) < 1:
            raise ValueError('Invalid maximum prompt length')

        self.cache = LayerBuffers(batch_capacity, capacities)
        self._context = None
        self._groups = {}
        self._source = None
        self._selected = None
        self._steps = 0
        self._bad_logits = None
        self.layer_counts = []
        self.activate()

    def activate(self):
        session = self

        def forward(model, input_ids=None, attention_mask=None, position_ids=None,
                    past_key_values=None, inputs_embeds=None, use_cache=True, return_dict=True, **kwargs):
            if not use_cache:
                raise ValueError('Use session.recompute for uncached oracle')
            if past_key_values is None:
                logits, past = session._prefill_active()
            else:
                if (len(past_key_values) != len(session.cache.used)
                        or any(p[0].shape[-2] != session.cache.used[i]
                               or p[0].data_ptr() != session.cache.views(i)[0].data_ptr()
                               for i, p in enumerate(past_key_values))):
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

        self.model.forward = types.MethodType(forward, self.model)
        self.model.prepare_inputs_for_generation = types.MethodType(prepare, self.model)
        for i, layer in enumerate(self.model.model.layers):
            def attention(attn, hidden_states, attention_mask=None, position_ids=None,
                          past_key_value=None, output_attentions=False, use_cache=False, _i=i, **kw):
                if self._context is None:
                    return self.saved_attention[_i](
                        hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                        past_key_value=past_key_value, output_attentions=output_attentions, use_cache=use_cache, **kw)
                return self._attention(_i, attn, hidden_states, attention_mask, position_ids, use_cache)
            layer.attention.forward = types.MethodType(attention, layer.attention)

    def close(self):
        self.model.forward = self.saved_forward
        self.model.prepare_inputs_for_generation = self.saved_prepare
        for layer, forward in zip(self.model.model.layers, self.saved_attention):
            layer.attention.forward = forward
        self.cache.buffers.clear()
        self.cache.reset()
        self._groups.clear()
        self._context = None
        self._source = None
        self._selected = None

    def _input(self, rows, projected):
        fused = fuse_and_compact(self.model, rows, projected, topk=False)
        valid = fused['attention_mask'].bool()
        b, t = valid.shape
        device = valid.device
        image = torch.full((b, t), -1, device=device, dtype=torch.long)
        selected = torch.empty((b, self.keep), device=device, dtype=torch.long)
        for i, row in enumerate(rows):
            offset = t - len(row['input_ids'])
            p = torch.as_tensor(row['image_positions'], device=device, dtype=torch.long) + offset
            if p.numel() != self.total:
                raise ValueError('Visual geometry mismatch')
            image[i, p] = torch.arange(self.total, device=device)
            sel = torch.as_tensor(row['selection'], device=device, dtype=torch.long).reshape(-1)
            if sel.numel() != self.keep or (sel < 0).any() or (sel >= self.total).any():
                raise ValueError('Invalid precomputed selection length/range')
            selected[i] = sel
        state = dict(
            hidden=fused['inputs_embeds'],
            valid=valid,
            pos=fused['prompt_positions'],
            question=torch.zeros_like(valid),
            image=image,
            camera=torch.where(image >= 0, image // (self.total // 6), -1),
        )
        bound = max(self.max_prompt_length + self.max_new_tokens, self.model.config.max_position_embeddings)
        for layer in self.model.model.layers:
            layer.attention._rope_seq_len = bound
        return state, fused, selected

    def _attention(self, index, attn, hidden, bias, pos, use_cache):
        b, t, _ = hidden.shape
        g, d, h = attn.num_key_value_groups, attn.head_dim, attn.num_key_value_heads
        packed = attn.wqkv(hidden).view(b, t, h, g + 2, d)
        q = packed[..., :g, :].reshape(b, t, h * g, d).transpose(1, 2)
        k, v = packed[..., -2, :].transpose(1, 2), packed[..., -1, :].transpose(1, 2)
        module = importlib.import_module(type(attn).__module__)
        cos, sin = attn.rotary_emb(v, seq_len=attn._rope_seq_len)
        q, k = module.apply_rotary_pos_emb(q, k, cos, sin, pos)
        if use_cache:
            k, v = self.cache.append(index, k, v)
        present = (k, v) if use_cache else None
        k = module.repeat_kv(k, g)
        v = module.repeat_kv(v, g)
        with efficient_attention(hidden.device):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False, dropout_p=0.0)
        return attn.wo(out.transpose(1, 2).reshape(b, t, attn.hidden_size)), None, present

    def _head(self, hidden):
        logits = self.model.output(self.model.model.norm(hidden[:, -1:])).float()
        self._bad_logits |= ~torch.isfinite(logits).all()
        return logits

    def _run_prefill(self, state, selected, *, use_cache, record=True):
        counts = []
        past = []
        biases = {}
        self._bad_logits = torch.zeros((), dtype=torch.bool, device=state['hidden'].device)
        count = self.total
        try:
            for i, layer in enumerate(self.model.model.layers):
                if i == self.prune_before:
                    state = _compact(state, selected, self.total)
                    count = self.keep
                counts.append(count)
                if count not in biases:
                    biases[count] = _bias(state['valid'], state['hidden'].dtype)
                    if use_cache:
                        b, t = state['valid'].shape
                        capacity = self.cache.capacities[i]
                        mask = state['hidden'].new_zeros((self.batch_capacity, 1, 1, ((capacity + 7) // 8) * 8))
                        mask[:b, 0, 0, :t].masked_fill_(~state['valid'], torch.finfo(mask.dtype).min)
                        self._groups[count] = dict(bias=mask, prefix=t, batch=b)
                self._context = dict(state=state)
                output = layer(state['hidden'], attention_mask=biases[count], position_ids=state['pos'], use_cache=use_cache)
                state = dict(state, hidden=output[0])
                if use_cache:
                    past.append(self.cache.adopt(i, output[-1]))
            logits = self._head(state['hidden'])
        finally:
            self._context = None
        if record:
            self.layer_counts = counts
        return logits, tuple(past)

    def _prefill_active(self):
        self.cache.reset()
        self._groups = {}
        self._steps = 0
        return self._run_prefill(self._source, self._selected, use_cache=True)

    @torch.inference_mode()
    def prefill(self, rows, projected, *, use_cache=True):
        state, fused, selected = self._input(rows, projected)
        self.original_lengths = fused['original_lengths']
        self.prompt_width = fused['input_ids'].shape[1]
        self._source = state
        self._selected = selected
        self.cache.reset()
        self._groups = {}
        self._steps = 0
        return self._run_prefill(state, selected, use_cache=use_cache)

    @torch.inference_mode()
    def decode(self, token, positions=None):
        if token.ndim == 1:
            token = token[:, None]
        b = token.shape[0]
        positions = self.original_lengths[:, None] + self._steps if positions is None else positions
        hidden = self.model.get_input_embeddings()(token)
        masks = {}
        for group, g in self._groups.items():
            size = g['prefix'] + self._steps + 1
            masks[group] = g['bias'][:b, :, :, :size]
        try:
            self._context = dict(decode=True)
            for i, layer in enumerate(self.model.model.layers):
                output = layer(hidden, attention_mask=masks[self.layer_counts[i]], position_ids=positions,
                               past_key_value=self.cache.views(i), use_cache=True)
                hidden = output[0]
                self.cache.adopt(i, output[-1])
            logits = self._head(hidden)
            self._steps += 1
        finally:
            self._context = None
        return logits

    @torch.inference_mode()
    def recompute(self, rows, projected, generated_ids):
        state, fused, selected = self._input(rows, projected)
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
        return self._run_prefill(state, selected, use_cache=False, record=False)[0]


@torch.inference_mode()
def generate_batch(model, tokenizer, rows, projected, *, prune_after_layer, keep, session=None,
                   max_new_tokens=512, force_steps=False):
    own = session is None
    if own:
        session = InLayerPruningSession(
            model, prune_after_layer, keep, batch_capacity=len(rows),
            max_prompt_length=max(len(r['input_ids']) for r in rows), max_new_tokens=max_new_tokens)
    if max_new_tokens > session.max_new_tokens:
        raise ValueError('Generation exceeds KV capacity')
    state, fused, selected = session._input(rows, projected)
    session._source = state
    session._selected = selected
    session.original_lengths = fused['original_lengths']
    session.prompt_width = fused['input_ids'].shape[1]
    policy = dict(GENERATION, max_new_tokens=max_new_tokens)
    if force_steps:
        policy['min_new_tokens'] = max_new_tokens
    try:
        result = model.generate(
            input_ids=fused['input_ids'], inputs_embeds=fused['inputs_embeds'],
            attention_mask=fused['attention_mask'], generation_config=GenerationConfig(**policy),
        )[:, session.prompt_width:].cpu().tolist()
        if bool(session._bad_logits):
            raise ValueError('Nonfinite generation logits')
        records = []
        for ids in result:
            stopped = policy['eos_token_id'] in ids
            if stopped:
                ids = ids[:ids.index(policy['eos_token_id']) + 1]
            records.append(dict(prediction=tokenizer.decode(ids, skip_special_tokens=True),
                                generated_ids=ids, generated_length=len(ids),
                                stop_reason='eos' if stopped else 'length'))
        return records
    finally:
        session._context = None
        session._source = None
        session._selected = None
        if own:
            session.close()


@torch.inference_mode()
def numerical_preflight(model, tokenizer, rows, cache, selections, prune_after_layer, batch_size, session, progress=None):
    from internvl_analysis.parity import compare_logits

    weight = model.get_input_embeddings().weight
    if weight.device.type != 'cuda':
        raise RuntimeError('Production numerical preflight requires CUDA')
    if len(model.model.layers) != 24 or getattr(model.config, 'hidden_size', None) != 2048:
        raise RuntimeError('Expected 24-layer hidden2048 InternLM2')
    if any(p.is_floating_point() and p.dtype != torch.float16 for p in model.parameters()):
        raise RuntimeError('FP16 model weights required')

    report = dict(device=str(weight.device), dtype='float16', prune_after_layer=prune_after_layer,
                  top_k=int(selections.shape[1]), batch_size=batch_size, atol=LOGIT_ATOL, rtol=LOGIT_RTOL, checks={})

    def mark(name, value):
        report['checks'][name] = value
        if progress is not None:
            progress(name)

    ordered = sorted(range(len(rows)), key=lambda i: (len(rows[i]['input_ids']), rows[i]['sample_id']))
    probes = list(dict.fromkeys([ordered[0], ordered[-1]]))[:min(2, batch_size)]
    for idx in probes:
        row = dict(rows[idx], selection=selections[idx].tolist())
        feat = [cache[row['feature_index']]]
        logits, past = session.prefill([row], feat)
        full_len = len(row['input_ids'])
        pruned_len = full_len - VISUAL + len(row['selection'])
        for li, (k_t, _) in enumerate(past):
            expected_len = full_len if li <= prune_after_layer else pruned_len
            if k_t.shape[-2] != expected_len:
                raise RuntimeError(f'Layer {li} KV length {k_t.shape[-2]} != expected {expected_len}')
        tokens = torch.empty((1, 0), dtype=torch.long, device=logits.device)
        prefixes = [(tokens.clone(), logits.detach().cpu())]
        for _ in range(4):
            tok = logits[:, -1].argmax(-1, keepdim=True)
            tokens = torch.cat((tokens, tok), dim=1)
            logits = session.decode(tok)
            prefixes.append((tokens.clone(), logits.detach().cpu()))
        for ids, cached in prefixes:
            ref = session.recompute([row], feat, ids).detach().cpu()
            mark(f'cached_{idx}_step{ids.shape[1]}', compare_logits(cached.float(), ref.float(), atol=LOGIT_ATOL, rtol=LOGIT_RTOL))
        del past, logits, prefixes

    stress_ids = list(reversed(ordered[-batch_size:]))
    stress_rows = [dict(rows[i], selection=selections[i].tolist()) for i in stress_ids]
    stress_feats = [cache[r['feature_index']] for r in stress_rows]
    if progress is not None:
        progress(f'Stress batch {len(stress_rows)}, L={prune_after_layer}, K={selections.shape[1]}, 512 decode steps')
    torch.cuda.reset_peak_memory_stats(weight.device)
    out = generate_batch(model, tokenizer, stress_rows, stress_feats,
                         prune_after_layer=prune_after_layer, keep=int(selections.shape[1]),
                         session=session, max_new_tokens=512, force_steps=True)
    if len(out) != len(stress_rows) or any(r['generated_length'] != 512 for r in out):
        raise RuntimeError('Stress batch did not complete 512 steps')
    report['peak_vram_bytes'] = int(torch.cuda.max_memory_allocated(weight.device))
    gc.collect()
    torch.cuda.empty_cache()
    return report
