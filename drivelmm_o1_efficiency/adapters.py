"""Method adapters: how a pruning method is turned into a timed session. The measurement harness only talks to this
interface, so new methods register an adapter and need no change in sampling, metrics, runner or reporting.

2B source: internvl_efficiency/adapters.py (TimedBaselineSession, MethodAdapter, BaselineAdapter, REGISTRY). Here the timed
session subclasses drivelmm_o1_prune.engine.PruningSession (read-only).

Session protocol used by the harness (one sample at a time, batch size 1):
    stage(row, projected)      -> prepared    host-to-device transfer and fusion; NOT timed
    prefill_staged(prepared)   -> (logits, past)   the timed region; must not synchronise the GPU
    decode(token)              -> logits      one decode step
    selection_ms()             -> float       token-selection time of the last prefill (read after the single sync)
    layer_counts, total, max_new_tokens, close()
"""
from abc import ABC, abstractmethod

import torch
from torch.nn import functional as F

from drivelmm_o1.remote import modeling_internlm2 as internlm2
from drivelmm_o1_prune.engine import (PruningSession, _bias, _compact, _gather, _positions, _queries, efficient_attention,
                                      question_attention)
from drivelmm_o1_prune.selection import fastv_indices, stage1_indices, stage2_indices

from .config import METHODS, VISUAL_TOKENS, method_config


class TimedPruningSession(PruningSession):
    """PruningSession with CUDA-event timing of the token-selection work.

    Only ``record()`` calls are added: ``question_attention`` and the selection + ``_compact`` block are bracketed by an
    event pair each and nothing is synchronised inside prefill. The parent's own host reads (``nonzero``, ``int(...)``,
    ``.cpu()``) are kept as they are, so prefill of the pruned methods includes them, as in the quality benchmark."""

    def __init__(self, model, method, *, max_prompt_length, max_new_tokens, clock, visual_tokens=VISUAL_TOKENS):
        super().__init__(model, method, batch_capacity=1, max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens,
                         visual_tokens=visual_tokens)
        self.clock, self._intervals = clock, []

    def _mark(self):
        event = self.clock.event()
        event.record()
        return event

    @torch.inference_mode()
    def stage(self, row, projected):
        """Everything that must happen before the prefill timer starts (transfer, embedding, scatter)."""
        if len(row['input_ids']) > self.max_prompt_length:
            raise ValueError('prompt above the session capacity')
        state, fused = self._input([row], projected)
        return dict(state=state, original_lengths=fused['original_lengths'], prompt_width=fused['input_ids'].shape[1])

    @torch.inference_mode()
    def prefill_staged(self, prepared):
        self.cache.reset()
        self._groups, self._steps, self._intervals = {}, 0, []
        self.original_lengths, self.prompt_width = prepared['original_lengths'], prepared['prompt_width']
        self._source, self._disable_pruning = prepared['state'], False
        return self._run_prefill(prepared['state'], use_cache=True)

    def selection_ms(self):
        """Sum of the recorded selection intervals; call after the GPU has been synchronised."""
        return float(sum(start.elapsed_time(end) for start, end in self._intervals))

    def _attention(self, index, attn, hidden, bias, pos, use_cache):
        """Parent ``_attention`` with the ``question_attention`` call bracketed by events (oracle path removed)."""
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
            begin = self._mark()
            self._ranking = question_attention(q, k, bias, state['question'], image)
            self._intervals.append((begin, self._mark()))
            if not torch.isfinite(self._ranking).all():
                raise ValueError('Nonfinite ranking attention')
        with efficient_attention(hidden.device):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False, dropout_p=0.)
        return attn.wo(out.transpose(1, 2).reshape(b, t, attn.hidden_size)), None, present

    def _run_prefill(self, state, *, use_cache, frozen_stages=None, disable_pruning=False, record=True):
        """PruningSession._run_prefill with an event pair around each selection + compaction block."""
        if frozen_stages is not None or not use_cache or disable_pruning:
            return super()._run_prefill(state, use_cache=use_cache, frozen_stages=frozen_stages, disable_pruning=disable_pruning, record=record)
        stages, counts, past, biases = {}, [], [], {}
        schedule = self.schedule
        ranked = bool(schedule) and self.family in ('mvpruner', 'fastv')
        self._attention_layer = self.method['attention_layer'] if ranked else -1
        self._bad_logits = torch.zeros((), dtype=torch.bool, device=state['hidden'].device)
        first, count = (min(schedule) if schedule else None), self.total
        try:
            for i, layer in enumerate(self.model.model.layers):
                if i in schedule:
                    keep = schedule[i]
                    begin = self._mark()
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
                    self._intervals.append((begin, self._mark()))
                counts.append(count)
                if count not in biases:
                    biases[count] = _bias(state['valid'], state['hidden'].dtype)
                    b, t = state['valid'].shape
                    mask = state['hidden'].new_zeros((self.batch_capacity, 1, 1, ((self.cache.capacities[i] + 7) // 8) * 8))
                    mask[:b, 0, 0, :t].masked_fill_(~state['valid'], torch.finfo(mask.dtype).min)
                    self._groups[count] = dict(bias=mask, prefix=t, batch=b)
                seen = state
                if ranked and self.family == 'fastv' and i == self._attention_layer:
                    seen = dict(state, question=self._last_query_for(state))
                self._context = dict(state=seen, capture=ranked)
                output = layer(state['hidden'], attention_mask=biases[count], position_ids=state['pos'], use_cache=True)
                state = dict(state, hidden=output[0])
                past.append(self.cache.adopt(i, output[-1]))
            logits = self._head(state['hidden'])
        finally:
            self._context = None
        if record:
            self.stages, self.layer_counts = stages, counts
        return logits, tuple(past)


class MethodAdapter(ABC):
    """One benchmarkable method. ``name`` is the configuration name used in the CLI, folders and tables."""
    name = None

    @abstractmethod
    def build_session(self, model, *, max_prompt_length, max_new_tokens, clock):
        """Return a session that follows the protocol in the module docstring."""


class PruneAdapter(MethodAdapter):
    """base, MVPruner and FastV (drivelmm_o1_prune) through TimedPruningSession."""

    def __init__(self, name):
        self.name = name
        self.method = method_config(name)

    def build_session(self, model, *, max_prompt_length, max_new_tokens, clock):
        return TimedPruningSession(model, self.method, max_prompt_length=max_prompt_length, max_new_tokens=max_new_tokens, clock=clock)


REGISTRY = {}


def register(adapter):
    if not isinstance(adapter, MethodAdapter) or not adapter.name:
        raise ValueError('register() needs a MethodAdapter with a name')
    if adapter.name in REGISTRY:
        raise ValueError(f'Adapter {adapter.name!r} is already registered')
    REGISTRY[adapter.name] = adapter
    return adapter


def get_adapter(name):
    if name not in REGISTRY:
        raise ValueError(f'Unknown method {name!r}; registered: {sorted(REGISTRY)}')
    return REGISTRY[name]


def available():
    return list(REGISTRY)


for _method in METHODS:
    register(PruneAdapter(_method['name']))
