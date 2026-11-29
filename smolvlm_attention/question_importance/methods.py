"""Extensible question token scoring registry."""

from contextlib import ExitStack
from functools import cached_property
import math

import torch
from torch.nn.functional import normalize
from transformers.models.llama.modeling_llama import repeat_kv, rotate_half


def selected_attention(module, hidden, rotary, queries):
    """Replay selected native attention rows over all causally allowed keys."""
    cos, sin = rotary
    q = module.q_proj(hidden[:, queries]).view(1, len(queries), module.num_heads, module.head_dim).transpose(1, 2)
    k = module.k_proj(hidden).view(1, hidden.shape[1], module.num_key_value_heads, module.head_dim).transpose(1, 2)
    q = q * cos[:, None, queries] + rotate_half(q) * sin[:, None, queries]
    k = k * cos[:, None] + rotate_half(k) * sin[:, None]
    logits = q @ repeat_kv(k, module.num_key_value_groups).transpose(-2, -1) / math.sqrt(module.head_dim)
    keys = torch.arange(hidden.shape[1], device=hidden.device)
    return logits.masked_fill(keys > queries[:, None], -torch.inf).softmax(-1)[0].mean(0)


class Scoring:
    def __init__(self, runtime, example, *, layers=None):
        self.runtime, self.example = runtime, example
        self.layers = resolve_layers(runtime, layers)

    @cached_property
    @torch.no_grad()
    def textual(self):
        example = self.example
        q = example.question
        queries = torch.cat((q, q.new_tensor([example.prompt_length - 1])))
        later = torch.ones((len(q), len(q)), device=q.device, dtype=torch.bool).tril(-1)
        incoming, final = {}, {}

        def hook(layer):
            def capture(module, args, kwargs):
                attention = selected_attention(module, kwargs['hidden_states'], kwargs['position_embeddings'],
                                               queries)[:, q]
                totals = (attention[:-1] * later).sum(0)
                incoming[layer] = (totals[:-1] / later.sum(0)[:-1]).tolist() + [None]
                final[layer] = attention[-1].tolist()
            return capture

        with ExitStack() as stack:
            for layer in self.layers:
                handle = self.runtime.text.layers[layer-1].self_attn.register_forward_pre_hook(hook(layer),
                                                                                             with_kwargs=True)
                stack.callback(handle.remove)
            self.runtime.hidden(example.embeddings[:, :example.prompt_length])
        return incoming, final

    def gradient_at(self, embeddings):
        with torch.enable_grad():
            inputs = embeddings.detach().requires_grad_(True)
            loss = self.runtime.loss(self.example, inputs).sum()
            return torch.autograd.grad(loss, inputs)[0][:, self.example.question][0].detach()

    @cached_property
    def gradient(self):
        return self.gradient_at(self.example.embeddings)

    @cached_property
    def question_embeddings(self):
        return self.example.embeddings[0, self.example.question]


def resolve_layers(runtime, layers):
    depth = len(runtime.text.layers)
    values = list(range(1, depth + 1)) if layers is None else list(layers)
    if not values or len(set(values)) != len(values) or any(type(n) is not int or not 1 <= n <= depth for n in values):
        raise ValueError(f'Use distinct one-based layers between 1 and {depth}.')
    return sorted(values)


def visual_relevance(scoring, cosine=False, temperature=1.0):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive.')
    visual = scoring.example.embeddings[0, scoring.example.visual]
    question = scoring.question_embeddings
    if cosine:
        visual, question = normalize(visual, dim=-1), normalize(question, dim=-1)
    return ((visual @ question.T) / temperature).softmax(dim=-1).mean(dim=0).tolist()


def ti_incoming(scoring):
    return scoring.textual[0]


def ti_final(scoring):
    return scoring.textual[1]


def gradient_norm(scoring):
    return scoring.gradient.norm(dim=-1).tolist()


def gradient_input(scoring, absolute=False):
    values = -(scoring.question_embeddings * scoring.gradient).sum(-1)
    return (values.abs() if absolute else values).tolist()


def integrated_gradients(scoring, steps=16):
    if type(steps) is not int or steps < 1:
        raise ValueError('Integrated gradients requires a positive step count.')
    example = scoring.example
    total = torch.zeros_like(scoring.question_embeddings)
    # Midpoint quadrature along the joint zero-to-input path for question embeddings only.
    for step in range(steps):
        inputs = example.embeddings.clone()
        inputs[:, example.question] *= (step + 0.5) / steps
        total += scoring.gradient_at(inputs)
    return (-(scoring.question_embeddings * total).sum(-1) / steps).tolist()


# A registered scorer returns one vector or a mapping from one-based layer to vector.
# Ground-truth methods remain available as diagnostics during reference comparison.
SCORERS = {
    'visual_relevance': ('visual', False, visual_relevance),
    'ti_incoming': ('textual', False, ti_incoming),
    'ti_final': ('textual', False, ti_final),
    'gradient_norm': ('gradient', True, gradient_norm),
    'gradient_input': ('gradient', True, gradient_input),
    'integrated_gradients': ('gradient', True, integrated_gradients),
}


def default_methods():
    return [
        dict(name='vr-dot', scorer='visual_relevance'),
        dict(name='vr-cos', scorer='visual_relevance', params={'cosine': True, 'temperature': 1.0}),
        dict(name='ti-incoming', scorer='ti_incoming'),
        dict(name='ti-final', scorer='ti_final'),
        dict(name='gradient-norm', scorer='gradient_norm'),
        dict(name='gradient-input', scorer='gradient_input'),
        dict(name='gradient-input-abs', scorer='gradient_input', params={'absolute': True}),
        dict(name='integrated-gradients', scorer='integrated_gradients', params={'steps': 16}),
    ]


def validate_methods(methods):
    names = [spec['name'] for spec in methods]
    if not names or len(names) != len(set(names)) or any(not isinstance(name, str) or not name for name in names):
        raise ValueError('Specify nonempty, unique method names.')
    for spec in methods:
        if spec['scorer'] not in SCORERS or set(spec) - {'name', 'scorer', 'params'}:
            raise ValueError(f'Unknown scorer or config field in {spec}.')


def curves(scoring, spec):
    _, _, fn = SCORERS[spec['scorer']]
    scores = fn(scoring, **spec.get('params', {}))
    return scores if isinstance(scores, dict) else {None: scores}
