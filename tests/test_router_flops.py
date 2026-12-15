import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
from internvl_router import flops
from internvl_router.config import ARCH, LLM
from internvl_router.model import Router

TINY = dict(hidden=16, layers=2, heads=4, kv_heads=2, head_dim=4, intermediate=24, vocab=50)


class TinyBlock(nn.Module):
    """GQA attention + SwiGLU written the way InternLM2 does (no biases, repeat_kv before SDPA)."""

    def __init__(self, c):
        super().__init__()
        d, kv = c['heads'] * c['head_dim'], c['kv_heads'] * c['head_dim']
        self.c = c
        self.q, self.k, self.v = nn.Linear(c['hidden'], d, bias=False), nn.Linear(c['hidden'], kv, bias=False), nn.Linear(c['hidden'], kv, bias=False)
        self.o = nn.Linear(d, c['hidden'], bias=False)
        self.w1, self.w3 = nn.Linear(c['hidden'], c['intermediate'], bias=False), nn.Linear(c['hidden'], c['intermediate'], bias=False)
        self.w2 = nn.Linear(c['intermediate'], c['hidden'], bias=False)

    def forward(self, x):
        c = self.c
        b, n, _ = x.shape
        q = self.q(x).view(b, n, c['heads'], c['head_dim']).transpose(1, 2)
        k = self.k(x).view(b, n, c['kv_heads'], c['head_dim']).transpose(1, 2)
        v = self.v(x).view(b, n, c['kv_heads'], c['head_dim']).transpose(1, 2)
        group = c['heads'] // c['kv_heads']
        k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.o(y.transpose(1, 2).reshape(b, n, -1))
        return x + self.w2(F.silu(self.w1(x)) * self.w3(x))


class TinyLM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.blocks = nn.ModuleList(TinyBlock(c) for _ in range(c['layers']))
        self.head = nn.Linear(c['hidden'], c['vocab'], bias=False)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, -1:])      # the repo adapter projects only the final position


@pytest.mark.parametrize('n', [5, 33, 120])
def test_llm_formula_matches_flop_counter_on_gqa_swiglu_model(n):
    model = TinyLM(TINY)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(torch.randn(1, n, TINY['hidden']))
    assert counter.get_total_flops() == flops.llm_prefill_flops(n, config=TINY)


def test_router_formula_matches_flop_counter_for_the_real_architecture():
    model = Router(cells=64, max_question=300, arch=ARCH).eval()
    for length in (3, 17, 150):
        visual = torch.randn(1, 6, 64, ARCH['d_in']).half()
        measured = flops.measure_router_flops(model, visual, torch.randn(1, length, ARCH['d_in']), torch.ones(1, length, dtype=torch.bool))
        assert measured == flops.router_flops(length, cells=64)


def test_router_formula_scales_with_pooling_and_question_length():
    assert flops.router_flops(10, cells=16) < flops.router_flops(10, cells=64) < flops.router_flops(10, cells=256)
    assert flops.router_flops(5, cells=64) < flops.router_flops(50, cells=64)


def test_physical_tokens_and_mean_flops_semantics():
    assert flops.physical_tokens(1700, 64).item() == 1700 - 1536 + 64
    prompt = np.array([1700, 1800])
    pruned = flops.mean_flops(prompt, np.array([8, 8]), np.array([20, 30]))
    full = flops.mean_flops(prompt, np.array([1536, 1536]), np.array([20, 30]), with_router=False)
    assert pruned['llm'] < full['llm'] and pruned['router'] > 0 and full['router'] == 0
    assert full['ratio_to_base'] == pytest.approx(1.0)
    assert pruned['total'] == pytest.approx(pruned['router'] + pruned['llm'])
    assert pruned['ratio_to_base'] < .15 and pruned['router'] < 1e-2 * pruned['llm']
    # Quadratic attention term: doubling the visual budget is more than 2x on the visual-dependent part.
    assert flops.llm_prefill_flops(400) > 2 * flops.llm_prefill_flops(200) - 2 * 2 * LLM['hidden'] * LLM['vocab']


def test_lm_head_counts_only_the_last_position():
    base = flops.llm_prefill_flops(100, final_logits=0)
    assert flops.llm_prefill_flops(100) - base == 2 * LLM['hidden'] * LLM['vocab']
