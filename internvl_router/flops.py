"""Analytic prefill FLOPs (2 FLOPs per multiply-add, torch FlopCounterMode convention).

Counted: every dense matmul, plus both attention matmuls (QK^T and AV) without a causal discount.
Not counted: RMSNorm/LayerNorm, RoPE, softmax, activations, embedding lookup, pooling.
"""
import numpy as np
from .config import ARCH, CAMERAS, LLM, VISUAL_TOKENS


def llm_prefill_flops(n, *, final_logits=1, config=LLM):
    """Prefill of `n` physical prompt tokens. Only `final_logits` positions go through lm_head (the repo
    adapter projects the last position only)."""
    n = np.asarray(n, dtype=np.float64)
    d = config['heads'] * config['head_dim']
    kv = config['kv_heads'] * config['head_dim']
    hidden = config['hidden']
    layer = (2 * n * hidden * (d + 2 * kv)       # q, k, v projections (GQA)
             + 4 * n * n * d                      # QK^T and AV
             + 2 * n * d * hidden                 # output projection
             + 3 * 2 * n * hidden * config['intermediate'])   # SwiGLU w1, w3, w2
    return config['layers'] * layer + final_logits * 2 * hidden * config['vocab']


def physical_tokens(prompt_length, k):
    return np.asarray(prompt_length, dtype=np.int64) - VISUAL_TOKENS + np.asarray(k, dtype=np.int64)


def router_flops(question_tokens, *, cells=64, arch=ARCH, classes=6):
    """Router forward for one sample with `question_tokens` question tokens and `cells` tokens per camera."""
    q = np.asarray(question_tokens, dtype=np.float64)
    d, f, b = arch['d_model'], arch['ffn'], arch['bottleneck']
    visual = CAMERAS * cells
    n = 1 + visual + q
    projections = 2 * visual * arch['d_in'] * d + 2 * q * arch['d_in'] * d
    layer = 2 * n * d * 3 * d + 4 * n * n * d + 2 * n * d * d + 2 * 2 * n * d * f
    head = 2 * d * b + 2 * b * classes
    return projections + arch['layers'] * layer + head


def mean_flops(prompt_length, k, question_tokens, *, cells=64, with_router=True):
    """Per-sample mean FLOPs 'from the router onwards': router + pruned LLM prefill, plus the unpruned base."""
    prompt_length = np.asarray(prompt_length)
    router = router_flops(question_tokens, cells=cells) if with_router else np.zeros(prompt_length.shape)
    llm = llm_prefill_flops(physical_tokens(prompt_length, k))
    base = llm_prefill_flops(physical_tokens(prompt_length, np.full(prompt_length.shape, VISUAL_TOKENS)))
    return dict(router=float(router.mean()), llm=float(llm.mean()), total=float((router + llm).mean()),
                base_llm=float(base.mean()), ratio_to_base=float((router + llm).mean() / base.mean()))


def measure_router_flops(model, visual, question, mask):
    """Count the same quantity with torch.utils.flop_counter.FlopCounterMode (cross-check only)."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(visual, question, mask)
    return counter.get_total_flops()
