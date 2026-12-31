"""Fail before training if shapes, masks, gradients or parameter counts differ."""
import numpy as np
import torch

from .config import config_for
from .data import Inputs
from .model import make_model

EXPECTED = dict(E0=1631495, E1=2166023, E2a=1963783, E2b=1967879, E3a=1587015, E3b=1591111)


def check(work, variant, device='cuda:0'):
    config = config_for(variant)
    data = Inputs(work, config, device)
    lengths = np.diff(data.a['q_offsets'])
    if lengths.min() <= 0 or lengths.max() > 119 or data.embedding.requires_grad:
        raise ValueError('Question lengths or frozen embedding lookup differ from baseline')
    rows = np.array([int(lengths.argmin()), int(lengths.argmax())])
    args = data.batch(rows)
    model = make_model(config).to(device).eval()
    if sum(p.numel() for p in model.parameters()) != EXPECTED[variant]:
        raise ValueError('Unexpected parameter count')
    visual, q, mask = args
    with torch.no_grad():
        z = model(*args)
        changed = q.clone()
        changed[~mask] = 1000
        torch.testing.assert_close(z, model(visual, changed, mask), atol=1e-6, rtol=1e-5)
    if z.shape != (2, 7) or not torch.isfinite(z).all():
        raise ValueError('Invalid degradation logits')
    model.train()
    model(*args).square().mean().backward()
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):
        raise ValueError('Missing/nonfinite gradient in a trainable router parameter')
    return dict(variant=variant, parameters=EXPECTED[variant],
                visual_shape=list(visual.shape) if visual is not None else None,
                question_shape=list(q.shape), sequence_length=1+config.visual_tokens+q.shape[1],
                mask_true_is_valid=True, finite_forward_backward=True, padding_invariance=True)

