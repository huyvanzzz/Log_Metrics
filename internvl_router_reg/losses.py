"""Losses on logits for targets d in [0, 1]; the prediction is sigmoid(logit)."""
import numpy as np


def soft_bce(logits, target):
    """Bernoulli quasi-likelihood for fractional targets (soft-label BCE); plain mean, no sample weights."""
    import torch.nn.functional as F
    return F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction='mean')


def mse(logits, target):
    import torch
    import torch.nn.functional as F
    return F.mse_loss(torch.sigmoid(logits), target.to(logits.dtype), reduction='mean')


def loss_fn(name):
    try:
        return dict(soft_bce=soft_bce, mse=mse)[name]
    except KeyError:
        raise ValueError('Unknown loss') from None


def predict_numpy(logits):
    """sigmoid on saved float logits, float64."""
    x = np.asarray(logits, dtype=np.float64)
    e = np.exp(-np.abs(x))                      # never overflows: the exponent is always <= 0
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
