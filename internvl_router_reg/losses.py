"""Losses on logits for targets d in [0, 1]; the prediction is sigmoid(logit).

Optional per-element weights w (same shape as d) give mean(w * l). With `normalizer` the weighted sum is divided by that
element count instead, so micro-batches of one optimizer batch can be accumulated exactly. weight=None and normalizer=None
is the plain mean, unchanged."""
import numpy as np


def _reduce(elementwise, weight, normalizer):
    if weight is not None:
        elementwise = elementwise * weight.to(elementwise.device, elementwise.dtype)
    if normalizer is None:
        return elementwise.mean()
    return elementwise.sum() / normalizer


def soft_bce(logits, target, weight=None, normalizer=None):
    """Bernoulli quasi-likelihood for fractional targets (soft-label BCE)."""
    import torch.nn.functional as F
    if weight is None and normalizer is None:
        return F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction='mean')
    return _reduce(F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction='none'), weight, normalizer)


def mse(logits, target, weight=None, normalizer=None):
    import torch
    import torch.nn.functional as F
    if weight is None and normalizer is None:
        return F.mse_loss(torch.sigmoid(logits), target.to(logits.dtype), reduction='mean')
    return _reduce(F.mse_loss(torch.sigmoid(logits), target.to(logits.dtype), reduction='none'), weight, normalizer)


def loss_fn(name):
    try:
        return dict(soft_bce=soft_bce, mse=mse)[name]
    except KeyError:
        raise ValueError('Unknown loss') from None


def weights(target, alpha):
    """w = 1 + alpha * d, element-wise (numpy or torch); alpha 0 gives all ones."""
    return 1.0 + float(alpha) * target


def predict_numpy(logits):
    """sigmoid on saved float logits, float64."""
    x = np.asarray(logits, dtype=np.float64)
    e = np.exp(-np.abs(x))                      # never overflows: the exponent is always <= 0
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
