"""Ordinal losses and decoders for 7 ordered budgets (6 cumulative thresholds)."""
import numpy as np
from .config import NUM_CLASSES, NUM_THRESHOLDS


def _targets(classes, device):
    import torch
    classes = classes.to(device=device, dtype=torch.long)
    if classes.ndim != 1 or (classes < 0).any() or (classes >= NUM_CLASSES).any():
        raise ValueError('classes must be integers in [0, 6]')
    thresholds = torch.arange(NUM_THRESHOLDS, device=device)[None]
    return classes[:, None], thresholds


def bce_loss(logits, classes):
    """Ordinal BCE: y_j = 1[class > j]; plain mean over thresholds and samples (no sample weights)."""
    import torch
    import torch.nn.functional as F
    c, j = _targets(classes, logits.device)
    target = (c > j).to(logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, target, reduction='mean')


def corn_loss(logits, classes):
    """CORN (Shi, Cao, Raschka): task j trains P(class > j | class >= j) on the samples with class >= j.
    The sum over every (sample, task) pair is divided by the number of pairs; empty tasks contribute nothing."""
    import torch
    import torch.nn.functional as F
    c, j = _targets(classes, logits.device)
    member = c >= j
    target = (c > j).to(logits.dtype)
    elementwise = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    return (elementwise * member).sum() / member.sum().clamp(min=1)


def loss_fn(name):
    try:
        return dict(corn=corn_loss, bce=bce_loss)[name]
    except KeyError:
        raise ValueError('Unknown loss') from None


def decode_corn(logits, threshold=0.5):
    """class = number of cumulative products of sigmoids strictly above the threshold."""
    import torch
    return (torch.cumprod(torch.sigmoid(logits), dim=1) > threshold).sum(1)


def decode_bce(logits, threshold=0.5):
    """class = number of thresholds whose sigmoid is at least the threshold."""
    import torch
    return (torch.sigmoid(logits) >= threshold).sum(1)


def decode(name, logits, threshold=0.5):
    return dict(corn=decode_corn, bce=decode_bce)[name](logits, threshold)


def decode_numpy(name, logits, threshold=0.5):
    """Same decoders on saved float logits (used for offline threshold sweeps without torch)."""
    probs = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
    if name == 'corn':
        return (np.cumprod(probs, axis=1) > threshold).sum(1)
    if name == 'bce':
        return (probs >= threshold).sum(1)
    raise ValueError('Unknown loss')
