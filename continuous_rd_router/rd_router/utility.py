"""Signed finite differences per TFLOP, train-only per-interval RMS."""
import warnings
import numpy as np
import torch
from torch.nn import functional as F


def differences(target, cost, label_valid=None):
    target, cost = np.asarray(target, float), np.asarray(cost, float)
    if target.shape != cost.shape or target.ndim != 2:
        raise ValueError('Target and cost shapes differ')
    dc = np.diff(cost, axis=1)
    if (dc[np.isfinite(dc)] < 0).any():
        raise ValueError('Cost decreased with increasing K')
    valid = np.isfinite(dc) & (dc > 0) & np.isfinite(target[:, :-1]) & np.isfinite(target[:, 1:])
    if label_valid is not None:
        valid &= label_valid[:, :-1] & label_valid[:, 1:]
    out = np.zeros_like(dc)
    np.divide(target[:, :-1]-target[:, 1:], dc, out=out, where=valid)
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite utility')
    return out, valid


def fit_scales(train_target, train_cost, label_valid=None):
    g, valid = differences(train_target, train_cost, label_valid)
    counts = valid.sum(0)
    rms = np.sqrt((g*g).sum(0)/np.maximum(counts, 1))
    positive = rms[rms > 0]
    floor = max(1e-12, 1e-3*float(np.median(positive))) if len(positive) else 1e-12
    if not len(positive) or not counts.all():
        warnings.warn('Zero utilities or unsupported utility columns; inspect utility_stats.json')
    return dict(scale=np.maximum(rms, floor).tolist(), raw_rms=rms.tolist(), floor=floor,
                counts=counts.tolist(), active=(counts > 0).tolist(), target='raw_signed',
                normalization='per_interval_train_rms', negative_count=(g < 0).sum(0).tolist(),
                negative_rate=((g < 0).sum(0)/np.maximum(counts,1)).tolist(),
                utility_mean=(g.sum(0)/np.maximum(counts,1)).tolist(),
                utility_percentiles=[np.percentile(g[valid[:,j],j],[0,5,50,95,100]).tolist() if counts[j] else None for j in range(g.shape[1])],
                zero_cost_intervals=int((np.diff(train_cost, axis=1) == 0).sum()))


def utility_loss(logits, target, cost, stats, label_valid=None):
    p, y, c = logits.float().sigmoid(), target.float(), cost.float()
    if not torch.isfinite(p).all():
        raise ValueError('Nonfinite predicted degradation')
    dc = c[:, 1:] - c[:, :-1]
    if (dc[torch.isfinite(dc)] < 0).any():
        raise ValueError('Cost decreased')
    scale = torch.as_tensor(stats['scale'], dtype=torch.float32, device=p.device)
    valid = torch.isfinite(dc) & (dc > 0) & torch.isfinite(y[:, :-1]) & torch.isfinite(y[:, 1:])
    valid &= torch.as_tensor(stats['active'], device=p.device)[None]
    valid &= torch.isfinite(scale)[None] & (scale[None]>0)
    if label_valid is not None:
        valid &= label_valid[:, :-1] & label_valid[:, 1:]
    if not valid.any():
        warnings.warn('No valid utility intervals in this batch')
        return p.sum()*0
    row, col = valid.nonzero(as_tuple=True)
    pred = (p[row,col] - p[row,col+1])/dc[row,col]
    gt = (y[row,col] - y[row,col+1])/dc[row,col]
    error = (pred-gt)/scale[col]
    if not torch.isfinite(error).all():
        raise ValueError('Nonfinite normalized utility')
    return F.huber_loss(error, torch.zeros_like(error), delta=1., reduction='mean')


def objective(logits, target, gamma=0., cost=None, stats=None):
    from internvl_router_reg.losses import soft_bce
    bce = soft_bce(logits.float(), target.float())
    if gamma == 0:
        return bce, bce, logits.sum()*0
    if gamma < 0 or not np.isfinite(gamma) or cost is None or stats is None:
        raise ValueError('Positive gamma requires aligned costs and train statistics')
    u = utility_loss(logits, target, cost, stats)
    return bce + gamma*u, bce, u
