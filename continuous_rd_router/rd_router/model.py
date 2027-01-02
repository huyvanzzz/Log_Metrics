"""Subclass preserves every baseline state-dict key and initialization call."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from internvl_router.config import ARCH
from internvl_router_reg.model import CurveRouter
from . import K7


def grid_tensor(budgets, device):
    k = torch.as_tensor(budgets, dtype=torch.float32, device=device)
    if k.ndim != 1 or len(k) == 0 or not torch.isfinite(k).all() or (k < 8).any() or (k > 512).any() or (k[1:] <= k[:-1]).any():
        raise ValueError('Budgets must be increasing in [8,512]')
    return k


def decode(raw, head_type, budgets=K7):
    raw = raw.float()
    k = grid_tensor(budgets, raw.device)
    if head_type in ('independent_7', 'monotonic_7'):
        if raw.ndim != 2 or raw.shape[1] != 7 or tuple(k.tolist()) != K7:
            raise ValueError('Seven-head decoding requires K7; use explicit C1 interpolation for dense')
        if head_type == 'independent_7':
            return raw
        return torch.cat([raw[:, :1], raw[:, :1] - F.softplus(raw[:, 1:]).cumsum(-1)], -1)
    if raw.ndim != 2 or raw.shape[1] != 2:
        raise ValueError('Parametric raw shape must be [B,2]')
    u = (k/8).log()[None]
    if head_type == 'log_logistic_2p':
        return raw[:, :1] - F.softplus(raw[:, 1:2])*u
    if head_type == 'power_law_2p':
        log_p = F.logsigmoid(raw[:, :1]) - F.softplus(raw[:, 1:2])*u
        log_p = log_p.clamp_max(-torch.finfo(torch.float32).eps)
        return log_p - torch.log(-torch.expm1(log_p))
    raise ValueError(f'Unknown head: {head_type}')


class RDRouter(CurveRouter):
    def __init__(self, head_type='independent_7', *, cells=16, max_question=119, arch=ARCH):
        super().__init__(cells=cells, max_question=max_question, arch=arch)
        if head_type not in ('independent_7', 'monotonic_7', 'log_logistic_2p', 'power_law_2p'):
            raise ValueError(head_type)
        self.head_type = head_type
        if head_type.endswith('2p'):
            self.head[-1] = nn.Linear(arch['bottleneck'], 2)

    def encode_and_predict(self, visual, question, mask):
        return super().forward(visual, question, mask)

    def decode_logits(self, raw, budgets=K7):
        return decode(raw, self.head_type, budgets)

    def forward(self, visual, question, mask):
        return self.decode_logits(self.encode_and_predict(visual, question, mask))


def predict_curve(raw, head_type, budgets=K7, interpolation=False):
    """CPU decoder; backbone is evaluated once, not once per lambda or K."""
    if interpolation:
        if head_type != 'independent_7':
            raise ValueError('C1 is explicitly independent_7')
        p = torch.as_tensor(raw, dtype=torch.float32).sigmoid().numpy()
        return np.stack([np.interp(np.log(budgets), np.log(K7), row) for row in p]).astype('float32')
    with torch.no_grad():
        return decode(torch.as_tensor(raw), head_type, budgets).sigmoid().numpy()
