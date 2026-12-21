"""Eq. (3): the content-independent RoPE positional bias Pi of SGPrune.

    A_tilde[h, p, p'] = A[h, p, p'] / Pi[p, p']          (Algorithm 1, line 15)
    Pi[p, p']         = <RoPE_p(1), RoPE_p'(1)> / sqrt(d_h)

``1`` is the all-ones vector of size ``d_h``. The inner product of two rotated
vectors depends only on the relative distance, so Pi is a one-dimensional table
indexed by ``|p - p'|``. The table is **measured from the model's own rotary
module** (same ``rotary_emb`` and ``apply_rotary_pos_emb`` as attention) instead of
being hard-coded.

For InternVL2.5-2B (rope_theta=1e6, head_dim=128) Pi over distances 0..2048 lies in
[3.14, 11.31] and is never <= 0; the clamp in :func:`correct_attention` is only a
guard so the division can never produce NaN/Inf or flip a sign.
"""
import importlib
import math

import torch

from .config import PI_FLOOR


@torch.no_grad()
def rope_pi_table(attn, max_delta, *, seq_len=None):
    """Return ``Pi[delta]`` for ``delta = 0..max_delta`` as FP32, from the real RoPE module."""
    module = importlib.import_module(type(attn).__module__)
    head_dim = attn.head_dim
    count = int(max_delta) + 1
    seq_len = max(count, int(seq_len or 0))
    probe = torch.ones(1, 1, count, head_dim, dtype=torch.float32)
    device = next(attn.parameters()).device
    probe = probe.to(device)
    cos, sin = attn.rotary_emb(probe, seq_len=seq_len)
    cos, sin = cos.float(), sin.float()
    positions = torch.arange(count, device=device)[None]
    # q at position delta, k at position 0: <RoPE_delta(1), RoPE_0(1)>.
    q, _ = module.apply_rotary_pos_emb(probe, probe, cos, sin, positions)
    k, _ = module.apply_rotary_pos_emb(probe, probe, cos, sin, torch.zeros_like(positions))
    table = (q.float() * k.float()).sum(-1).reshape(count) / math.sqrt(head_dim)
    return table.cpu()


def pi_for(table, query_positions, key_positions):
    """Pi for every (query, key) pair, looked up by absolute relative RoPE distance."""
    q = torch.as_tensor(query_positions, dtype=torch.long).reshape(-1)
    k = torch.as_tensor(key_positions, dtype=torch.long).reshape(-1)
    delta = (q[:, None] - k[None, :]).abs()
    if delta.numel() and int(delta.max()) >= table.numel():
        raise ValueError('RoPE distance exceeds the Pi table; rebuild it with a larger max_delta')
    return table.to(delta.device)[delta]


def pi_stats(values, floor=PI_FLOOR):
    """Diagnostics logged to calibration_report.json."""
    v = torch.as_tensor(values).detach().float().reshape(-1)
    q = torch.quantile(v, torch.tensor([.01, .5, .99])) if v.numel() else torch.zeros(3)
    return dict(count=int(v.numel()), min=float(v.min()), max=float(v.max()),
                frac_le_zero=float((v <= 0).float().mean()), frac_below_floor=float((v < floor).float().mean()),
                p01=float(q[0]), p50=float(q[1]), p99=float(q[2]), floor=float(floor))


def correct_attention(attn, pi, floor=PI_FLOOR):
    """``A / Pi`` with non-positive/near-zero Pi clamped to ``floor`` (never NaN/Inf, never negative)."""
    return attn / torch.clamp(pi.to(attn.dtype), min=floor)


class PiTracker:
    """Running statistics of the Pi values actually used to correct attention."""

    def __init__(self, floor=PI_FLOOR):
        self.floor = float(floor)
        self.count = 0
        self.le_zero = 0
        self.below_floor = 0
        self.min = float('inf')
        self.max = float('-inf')

    def update(self, values):
        v = torch.as_tensor(values).detach().float().reshape(-1)
        if not v.numel():
            return
        self.count += int(v.numel())
        self.le_zero += int((v <= 0).sum())
        self.below_floor += int((v < self.floor).sum())
        self.min = min(self.min, float(v.min()))
        self.max = max(self.max, float(v.max()))

    def merge(self, other):
        self.count += other.count
        self.le_zero += other.le_zero
        self.below_floor += other.below_floor
        self.min = min(self.min, other.min)
        self.max = max(self.max, other.max)
        return self

    def as_dict(self):
        n = max(self.count, 1)
        return dict(count=self.count, min=self.min, max=self.max, le_zero=self.le_zero, below_floor=self.below_floor,
                    frac_le_zero=self.le_zero / n, frac_below_floor=self.below_floor / n, floor=self.floor)

    @classmethod
    def from_dict(cls, value):
        t = cls(value['floor'])
        t.count, t.le_zero, t.below_floor = value['count'], value['le_zero'], value['below_floor']
        t.min, t.max = value['min'], value['max']
        return t
