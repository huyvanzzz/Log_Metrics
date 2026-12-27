"""Models for Experiment 5 (Within-template Residual Prediction: R0, R1, R2)."""
import numpy as np
import torch
from torch import nn
from internvl_router.config import ARCH, CAMERAS
from internvl_router.model import Block
from internvl_router_reg.model import CurveRouter
from internvl_router_crb.model import TextRouter


class VisionRouter(nn.Module):
    """Vision-only MP4 router mirroring TextRouter/CurveRouter: [CLS] + 96 visual tokens -> 7 linear outputs."""

    def __init__(self, *, cells=16, arch=ARCH):
        super().__init__()
        d = arch['d_model']
        self.cells = cells
        self.visual_norm = nn.LayerNorm(arch['d_in'])
        self.visual_proj = nn.Linear(arch['d_in'], d)
        self.camera = nn.Embedding(CAMERAS, d)
        self.cell = nn.Embedding(cells, d)
        self.kind = nn.Embedding(2, d)  # 0 cls, 1 visual
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList(
            Block(d, arch['heads'], arch['ffn'], arch['dropout']) for _ in range(arch['layers'])
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, arch['bottleneck']),
            nn.GELU(),
            nn.Linear(arch['bottleneck'], 7),
        )
        for module in (self.camera, self.cell, self.kind):
            nn.init.normal_(module.weight, std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, visual, question=None, mask=None):
        b = visual.shape[0]
        if visual.shape[1:3] != (CAMERAS, self.cells):
            raise ValueError(f'Expected visual [B, {CAMERAS}, {self.cells}, 2048], got {tuple(visual.shape)}')
        v = self.visual_proj(self.visual_norm(visual.float()))
        v = v + self.camera.weight[None, :, None, :] + self.cell.weight[None, None, :, :] + self.kind.weight[1]
        v = v.reshape(b, CAMERAS * self.cells, -1)
        cls = (self.cls + self.kind.weight[0]).expand(b, -1, -1)
        x = torch.cat([cls, v], dim=1)
        attend = torch.ones(b, 1 + CAMERAS * self.cells, dtype=torch.bool, device=x.device)
        for block in self.blocks:
            x = block(x, attend)
        return self.head(x[:, 0])


def make_residual_model(variant, max_question):
    """Build linear-output residual regressors for R0 (text), R1 (vision MP4), R2 (text + vision MP4)."""
    if variant == 'R0':
        return TextRouter(max_question)
    if variant == 'R1':
        return VisionRouter(cells=16)
    if variant == 'R2':
        return CurveRouter(cells=16, max_question=max_question)
    raise ValueError(f'Unknown residual variant: {variant}')


def router_cost_diag(variant, lengths):
    """Per-row matmul FLOPs matching internvl_router_crb.metrics.router_cost."""
    length = np.asarray(lengths, np.float64)
    if variant in ('Global Mean', 'Task Mean', 'Template Mean', 'Oracle'):
        return np.zeros_like(length)
    if variant in ('E0', 'R0'):
        n = length + 1.0
        projections = length
    elif variant == 'R1':
        n = np.full_like(length, 97.0)
        projections = np.full_like(length, 96.0)
    elif variant in ('E1', 'R2'):
        n = length + 97.0
        projections = length + 96.0
    else:
        raise ValueError(f'Unknown variant for FLOPs: {variant}')
    return (
        2.0 * projections * 2048.0 * 256.0
        + 2.0 * (8.0 * n * 256.0 ** 2 + 4.0 * n * n * 256.0 + 4.0 * n * 256.0 * 512.0)
        + 2.0 * (256.0 * 64.0 + 64.0 * 7.0)
    )
