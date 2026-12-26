"""Coverage MLP and matched budget-conditioned visual routers."""
import torch
from torch import nn

from internvl_router.config import ARCH, K_VALUES
from internvl_router.model import Block
from internvl_router_reg.model import CurveRouter
from internvl_router_crb.data import MAX_Q


def text_projection():
    # Same frozen last question-token embedding as the other router inputs.
    return nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 256))


class CoverageRouter(nn.Module):
    def __init__(self, coverage):
        super().__init__()
        self.text = text_projection()
        self.coverage = coverage
        self.budget = nn.Embedding(7, 32)
        self.head = nn.Sequential(nn.Linear(384, 256), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, visual, last, spatial):
        text = self.text(last.float())[:, None].expand(-1, 7, -1)
        budget = self.budget.weight[None].expand(len(text), -1, -1)
        coverage = spatial[..., 0] if self.coverage else text.new_zeros(len(text), 7, 96)
        return self.head(torch.cat([text, coverage, budget], -1)).squeeze(-1)


class SemanticRouter(nn.Module):
    def __init__(self, variant):
        super().__init__()
        d = ARCH['d_model']
        self.text = text_projection()
        self.visual = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, d))
        self.fusion = nn.Linear(d + 3, d)
        self.camera = nn.Embedding(6, d)
        self.cell = nn.Embedding(16, d)
        self.kind = nn.Embedding(2, d)
        self.budget = nn.Embedding(len(K_VALUES), d)
        self.blocks = nn.ModuleList(Block(d, ARCH['heads'], ARCH['ffn'], ARCH['dropout'])
                                    for _ in range(ARCH['layers']))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1))
        # Keep weight shapes and initializations identical across all three ablations.
        channels = {'E5a': [0, 0, 0], 'E5b': [1, 0, 0], 'E5c': [1, 1, 1]}
        self.register_buffer('channels', torch.tensor(channels[variant]), persistent=False)
        for emb in (self.camera, self.cell, self.kind, self.budget):
            nn.init.normal_(emb.weight, std=0.02)

    def forward(self, visual, last, spatial):
        batch = len(last)
        pooled = self.visual(visual.float().reshape(batch, 96, 2048))
        full = pooled[:, None].expand(-1, 7, -1, -1)
        v = self.fusion(torch.cat([full, spatial * self.channels], -1))
        position = self.camera.weight[:, None] + self.cell.weight[None]
        v = v + position.reshape(96, 256) + self.kind.weight[0]
        q = self.text(last.float())[:, None] + self.budget.weight + self.kind.weight[1]
        sequence = torch.cat([v, q.unsqueeze(2)], 2).reshape(batch * 7, 97, 256)
        valid = torch.ones(sequence.shape[:2], device=last.device, dtype=torch.bool)
        for block in self.blocks:
            sequence = block(sequence, valid)
        return self.head(sequence[:, -1]).reshape(batch, 7)


def make_router(name):
    if name == 'E1':
        return CurveRouter(cells=16, max_question=MAX_Q)
    if name in ('E0', 'E3'):
        return CoverageRouter(name == 'E3')
    return SemanticRouter(name)
