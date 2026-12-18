"""The original CurveRouter remains untouched. Its CLS output is reused for E3."""
import torch
from torch import nn
from internvl_router.model import Block
from internvl_router_reg.model import CurveRouter
from . import ATTENTION, VARIANTS


class TextCLS(nn.Module):
    def __init__(self, max_question):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 256))
        self.position = nn.Embedding(max_question, 256)
        self.kind = nn.Embedding(2, 256)
        self.cls = nn.Parameter(torch.empty(1, 1, 256))
        self.blocks = nn.ModuleList(Block(256, 4, 512, 0.1) for _ in range(2))
        for t in (self.cls, self.position.weight, self.kind.weight):
            nn.init.normal_(t, std=0.02)

    def forward(self, question, mask):
        q = self.projection(question.float()) + self.position.weight[:question.shape[1]] + self.kind.weight[1]
        x = torch.cat([(self.cls + self.kind.weight[0]).expand(len(q), -1, -1), q], 1)
        valid = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)
        for block in self.blocks:
            x = block(x, valid)
        return x[:, 0]


class Ablation(nn.Module):
    def __init__(self, variant, max_question):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        if variant in ('E0', 'E2'):
            self.encoder = TextCLS(max_question)
        elif variant in ('E0.2', 'E3'):
            self.encoder = CurveRouter(cells=64, max_question=max_question)
            if variant == 'E0.2':
                return
            self.encoder.head = nn.Identity()
        if variant in ATTENTION:
            self.attn = nn.Sequential(nn.Linear(29, 64), nn.GELU())
        width = {'E0': 256, 'E1': 64, 'E2': 320, 'E3': 320}[variant]
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 7))

    def forward(self, inputs, question, mask):
        visual, stats = inputs
        if self.variant == 'E0.2':
            return self.encoder(visual, question, mask)
        parts = []
        if self.variant in ('E0', 'E2'):
            parts.append(self.encoder(question, mask))
        elif self.variant == 'E3':
            parts.append(self.encoder(visual, question, mask))
        if self.variant in ATTENTION:
            parts.append(self.attn(stats))
        return self.head(torch.cat(parts, dim=1))
