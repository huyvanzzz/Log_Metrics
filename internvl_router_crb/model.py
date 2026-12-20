"""E0 text prior, E1 original MP4 and matched joint/frozen residual routers."""
import torch
from torch import nn
from internvl_router.model import Block
from internvl_router_reg.model import CurveRouter
from . import RESIDUAL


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



def head():
    return nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 7))


class TextRouter(nn.Module):
    def __init__(self, max_question):
        super().__init__()
        self.encoder = TextCLS(max_question)
        self.head = head()

    def forward(self, visual, question, mask):
        return self.head(self.encoder(question, mask))


class ResidualRouter(nn.Module):
    def __init__(self, max_question, frozen):
        super().__init__()
        self.frozen = frozen
        self.text = TextRouter(max_question)
        if frozen:
            self.text.requires_grad_(False).eval()
        self.projection = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 256))
        self.residual = head()
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.text.eval()
        return self

    def components(self, visual, question, mask):
        if visual.shape[1:] != (6, 16, 2048):
            raise ValueError('Expected MP4 tokens [B,6,16,2048]')
        prior = self.text(None, question, mask)
        pooled = self.projection(visual.flatten(1, 2).float()).mean(1)
        return prior.detach() if self.frozen else prior, self.residual(pooled)

    def forward(self, visual, question, mask):
        prior, correction = self.components(visual, question, mask)
        return prior + correction


def make_model(variant, max_question):
    if variant == 'E0':
        return TextRouter(max_question)
    if variant == 'E1':
        return CurveRouter(cells=16, max_question=max_question)
    if variant in RESIDUAL:
        return ResidualRouter(max_question, frozen=variant == 'E3')
    raise ValueError(variant)
