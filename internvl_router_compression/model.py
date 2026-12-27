"""Shared-camera MetaCompress and three controls on the pinned E1 router."""
from math import sqrt

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from internvl_router.config import ARCH, K_VALUES
from internvl_router_reg.model import CurveRouter
from internvl_router_crb.data import MAX_Q
from . import LITE


def last_valid(text, mask):
    positions = torch.arange(text.size(1), device=text.device)
    indices = positions[None].masked_fill(~mask.bool(), -1).amax(1)
    if (indices < 0).any():
        raise ValueError('Each QA needs a valid question token')
    return text[torch.arange(len(text), device=text.device), indices]


def conditioner():
    return nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 512))


class MetaRouter(CurveRouter):
    """The E1 visual/QA projections, positions, transformer and head are shared across budgets."""
    def __init__(self, name, chunk=2, spatial_position=False):
        super().__init__(cells=16, max_question=MAX_Q)
        if name not in ('E1-Meta', 'E2', 'E3', LITE) or not 1 <= chunk <= len(K_VALUES):
            raise ValueError('Invalid compression variant or number of budgets per chunk')
        self.name = name
        self.chunk = chunk
        self.compression_queries = nn.Parameter(torch.randn(16, 256) * 0.02)
        self.q_proj = nn.Linear(256, 256)
        self.k_proj = nn.Linear(256, 256)
        self.spatial = nn.Embedding(256, 256) if spatial_position else None
        if self.spatial is not None:
            nn.init.normal_(self.spatial.weight, std=0.02)
        if name == 'E2':
            self.question_conditioner = conditioner()
            nn.init.zeros_(self.question_conditioner[-1].weight)
            nn.init.zeros_(self.question_conditioner[-1].bias)
        if name in ('E3', LITE):
            self.budget_embeddings = nn.Embedding(len(K_VALUES), 256)
            self.budget_conditioner = conditioner()
            self.head[-1] = nn.Linear(ARCH['bottleneck'], 1)
        if name == LITE:
            del self.blocks, self.cls
            self.pool_query = nn.Linear(256, 256)
            self.fusion = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 256), nn.GELU())

    def project(self, visual):
        if visual.shape[1:] != (6, 256, 2048):
            raise ValueError('Learnable compression needs original [B,6,256,2048] tokens')
        x = self.visual_proj(self.visual_norm(visual.float()))
        if self.spatial is not None:
            x = x + self.spatial.weight
        return x

    def queries(self, text, mask):
        # [B,M,16,256] with M=1 for Meta and E2, M=7 for E3 and Lite.
        base = self.compression_queries
        if self.name == 'E1-Meta':
            return base[None, None].expand(len(text), -1, -1, -1)
        if self.name == 'E2':
            gamma, beta = self.question_conditioner(last_valid(text, mask)).chunk(2, -1)
            conditioned = base * (1 + gamma[:, None]) + beta[:, None]
            return conditioned[:, None]
        gamma, beta = self.budget_conditioner(self.budget_embeddings.weight).chunk(2, -1)
        conditioned = base * (1 + gamma[:, None]) + beta[:, None]
        return conditioned[None].expand(len(text), -1, -1, -1)

    def compress(self, x, keys, queries):
        # One global softmax per slot within a single camera. Values are the projected X.
        query = self.q_proj(queries)
        scores = torch.einsum('bmrd,bcnd->bmcrn', query, keys) / sqrt(query.size(-1))
        weights = scores.softmax(-1)
        compressed = torch.einsum('bmcrn,bcnd->bmcrd', weights, x)
        return compressed, weights

    def branch(self, x, keys, queries, text, mask):
        batch, budgets = queries.shape[:2]
        z, _ = self.compress(x, keys, queries)
        offset = self.camera.weight[:, None] + self.cell.weight[None] + self.kind.weight[1]
        visual = (z + offset).reshape(batch * budgets, 96, 256)
        if self.name == LITE:
            question = (text * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            question = question[:, None].expand(-1, budgets, -1).reshape(-1, 256)
            weights = (visual * self.pool_query(question)[:, None]).sum(-1).div(16).softmax(-1)
            pooled = (weights[..., None] * visual).sum(1)
            return self.head(self.fusion(torch.cat((pooled, question), -1))).view(batch, budgets)
        words = text[:, None].expand(-1, budgets, -1, -1).reshape(batch * budgets, -1, 256)
        valid = mask[:, None].expand(-1, budgets, -1).reshape(batch * budgets, -1)
        cls = (self.cls + self.kind.weight[0]).expand(batch * budgets, -1, -1)
        sequence = torch.cat((cls, visual, words), dim=1)
        prefix = torch.ones(batch * budgets, 97, dtype=torch.bool, device=mask.device)
        attend = torch.cat((prefix, valid), dim=1)
        for block in self.blocks:
            sequence = block(sequence, attend)
        return self.head(sequence[:, 0]).reshape(batch, -1)

    def forward(self, visual, question, mask):
        x = self.project(visual)
        keys = self.k_proj(x)
        text = self.question_proj(self.question_norm(question.float()))
        queries = self.queries(text, mask)
        text = text + self.position.weight[:question.size(1)] + self.kind.weight[2]
        outputs = []
        for group in queries.split(self.chunk, dim=1):
            if self.training and self.name == 'E3':
                # Recompute attention activations during backward to keep the E1 optimizer batch.
                logits = checkpoint(self.branch, x, keys, group, text, mask, use_reentrant=False)
            else:
                logits = self.branch(x, keys, group, text, mask)
            outputs.append(logits)
        return torch.cat(outputs, dim=1)


def make_model(name, chunk=2, spatial_position=False):
    if name == 'E1':
        return CurveRouter(cells=16, max_question=MAX_Q)
    return MetaRouter(name, chunk, spatial_position)
