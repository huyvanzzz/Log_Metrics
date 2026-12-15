"""Router: [CLS] + pooled visual tokens + question tokens -> 6 cumulative-threshold logits."""
import torch
from torch import nn
import torch.nn.functional as F
from .config import ARCH, CAMERAS, NUM_THRESHOLDS


class Block(nn.Module):
    """Pre-LN Transformer block on torch SDPA (key padding via a boolean attention mask)."""

    def __init__(self, d_model, heads, ffn, dropout):
        super().__init__()
        if d_model % heads:
            raise ValueError('d_model must be divisible by heads')
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.qkv, self.out = nn.Linear(d_model, 3 * d_model), nn.Linear(d_model, d_model)
        self.up, self.down = nn.Linear(d_model, ffn), nn.Linear(ffn, d_model)
        self.dropout = nn.Dropout(dropout)
        self.attention_dropout = dropout

    def forward(self, x, attend):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attend[:, None, None, :],
                                           dropout_p=self.attention_dropout if self.training else 0.0)
        x = x + self.dropout(self.out(y.transpose(1, 2).reshape(b, n, d)))
        return x + self.dropout(self.down(F.gelu(self.up(self.norm2(x)))))


class Router(nn.Module):
    def __init__(self, *, cells, max_question, arch=ARCH):
        super().__init__()
        d = arch['d_model']
        self.cells, self.max_question, self.arch = cells, max_question, dict(arch)
        self.visual_norm, self.visual_proj = nn.LayerNorm(arch['d_in']), nn.Linear(arch['d_in'], d)
        self.question_norm, self.question_proj = nn.LayerNorm(arch['d_in']), nn.Linear(arch['d_in'], d)
        self.camera = nn.Embedding(CAMERAS, d)
        self.cell = nn.Embedding(cells, d)
        self.position = nn.Embedding(max_question, d)
        self.kind = nn.Embedding(3, d)            # 0 cls, 1 visual, 2 question
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList(Block(d, arch['heads'], arch['ffn'], arch['dropout']) for _ in range(arch['layers']))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, arch['bottleneck']), nn.GELU(),
                                  nn.Linear(arch['bottleneck'], NUM_THRESHOLDS))
        for module in (self.camera, self.cell, self.position, self.kind):
            nn.init.normal_(module.weight, std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def forward(self, visual, question, mask):
        """visual [B,6,cells,2048]; question [B,L,2048]; mask [B,L] bool (True = real token)."""
        b = visual.shape[0]
        if visual.shape[1:3] != (CAMERAS, self.cells) or question.shape[1] > self.max_question or mask.shape != question.shape[:2]:
            raise ValueError('Router input geometry differs from its configuration')
        v = self.visual_proj(self.visual_norm(visual.float()))
        v = v + self.camera.weight[None, :, None, :] + self.cell.weight[None, None, :, :] + self.kind.weight[1]
        v = v.reshape(b, CAMERAS * self.cells, -1)
        length = question.shape[1]
        q = self.question_proj(self.question_norm(question.float()))
        q = q + self.position.weight[None, :length] + self.kind.weight[2]
        cls = (self.cls + self.kind.weight[0]).expand(b, -1, -1)
        x = torch.cat([cls, v, q], dim=1)
        attend = torch.cat([torch.ones(b, 1 + CAMERAS * self.cells, dtype=torch.bool, device=mask.device), mask.bool()], dim=1)
        for block in self.blocks:
            x = block(x, attend)
        return self.head(x[:, 0])


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
