"""CRB E0/E1 unchanged; EfficientNet branches share their Transformer and head."""
import torch
from torch import nn

from internvl_router_crb.model import TextRouter
from internvl_router_reg.model import CurveRouter
from .config import Config, config_for


class EfficientRouter(CurveRouter):
    def __init__(self, config, max_question=119):
        super().__init__(cells=16, max_question=max_question)
        self.config = config
        self.visual_norm = nn.LayerNorm(1280)
        self.visual_proj = nn.Linear(1280, 256)
        if config.visual_pooling == 'global':
            del self.cell
        if config.text_bottleneck_dim is not None:
            # question_norm already supplies the one LayerNorm in the design.
            self.question_proj = nn.Sequential(nn.Linear(2048, 64), nn.GELU(), nn.Linear(64, 256))

    def forward(self, visual, question, mask):
        spatial = self.config.visual_pooling == 'spatial'
        expected = (6, 16, 1280) if spatial else (6, 1280)
        if (tuple(visual.shape[1:]) != expected or question.ndim != 3 or
                question.shape[0] != len(visual) or question.shape[2] != 2048 or
                not 0 < question.shape[1] <= self.max_question or mask.shape != question.shape[:2]):
            raise ValueError('Independent router input geometry differs from its configuration')
        batch = len(visual)
        v = self.visual_proj(self.visual_norm(visual.float()))
        if spatial:
            v = v + self.camera.weight[None, :, None] + self.cell.weight[None, None] + self.kind.weight[1]
        else:
            v = v + self.camera.weight[None] + self.kind.weight[1]
        v = v.reshape(batch, self.config.visual_tokens, 256)
        q = self.question_proj(self.question_norm(question.float()))
        q = q + self.position.weight[None, :question.shape[1]] + self.kind.weight[2]
        cls = (self.cls + self.kind.weight[0]).expand(batch, -1, -1)
        x = torch.cat((cls, v, q), dim=1)
        valid = torch.cat((torch.ones(batch, 1 + self.config.visual_tokens, dtype=torch.bool,
                                      device=mask.device), mask.bool()), dim=1)
        for block in self.blocks:
            x = block(x, valid)
        return self.head(x[:, 0])


def make_model(config, max_question=119):
    if isinstance(config, str):
        config = config_for(config)
    elif isinstance(config, dict):
        config = Config(**config)
    if not isinstance(config, Config):
        raise TypeError('Expected a Config, flag dictionary or variant name')
    if config.visual_encoder == 'none':
        return TextRouter(max_question)
    if config.visual_encoder == 'vlm':
        return CurveRouter(cells=16, max_question=max_question)
    return EfficientRouter(config, max_question)


def parameter_report(model, config, cached_vocabulary_size):
    return dict(trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                frozen_in_router=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                frozen_text_embedding_subset=int(cached_vocabulary_size) * 2048,
                additional_frozen_efficientnet=4007548 if config.visual_encoder == 'efficientnet_b0' else 0,
                scope='Router and cached text subset; shared upstream VLM excluded')

