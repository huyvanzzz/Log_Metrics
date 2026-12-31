"""Serializable model flags; training recipe remains the CRB ten-epoch recipe."""
from dataclasses import asdict, dataclass

from . import VARIANTS


@dataclass(frozen=True)
class Config:
    visual_encoder: str = 'vlm'
    visual_pooling: str = 'spatial'
    visual_grid_size: int = 4
    text_bottleneck_dim: int | None = None
    freeze_visual_encoder: bool = True

    def __post_init__(self):
        if self.visual_encoder not in ('vlm', 'efficientnet_b0', 'none'):
            raise ValueError('Unsupported visual_encoder')
        if self.visual_pooling not in ('global', 'spatial') or self.visual_grid_size != 4:
            raise ValueError('Expected global or spatial pooling with grid size 4')
        if self.text_bottleneck_dim not in (None, 64) or self.freeze_visual_encoder is not True:
            raise ValueError('This experiment requires frozen encoders and a null/64 bottleneck')
        if self.visual_encoder != 'efficientnet_b0' and (
                self.visual_pooling != 'spatial' or self.text_bottleneck_dim is not None):
            raise ValueError('E0/E1 must preserve their CRB architecture')

    @property
    def visual_tokens(self):
        if self.visual_encoder == 'none':
            return 0
        return 6 if self.visual_pooling == 'global' else 96

    @property
    def visual_dim(self):
        return 1280 if self.visual_encoder == 'efficientnet_b0' else 2048

    def to_dict(self):
        return asdict(self)


def config_for(variant):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown independent-encoder variant: {variant}')
    if variant in ('E0', 'E1'):
        return Config(visual_encoder='none' if variant == 'E0' else 'vlm')
    return Config(visual_encoder='efficientnet_b0',
                  visual_pooling='global' if variant.endswith('a') else 'spatial',
                  text_bottleneck_dim=64 if variant.startswith('E3') else None)

