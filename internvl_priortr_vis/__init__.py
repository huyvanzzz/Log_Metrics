"""Isolated PriorTR 24-layer visualization package for InternVL2.5-2B (6-camera DriveLM)."""
from .plotting import GRID_2X3_LAYOUT, build_2x3_composite, plot_layers_block, plot_raw_sample
from .priortr import (
    CAMERA_KEYS,
    IMAGE_TOKEN_ID,
    IMG_END_TOKEN_ID,
    NUM_LAYERS,
    PRIORTR_EPS,
    VISUAL_TOKENS,
    ImageResolver,
    PriorTRVisualizer,
    compute_priortr_scores,
    extract_priortr_all_layers,
    render_prompt,
    resolve_priortr_positions,
)

__all__ = [
    'CAMERA_KEYS',
    'GRID_2X3_LAYOUT',
    'IMAGE_TOKEN_ID',
    'IMG_END_TOKEN_ID',
    'NUM_LAYERS',
    'PRIORTR_EPS',
    'VISUAL_TOKENS',
    'ImageResolver',
    'PriorTRVisualizer',
    'build_2x3_composite',
    'compute_priortr_scores',
    'extract_priortr_all_layers',
    'plot_layers_block',
    'plot_raw_sample',
    'render_prompt',
    'resolve_priortr_positions',
]
