"""Configuration constants and validator for isolated per-head InternVL2.5-2B analysis."""
from __future__ import annotations

from typing import Any, Dict

CAMERA_KEYS = ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')
IMAGE_TOKEN_ID = 92546
IMG_END_TOKEN_ID = 92545
VISUAL_TOKENS = 1536
TOKENS_PER_CAMERA = 256
GRID_SIZE = 16

NUM_LAYERS = 24
NUM_HEADS = 16
NUM_KV_HEADS = 8
HEADS_PER_KV = 2

QUERIES = ('Q', 'P_last', 'P_mean')
SPLITS = ('with_coords', 'without_coords', 'random_test')
EPS = 1e-10
ZERO_MASS_TOL = 1e-12
SPATIAL_ENTROPY_THRESHOLD = 0.001
DEFAULT_SEED = 42

DEFAULT_CONFIG: Dict[str, Any] = {
    'layer_ids': list(range(NUM_LAYERS)),
    'n_with_coords': 749,
    'n_without_coords': 210,
    'n_random_test': 15858,
    'n_spatial_entropy': 749,
    'batch_size': 8,
    'query_chunk_size': 16,
    'seed': DEFAULT_SEED,
    'eps': EPS,
    'spatial_threshold': SPATIAL_ENTROPY_THRESHOLD,
}


def validate_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a head-analysis config dictionary."""
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(raw or {})

    layer_ids = [int(x) for x in cfg['layer_ids']]
    if not layer_ids:
        raise ValueError('layer_ids must be non-empty')
    if len(set(layer_ids)) != len(layer_ids):
        raise ValueError('layer_ids must not contain duplicate indices')
    if any(x < 0 or x >= NUM_LAYERS for x in layer_ids):
        raise ValueError(f'layer_ids values must be in [0, {NUM_LAYERS - 1}]')
    cfg['layer_ids'] = layer_ids

    for key in ('n_with_coords', 'n_without_coords', 'n_random_test', 'n_spatial_entropy'):
        val = int(cfg[key])
        if val < 1:
            raise ValueError(f'{key} must be >= 1, got {val}')
        cfg[key] = val

    if cfg['n_spatial_entropy'] > cfg['n_with_coords']:
        raise ValueError(
            f"n_spatial_entropy ({cfg['n_spatial_entropy']}) cannot exceed n_with_coords ({cfg['n_with_coords']})"
        )

    for key in ('batch_size', 'query_chunk_size'):
        val = int(cfg[key])
        if val < 1:
            raise ValueError(f'{key} must be >= 1, got {val}')
        cfg[key] = val

    cfg['seed'] = int(cfg['seed'])
    cfg['eps'] = float(cfg['eps'])
    cfg['spatial_threshold'] = float(cfg['spatial_threshold'])
    if cfg['eps'] <= 0.0:
        raise ValueError('eps must be positive')
    if cfg['spatial_threshold'] < 0.0:
        raise ValueError('spatial_threshold must be non-negative')
    return cfg
