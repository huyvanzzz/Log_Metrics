"""Isolated per-head attention and localization analysis for InternVL2.5-2B."""
from .config import (
    CAMERA_KEYS,
    DEFAULT_CONFIG,
    EPS,
    NUM_HEADS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    QUERIES,
    SPLITS,
    VISUAL_TOKENS,
    validate_config,
)
from .plotting import (
    export_sample_visuals,
    generate_all_summary_figures,
    plot_layer_16_heads_grid,
    plot_sample_overview,
    plot_top_vs_bias_heads,
)
from .runtime import HeadAnalysisSession, execute_head_analysis, pack_samples_zip

__all__ = [
    'CAMERA_KEYS',
    'DEFAULT_CONFIG',
    'EPS',
    'NUM_HEADS',
    'NUM_KV_HEADS',
    'NUM_LAYERS',
    'QUERIES',
    'SPLITS',
    'VISUAL_TOKENS',
    'validate_config',
    'HeadAnalysisSession',
    'execute_head_analysis',
    'pack_samples_zip',
    'export_sample_visuals',
    'generate_all_summary_figures',
    'plot_sample_overview',
    'plot_layer_16_heads_grid',
    'plot_top_vs_bias_heads',
]
