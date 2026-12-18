"""CPU-only 24-layer Local+Global teacher selection probe (G1: V-sink Norm, G2: 1st-PCA)."""
from .metrics import (
    compute_frame_global_scores,
    compute_local_divergences,
    fuse_local_global,
    histogram_24_layers,
    minmax_per_sample,
)
from .runtime import run_lg_probe

__all__ = [
    'compute_frame_global_scores',
    'compute_local_divergences',
    'fuse_local_global',
    'histogram_24_layers',
    'minmax_per_sample',
    'run_lg_probe',
]
