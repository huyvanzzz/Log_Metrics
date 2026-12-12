"""Isolated 2-GPU full-test PriorTR score collection & plotting package."""
from .plotting import METRIC_SPECS, bundle_exports, bundle_figures, plot_all_summaries
from .runtime import finalize_results, launch_workers, prepare_run, resolve_mode, wait_workers
from .storage import METRICS, PRIORTR_EPS, PriorTRShard, compute_priortr_batch, shard_indices

__all__ = [
    'METRICS',
    'METRIC_SPECS',
    'PRIORTR_EPS',
    'PriorTRShard',
    'bundle_exports',
    'bundle_figures',
    'compute_priortr_batch',
    'finalize_results',
    'launch_workers',
    'plot_all_summaries',
    'prepare_run',
    'resolve_mode',
    'shard_indices',
    'wait_workers',
]
