"""Settings for the offline in-layer PriorTR (priortr_s vs posterior_p) Top-K benchmark."""
from internvl_topk_benchmark.config import GENERATION  # noqa: F401  (re-exported, read-only reuse)

COUNT = 16817
VISUAL = 1536
LAYERS = 24
MAX_PRUNE_LAYER = LAYERS - 2  # 22: prune after layer L (before L+1); layer 23 has no L+1
TOP_K = 64
METRICS = ('priortr_s', 'posterior_p')  # GPU 0 -> priortr_s, GPU 1 -> posterior_p
SCHEMA = 'internvl-offline-priortr-inlayer-v1'


def config_name(metric, layer, k):
    if metric not in METRICS:
        raise ValueError(f'Unknown metric {metric!r}; expected one of {METRICS}')
    return f'{metric}_layer_{layer:02d}_top_{k:04d}'


def validate_options(layers, k, batch_size):
    if (not isinstance(layers, (list, tuple)) or not layers
            or any(type(x) is not int or not 0 <= x <= MAX_PRUNE_LAYER for x in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError(f'LAYER_IDS must contain unique integer indices 0-{MAX_PRUNE_LAYER} (prunes before L+1)')
    if type(k) is not int or not 1 <= k <= VISUAL:
        raise ValueError(f'TOP_K must be an integer 1-{VISUAL}')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('BATCH_SIZE must be a positive integer')
    return list(layers), k, batch_size


def build_dual_schedule(pending_by_metric):
    """GPU 0 runs all pending layers for priortr_s; GPU 1 runs all pending layers for posterior_p."""
    assignments = []
    for rank, metric in enumerate(METRICS):
        layers = list(pending_by_metric.get(metric, ()))
        if layers:
            assignments.append(dict(rank=rank, metric=metric, layers=layers))
    if not assignments:
        return dict(mode='empty', assignments=[])
    return dict(mode='dual_metric_inlayer', assignments=assignments)
