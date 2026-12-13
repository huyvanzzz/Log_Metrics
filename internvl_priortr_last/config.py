"""Settings for last-token PriorTR (query_aggregation='last') score extraction + before-block0 Top-K benchmark."""
from internvl_topk_benchmark.config import GENERATION  # noqa: F401  (re-exported, read-only reuse)

COUNT = 16817
VISUAL = 1536
LAYERS = 24
DEFAULT_LAYERS = (15, 17)
TOP_K = 64
PRIORTR_EPS = 1e-10
IMG_END_TOKEN_ID = 92545
SCHEMA = 'internvl-priortr-last-benchmark-v1'
SCORE_METRICS = ('prior_q', 'posterior_p_last', 'priortr_s_last')


def config_name(layer, k):
    return f'layer_{layer:02d}_top_{k:04d}'


def validate_options(layers, k, batch_size):
    if (not isinstance(layers, (list, tuple)) or not layers
            or any(type(x) is not int or not 0 <= x < LAYERS for x in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError('LAYER_IDS must contain unique integer indices 0-23 (e.g. [15, 17])')
    if type(k) is not int or not 1 <= k <= VISUAL:
        raise ValueError(f'TOP_K must be an integer 1-{VISUAL}')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('BATCH_SIZE must be a positive integer')
    return list(layers), k, batch_size


def shard_indices(count, rank, shards=2):
    if shards != 2 or rank not in (0, 1):
        raise ValueError('Expected two fixed shards (rank 0 and rank 1)')
    mid = (count + 1) // 2
    return list(range(0, mid)) if rank == 0 else list(range(mid, count))


def build_benchmark_schedule(pending_layers, count, batch_size):
    """Assign >=2 layers across 2 GPUs (e.g. GPU 0 = L15, GPU 1 = L17); shard batches if 1 layer remains."""
    pending = list(pending_layers)
    all_starts = list(range(0, count, batch_size))
    if not pending:
        return dict(mode='empty', tasks=[])
    if len(pending) == 1:
        layer = pending[0]
        mid = (len(all_starts) + 1) // 2
        if mid < len(all_starts):
            return dict(mode='sharded_single_layer', tasks=[
                [dict(layer=layer, batch_starts=all_starts[:mid], finalize_in_worker=False)],
                [dict(layer=layer, batch_starts=all_starts[mid:], finalize_in_worker=False)],
            ])
        return dict(mode='multi_layer', tasks=[[dict(layer=layer, batch_starts=all_starts, finalize_in_worker=True)]])
    mid = (len(pending) + 1) // 2
    gpu0 = [dict(layer=l, batch_starts=all_starts, finalize_in_worker=True) for l in pending[:mid]]
    gpu1 = [dict(layer=l, batch_starts=all_starts, finalize_in_worker=True) for l in pending[mid:]]
    return dict(mode='multi_layer', tasks=[gpu0, gpu1])
