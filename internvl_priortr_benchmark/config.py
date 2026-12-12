"""Settings for the offline PriorTR (priortr_s) Top-K benchmark. Independent of existing benchmark packages."""
from internvl_topk_benchmark.config import GENERATION  # noqa: F401  (re-exported, read-only reuse)

COUNT = 16817
VISUAL = 1536
LAYERS = 24
TOP_K = 64
SCORE_METRIC = 'priortr_s'
SCHEMA = 'internvl-offline-priortr-topk-v1'


def config_name(layer, k):
    return f'layer_{layer:02d}_top_{k:04d}'


def validate_options(layers, k, batch_size):
    if (not isinstance(layers, (list, tuple)) or not layers
            or any(type(x) is not int or not 0 <= x < LAYERS for x in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError('LAYER_IDS must contain unique integer indices 0-23; fill it before preparing artifacts')
    if type(k) is not int or not 1 <= k <= VISUAL:
        raise ValueError(f'TOP_K must be an integer 1-{VISUAL}')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('BATCH_SIZE must be a positive integer')
    return list(layers), k, batch_size


def build_schedule(pending_layers, count, batch_size):
    """Return the GPU task layout.

    >=2 pending layers: layers are split between the two GPUs, each GPU runs every batch of its layers.
    1 pending layer: the batch offsets of that layer are split between the two GPUs (disjoint halves).
    """
    pending_layers = list(pending_layers)
    all_starts = list(range(0, count, batch_size))
    if not pending_layers:
        return dict(mode='empty', tasks=[])
    if len(pending_layers) == 1:
        layer = pending_layers[0]
        mid = (len(all_starts) + 1) // 2
        if mid < len(all_starts):
            return dict(mode='sharded_single_layer', tasks=[
                [dict(layer=layer, batch_starts=all_starts[:mid], finalize_in_worker=False)],
                [dict(layer=layer, batch_starts=all_starts[mid:], finalize_in_worker=False)]])
        return dict(mode='multi_layer', tasks=[[dict(layer=layer, batch_starts=all_starts, finalize_in_worker=True)]])
    mid = (len(pending_layers) + 1) // 2
    gpu0 = [dict(layer=l, batch_starts=all_starts, finalize_in_worker=True) for l in pending_layers[:mid]]
    gpu1 = [dict(layer=l, batch_starts=all_starts, finalize_in_worker=True) for l in pending_layers[mid:]]
    return dict(mode='multi_layer', tasks=[gpu0, gpu1])
