"""Configuration and 2-GPU load-balanced scheduler for Head-Subset Top-K before-block-0 benchmark."""
from __future__ import annotations

from internvl_topk_benchmark.config import GENERATION  # noqa: F401  (re-exported, read-only)

COUNT = 16817
VISUAL = 1536
NUM_LAYERS = 24
NUM_HEADS = 16
TOP_K = 64
SCHEMA = 'internvl-head-topk-benchmark-v1'

DEFAULT_HEAD_CONFIGS = (
    {'name': 'L16_loc6', 'layer': 16, 'heads': [0, 4, 5, 8, 12, 13]},
    {'name': 'L17_top2', 'layer': 17, 'heads': [0, 10]},
    {'name': 'L17_loc6', 'layer': 17, 'heads': [0, 1, 6, 7, 10, 15]},
)


def config_folder_name(cfg_name: str, k: int) -> str:
    return f'{cfg_name}_top_{int(k):04d}'


def validate_options(head_configs, k: int, batch_size: int):
    if not isinstance(head_configs, (list, tuple)) or not head_configs:
        raise ValueError('HEAD_CONFIGS must be a non-empty list of {name, layer, heads} dicts')
    normalized = []
    seen_names = set()
    for entry in head_configs:
        if not isinstance(entry, dict):
            raise ValueError('Each HEAD_CONFIGS entry must be a dict with keys name, layer, heads')
        name = str(entry.get('name', '')).strip()
        if not name or any(ch in name for ch in ('/', '\\', ' ', '..')):
            raise ValueError(f'Invalid config name: {name!r}')
        if name in seen_names:
            raise ValueError(f'Duplicate config name: {name!r}')
        seen_names.add(name)

        layer = entry.get('layer')
        if type(layer) is not int or not 0 <= layer < NUM_LAYERS:
            raise ValueError(f'Config {name}: layer must be int in [0, {NUM_LAYERS - 1}], got {layer!r}')

        heads = entry.get('heads')
        if (not isinstance(heads, (list, tuple)) or not heads
                or any(type(h) is not int or not 0 <= h < NUM_HEADS for h in heads)
                or len(set(heads)) != len(heads)):
            raise ValueError(f'Config {name}: heads must be unique ints in [0, {NUM_HEADS - 1}]')

        normalized.append({'name': name, 'layer': int(layer), 'heads': [int(h) for h in heads]})

    if type(k) is not int or not 1 <= k <= VISUAL:
        raise ValueError(f'TOP_K must be an integer in [1, {VISUAL}]')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('BATCH_SIZE must be a positive integer')
    return normalized, int(k), int(batch_size)


def unique_layers_from_configs(head_configs):
    return sorted({int(c['layer']) for c in head_configs})


def shard_indices(count: int, rank: int, shards: int = 2):
    if shards != 2 or rank not in (0, 1):
        raise ValueError('Expected two fixed shards (rank 0 and rank 1)')
    mid = (count + 1) // 2
    return list(range(0, mid)) if rank == 0 else list(range(mid, count))


def build_benchmark_schedule(pending_names, count: int, batch_size: int):
    """Balance any number of pending configs evenly across 2 GPUs (odd tail config is split 50/50)."""
    pending = list(pending_names)
    all_starts = list(range(0, count, batch_size))
    if not pending:
        return dict(mode='empty', tasks=[])

    gpu0 = []
    gpu1 = []
    # Pair off full configs 1-to-1 across GPU 0 and GPU 1
    pair_count = len(pending) // 2
    for idx in range(pair_count):
        gpu0.append(dict(name=pending[2 * idx], batch_starts=all_starts, finalize_in_worker=True))
        gpu1.append(dict(name=pending[2 * idx + 1], batch_starts=all_starts, finalize_in_worker=True))

    # If an odd config remains (e.g. the 3rd config), split its batches 50/50 across both GPUs
    if len(pending) % 2 == 1:
        tail = pending[-1]
        mid = (len(all_starts) + 1) // 2
        if mid < len(all_starts):
            gpu0.append(dict(name=tail, batch_starts=all_starts[:mid], finalize_in_worker=False))
            gpu1.append(dict(name=tail, batch_starts=all_starts[mid:], finalize_in_worker=False))
        else:
            gpu0.append(dict(name=tail, batch_starts=all_starts, finalize_in_worker=True))

    tasks = [t for t in (gpu0, gpu1) if t]
    mode = 'balanced_two_gpu' if len(tasks) == 2 else 'single_gpu'
    return dict(mode=mode, tasks=tasks)
