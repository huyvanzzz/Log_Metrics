"""Constants and validators for 24-layer test mean-query attention & Layer 7-20 Top-76 benchmark."""

from __future__ import annotations

SCHEMA = 'internvl-layer-mean-bench-v1'
TEST_COUNT = 16817
VISUAL = 1536
LAYERS = 24
DEFAULT_LAYERS = tuple(range(7, 21))
DEFAULT_TOP_K = 76
EXTRACT_BATCH_SIZE = 4
EXTRACT_CHUNK_SIZE = 256
BENCH_BATCH_SIZE = 8

ADAPTER_REPO = 'huyvanzzz/internvl2_5-2b-drivelm-lora-ep1'
ADAPTER_REVISION = 'adde5155af54600fceacecf17c2ae2f4543b6bd3'


def validate_layers(layers) -> list[int]:
    if not layers:
        raise ValueError('LAYER_IDS must be a non-empty list of unique integers in 0..23')
    out = []
    seen = set()
    for raw in layers:
        if isinstance(raw, bool) or not isinstance(raw, int) or not (0 <= raw < LAYERS):
            raise ValueError(f'Invalid layer index: {raw!r} (expected int in 0..{LAYERS - 1})')
        if raw in seen:
            raise ValueError(f'Duplicate layer index: {raw}')
        seen.add(raw)
        out.append(raw)
    return out


def validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= VISUAL):
        raise ValueError(f'TOP_K must be an int in 1..{VISUAL}, got {top_k!r}')
    return top_k


def config_name(layer: int, top_k: int) -> str:
    return f'layer_{int(layer):02d}_top{int(top_k):04d}'


def split_layers_for_gpus(layers: list[int], num_gpus: int = 2) -> list[list[int]]:
    layers = list(layers)
    if num_gpus <= 1 or len(layers) <= 1:
        return [layers] if layers else []
    n = len(layers)
    shards = [layers[(r * n) // num_gpus:((r + 1) * n) // num_gpus] for r in range(num_gpus)]
    return [s for s in shards if s]
