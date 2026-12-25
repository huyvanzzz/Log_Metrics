"""Constants and validators for full online MAP (arXiv:2608.06411v2)."""

from __future__ import annotations

import re

SCHEMA = 'internvl-map-predictor-v1'
VISUAL = 1536
LAYERS = 24
EPS = 1e-12
REFERENCE_QUESTION = 'What is shown in this image?'
COORD_RE = re.compile(r'<c\d+,CAM_[A-Z_]+,\d+\.\d+,\d+\.\d+>')

ADAPTER_REPO = 'huyvanzzz/internvl2_5-2b-drivelm-lora-ep1'
ADAPTER_REVISION = 'adde5155af54600fceacecf17c2ae2f4543b6bd3'

PREDICTOR_CFG = dict(
    input_dim=2048,
    hidden_dim=256,
    proj_dim=128,
    rope_base=1_000_000.0,
)

SPLIT_CFG = dict(
    val_fraction=0.10,
    chunk_frames=8,
    seed=42,
)

TRAIN_CFG = dict(
    epochs=10,
    batch_size=32,
    lr=3e-4,
    weight_decay=0.01,
    grad_clip=1.0,
    seed=42,
)

EVAL_SPECS = (
    dict(name='MAP_div153', k=153, k0=115, gpu=0),
    dict(name='MAP_div76', k=76, k0=57, gpu=1),
)

EXTRACT_CHUNK_SIZE = 256
EXTRACT_BATCH_SIZE = 4
BENCH_BATCH_SIZE = 8


def validate_eval_specs(specs) -> list[dict]:
    if not specs:
        raise ValueError('EVAL_SPECS must be non-empty')
    seen = set()
    out = []
    for item in specs:
        name = str(item['name'])
        k = int(item['k'])
        k0 = int(item['k0'])
        gpu = int(item['gpu'])
        if name in seen:
            raise ValueError(f'Duplicate config name: {name}')
        if not (1 <= k0 <= k <= VISUAL):
            raise ValueError(f'{name}: expected 1 <= k0 <= k <= {VISUAL}, got k0={k0}, k={k}')
        if gpu not in (0, 1):
            raise ValueError(f'{name}: gpu must be 0 or 1, got {gpu}')
        seen.add(name)
        out.append(dict(name=name, k=k, k0=k0, gpu=gpu))
    return out
