"""Constants and validators for MVPruner Stage-2 at before=16 (attention_layer=15, 1-indexed Layer 16)."""

from __future__ import annotations

SCHEMA = 'internvl-mvpruner-l16-v1'
TEST_COUNT = 16817
VISUAL = 1536
LAYERS = 24
BENCH_BATCH_SIZE = 8

ADAPTER_REPO = 'huyvanzzz/internvl2_5-2b-drivelm-lora-ep1'
ADAPTER_REVISION = 'adde5155af54600fceacecf17c2ae2f4543b6bd3'

METHODS = (
    dict(
        name='mvpruner_l16_153',
        family='mvpruner',
        gpu=0,
        stages=[dict(before=0, keep=200), dict(before=16, keep=60)],
        attention_layer=15,
    ),
    dict(
        name='mvpruner_l16_76',
        family='mvpruner',
        gpu=1,
        stages=[dict(before=0, keep=100), dict(before=16, keep=28)],
        attention_layer=15,
    ),
    dict(
        name='mvpruner_l16_384',
        family='mvpruner',
        gpu=0,
        stages=[dict(before=0, keep=496), dict(before=16, keep=160)],
        attention_layer=15,
    ),
)

CONFIG_NAMES = tuple(m['name'] for m in METHODS)


def method_config(method) -> dict:
    name = method['name'] if isinstance(method, dict) else str(method)
    for item in METHODS:
        if item['name'] == name:
            return dict(item, stages=[dict(s) for s in item['stages']])
    raise ValueError(f'Unknown MVPruner L16 config {name!r}; expected one of {CONFIG_NAMES}')


def layer_token_counts(method, layers: int = LAYERS, visual: int = VISUAL) -> list[int]:
    m = method_config(method) if isinstance(method, str) else method
    schedule = {int(s['before']): int(s['keep']) for s in m['stages']}
    count = int(visual)
    out = []
    for layer in range(int(layers)):
        count = schedule.get(layer, count)
        out.append(count)
    return out


def average_visual_tokens(method) -> float:
    counts = layer_token_counts(method)
    return sum(counts) / len(counts)


def validate_configs(configs) -> list[str]:
    if not configs or any(not isinstance(c, str) for c in configs) or len(set(configs)) != len(configs):
        raise ValueError(f'CONFIGS must be a non-empty list of unique names from {CONFIG_NAMES}')
    unknown = [c for c in configs if c not in CONFIG_NAMES]
    if unknown:
        raise ValueError(f'Unknown configs {unknown}; choose from {CONFIG_NAMES}')
    return [c for c in CONFIG_NAMES if c in configs]
