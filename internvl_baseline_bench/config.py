"""Five fixed configurations, generation policy and the two-GPU schedule.

Layer indices are 0-based over the 24 InternLM2 layers. A stage with ``before=b`` keeps ``keep`` visual
tokens for layers ``b`` onward; the attention that ranks the tokens is taken at layer ``b - 1``.
"""
from internvl_topk_benchmark.config import GENERATION  # noqa: F401  (re-exported, read-only reuse)

COUNT = 16817
VISUAL = 1536
LAYERS = 24
SCHEMA = 'internvl-baseline-bench-v1'
FAMILIES = ('base', 'mvpruner', 'fastv')

METHODS = (
    dict(name='base', family='base', stages=[], attention_layer=None),
    dict(name='mvpruner_153', family='mvpruner', stages=[dict(before=0, keep=262), dict(before=12, keep=45)],
         attention_layer=11),
    dict(name='mvpruner_76', family='mvpruner', stages=[dict(before=0, keep=141), dict(before=12, keep=13)],
         attention_layer=11),
    dict(name='fastv_153', family='fastv', stages=[dict(before=2, keep=153)], attention_layer=1),
    dict(name='fastv_76', family='fastv', stages=[dict(before=2, keep=76)], attention_layer=1),
)


def method_config(method):
    name = method['name'] if isinstance(method, dict) else method
    for value in METHODS:
        if value['name'] == name:
            return value
    raise ValueError(f'Unknown configuration {name!r}')


def config_name(method):
    return method_config(method)['name']


def layer_token_counts(method, layers=LAYERS, visual=VISUAL):
    """Visual tokens seen by each layer."""
    schedule = {s['before']: s['keep'] for s in method['stages']}
    count, result = visual, []
    for layer in range(layers):
        count = schedule.get(layer, count)
        result.append(count)
    return result


def average_visual_tokens(method):
    counts = layer_token_counts(method_config(method))
    return sum(counts) / len(counts)


def validate_options(configs, batch_size):
    """Return the requested configurations in canonical METHODS order."""
    if (not isinstance(configs, (list, tuple)) or not configs
            or any(not isinstance(c, str) for c in configs) or len(set(configs)) != len(configs)):
        raise ValueError('CONFIGS must be a non-empty list of unique configuration names')
    known = [m['name'] for m in METHODS]
    unknown = [c for c in configs if c not in known]
    if unknown:
        raise ValueError(f'Unknown configurations: {unknown}; choose from {known}')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('BATCH_SIZE must be a positive integer')
    return [name for name in known if name in configs]


# Fixed GPU for each configuration when both GPUs have work.
GPU_OF = dict(base=0, fastv_76=0, mvpruner_153=1, mvpruner_76=1, fastv_153=1)


def build_schedule(pending_configs, count, batch_size):
    """Two GPUs. With two or more pending configs each goes to its GPU in ``GPU_OF`` (GPU 0: base, fastv_76;
    GPU 1: mvpruner_153, mvpruner_76, fastv_153). If that would leave a GPU idle, the pending configs are split
    in half instead. A single pending config has its batches sharded across the GPUs; the parent finalizes it."""
    order = [m['name'] for m in METHODS]
    pending = sorted(pending_configs, key=order.index)
    starts = list(range(0, count, batch_size))
    if not pending:
        return dict(mode='empty', tasks=[])
    if len(pending) == 1:
        config, mid = pending[0], (len(starts) + 1) // 2
        if mid < len(starts):
            return dict(mode='sharded_single_config', tasks=[
                [dict(config=config, batch_starts=starts[:mid], finalize_in_worker=False)],
                [dict(config=config, batch_starts=starts[mid:], finalize_in_worker=False)]])
        return dict(mode='multi_config',
                    tasks=[[dict(config=config, batch_starts=starts, finalize_in_worker=True)], []])
    first = [c for c in pending if GPU_OF[c] == 0]
    if not first or len(first) == len(pending):
        first = pending[:(len(pending) + 1) // 2]
    second = [c for c in pending if c not in first]
    task = lambda c: dict(config=c, batch_starts=starts, finalize_in_worker=True)
    return dict(mode='multi_config', tasks=[[task(c) for c in first], [task(c) for c in second]])
