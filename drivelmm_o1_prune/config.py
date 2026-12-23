"""The four fixed configurations, the generation policy and per-layer visual-token counts.

Ported from the 2B repo `internvl_baseline_bench/config.py` (METHODS, method_config, layer_token_counts) and
`internvl_baseline_bench/engine.py` (validate_method), re-targeted to the 32 InternLM2 layers of DriveLMM-o1.

Layer indices are 0-based. A stage with ``before=b`` keeps ``keep`` visual tokens for layers ``b`` onward; the attention that
ranks the tokens is taken at layer ``b - 1``. MVPruner: stage 1 (DRA+CCTS) before layer 0, stage 2 (IRA+ITS) before layer 16
from the attention of layer 15 (MVPruner drivelmm-o1/evaluation/inference.py:95-124). FastV: last prompt token attention
at layer 1, top-k kept from layer 2.
"""
VISUAL = 1536
NUM_VIEWS = 6
LAYERS = 32
FAMILIES = ('base', 'mvpruner', 'fastv')

CONFIGS = (
    dict(name='mvpruner_153', family='mvpruner', stages=[dict(before=0, keep=262), dict(before=16, keep=45)], attention_layer=15),
    dict(name='mvpruner_76', family='mvpruner', stages=[dict(before=0, keep=141), dict(before=16, keep=13)], attention_layer=15),
    dict(name='fastv_153', family='fastv', stages=[dict(before=2, keep=153)], attention_layer=1),
    dict(name='fastv_76', family='fastv', stages=[dict(before=2, keep=76)], attention_layer=1),
)

# Same keyword arguments as the base run (drivelmm_o1.runner.Engine.generate); eos/pad ids come from the tokenizer.
GENERATION = dict(do_sample=False, num_beams=1, max_new_tokens=2000, min_new_tokens=1)
EOS_TEXT = '<|im_end|>'
BATCH_SIZE = 4
DTYPE = 'bfloat16'


def method_config(name):
    for value in CONFIGS:
        if value['name'] == name:
            return value
    raise ValueError(f'Unknown configuration {name!r}; choose from {[c["name"] for c in CONFIGS]}')


def validate_method(method):
    family, stages = method.get('family'), method.get('stages')
    if family not in FAMILIES:
        raise ValueError(f'Unknown family {family!r}; expected one of {FAMILIES}')
    if not isinstance(stages, list) or [s['before'] for s in stages] != sorted({s['before'] for s in stages}):
        raise ValueError('Stages need strictly increasing layer indices')
    layer = method.get('attention_layer')
    if family == 'base':
        if stages or layer is not None:
            raise ValueError('base has no stages and no attention layer')
    elif family == 'mvpruner':
        if len(stages) != 2 or stages[0]['before'] != 0 or layer != stages[1]['before'] - 1:
            raise ValueError('mvpruner needs stages at layer 0 and layer b with attention_layer b-1')
    elif len(stages) != 1 or stages[0]['before'] < 1 or layer != stages[0]['before'] - 1:
        raise ValueError('fastv needs one stage at layer b >= 1 with attention_layer b-1')
    return method


def layer_token_counts(method, layers=LAYERS, visual=VISUAL):
    """Visual tokens seen by each layer."""
    schedule = {s['before']: s['keep'] for s in method['stages']}
    count, result = visual, []
    for layer in range(layers):
        count = schedule.get(layer, count)
        result.append(count)
    return result


def mean_visual_tokens(name):
    counts = layer_token_counts(method_config(name))
    return sum(counts) / len(counts)
