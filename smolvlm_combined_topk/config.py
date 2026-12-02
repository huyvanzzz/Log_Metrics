"""Legacy Top-32 defaults and explicit configurable combined experiments."""
LAYER_IDS = (10,15,16,17,21,22,23,25,26,27)
LAYERS = LAYER_IDS
BATCH_SIZE = 64
K = 32
MAX_NEW_TOKENS = 512
TEST_COUNT = 16817
CONFIGS = tuple(f'layer_{layer:02d}' for layer in LAYER_IDS)
FORMAT = 'smolvlm_combined_visual_per_sample_fp32_v1'
FORMULA = 'mean_heads(A)[q,v] + sum(nonvisual valid t != q, mean_heads(A)[q,t] * mean_heads(A)[t,v])'

def validate_settings(value):
    """Validate explicit settings without changing legacy defaults."""
    if not isinstance(value, dict) or set(value) not in ({'top_k','layer_indices'}, {'top_k','layer_indices','worker_assignment'}):
        raise ValueError('Expected top_k and layer_indices settings')
    k, layers = value['top_k'], value['layer_indices']
    if type(k) is not int or not 1 <= k <= 384:
        raise ValueError('top_k must be an integer from 1 to 384')
    if (not isinstance(layers,list) or not layers or any(type(i) is not int or not 0 <= i < 30 for i in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError('layer_indices must be unique integer indices 0..29')
    names=[f'layer_{i:02d}' for i in layers]; middle=(len(names)+1)//2
    assignment={'0':names[:middle], '1':names[middle:]}
    if 'worker_assignment' in value and value['worker_assignment'] != assignment:
        raise ValueError('Worker assignment differs from ordered layer schedule')
    return dict(top_k=k, layer_indices=list(layers), worker_assignment=assignment)


def load_settings(path):
    import json
    from pathlib import Path
    return validate_settings(json.loads(Path(path).read_text(encoding='utf-8')))


def run_settings(run):
    identity=run.get('identity',run)
    top=run.get('settings'); inner=identity.get('settings')
    if top is None and inner is None: return None
    settings=validate_settings(top if top is not None else inner)
    if inner is not None and validate_settings(inner) != settings:
        raise ValueError('Run settings disagree with identity')
    if 'k' in identity and (type(identity['k']) is not int or identity['k'] != settings['top_k']):
        raise ValueError('Run budget differs from settings')
    if 'layer_ids' in identity and identity['layer_ids'] != settings['layer_indices']:
        raise ValueError('Run layer identity differs from settings')
    return settings


def run_layers(run):
    settings=run_settings(run)
    return tuple(settings['layer_indices']) if settings else LAYER_IDS


def run_k(run):
    settings=run_settings(run)
    return settings['top_k'] if settings else K


def run_configs(run):
    return tuple(f'layer_{i:02d}' for i in run_layers(run))


def assert_settings(run, settings):
    if settings is not None and validate_settings(settings) != run_settings(run):
        raise ValueError('Run settings incompatible; choose a new OUTPUT')


def worker_configs(worker, run=None):
    if type(worker) is not int or worker not in (0,1):
        raise ValueError('Select worker 0/1')
    settings=run_settings(run) if run is not None else None
    return tuple(settings['worker_assignment'][str(worker)]) if settings else CONFIGS[worker*5:(worker+1)*5]


def active_workers(run):
    return tuple(rank for rank in (0,1) if worker_configs(rank,run))
