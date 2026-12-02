"""Legacy Top-32 registry and explicit configurable export-only experiments."""
import json
from pathlib import Path
BATCH_SIZE = 64
K = 32
MAX_NEW_TOKENS = 512
TEST_COUNT = 16817
LAYERS = (0, 1, 2, 9, 10, 11, 15, 16, 17, 21, 22, 23, 25, 26, 27)
CONFIGS = tuple(f'layer_{i:02d}' for i in LAYERS) + ('base',)
CONFIG_SETS = {'first': CONFIGS[:8], 'second': CONFIGS[8:]}
POLICY = 'single_layer_global_top32_keep_original_rope_compact_physical_cache_greedy512_v1'
FLEXIBLE_POLICY = 'single_layer_global_topk_keep_original_rope_compact_physical_cache_greedy512_v1'

def validate_settings(value):
    if not isinstance(value,dict) or set(value) not in ({'top_k','layer_indices'},{'top_k','layer_indices','worker_assignment'}):
        raise ValueError('Expected top_k and layer_indices settings')
    k=value['top_k'];layers=value['layer_indices']
    if type(k) is not int or not 1<=k<=384:
        raise ValueError('top_k must be an integer from 1 to 384')
    if (not isinstance(layers,list) or not layers or any(type(i) is not int or not 0<=i<30 for i in layers)
            or len(set(layers))!=len(layers)):
        raise ValueError('layer_indices must be unique integer indices 0..29')
    names=[f'layer_{i:02d}' for i in layers];middle=(len(names)+1)//2
    assignment={'0':names[:middle],'1':names[middle:]}
    if 'worker_assignment' in value and value['worker_assignment']!=assignment:
        raise ValueError('Worker assignment differs from ordered layer schedule')
    return dict(top_k=k,layer_indices=list(layers),worker_assignment=assignment)

def load_settings(path):
    return validate_settings(json.loads(Path(path).read_text(encoding='utf-8')))

def run_settings(run):
    identity=run.get('identity',run)
    if 'settings' not in identity:
        return None
    settings=validate_settings(identity['settings'])
    if 'k' in identity and (type(identity['k']) is not int or identity['k']!=settings['top_k']):
        raise ValueError('Run budget k differs from settings.top_k')
    return settings

def run_k(run):
    settings=run_settings(run)
    return settings['top_k'] if settings else K

def run_configs(run):
    settings=run_settings(run)
    return tuple(f'layer_{i:02d}' for i in settings['layer_indices']) if settings else CONFIGS

def config_layer(name,run=None):
    names=run_configs(run) if run is not None else CONFIGS
    if name not in names:
        raise ValueError(f'Unknown config: {name}')
    return None if name=='base' else int(name.split('_')[1])

def worker_configs(config_set,worker,run=None,settings=None):
    if type(worker) is not int or worker not in (0,1):raise ValueError('Select worker 0/1')
    chosen=validate_settings(settings) if settings is not None else (run_settings(run) if run is not None else None)
    if chosen is not None:
        if config_set!='custom':raise ValueError('Configured experiments use custom config set')
        return tuple(chosen['worker_assignment'][str(worker)])
    if config_set not in CONFIG_SETS:raise ValueError('Select first/second')
    return CONFIG_SETS[config_set][worker*4:worker*4+4]

def active_workers(config_set,run=None,settings=None):
    return tuple(rank for rank in (0,1) if worker_configs(config_set,rank,run,settings))
