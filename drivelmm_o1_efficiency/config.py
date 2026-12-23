"""Fixed settings of the efficiency benchmark (2B source: internvl_efficiency/config.py).

The four pruning configurations come from drivelmm_o1_prune.config (read-only); `base` is added here (no stage)."""
from drivelmm_o1_prune.config import CONFIGS as PRUNE_CONFIGS, LAYERS, VISUAL as VISUAL_TOKENS  # noqa: F401  (read-only reuse)

SCHEMA = 'drivelmm-o1-efficiency-v1'
BASE = dict(name='base', family='base', stages=[], attention_layer=None)
METHODS = (BASE,) + tuple(PRUNE_CONFIGS)
CONFIGS = tuple(m['name'] for m in METHODS)
DEFAULT_CONFIGS = ('base', 'mvpruner_153', 'fastv_153')       # the 90% reduction row

SAMPLE_FILE = 'efficiency_sample_ids.json'                   # default sample: every test question in file order (4,634)
WARMUP = 10
# Decode is a fixed micro-benchmark: exactly DECODE_STEPS decode steps per sample after the prefill token, EOS ignored,
# identical on every dataset (DriveLM, DriveLMM-o1, MAPLM, ...).
DECODE_STEPS = 32
EOS_TEXT = '<|im_end|>'                                      # ignored while timing decode, recorded in environment.json
DTYPE = 'bfloat16'
KV_TOLERANCE_MB = 1e-4
PROMPT_LEN_TOLERANCE_PCT = 1.0


def method_config(name):
    for method in METHODS:
        if method['name'] == name:
            return method
    raise ValueError(f'Unknown configuration {name!r}; choose from {list(CONFIGS)}')


def known_configs():
    """The five configurations in canonical order, then every other registered adapter in registration order."""
    from .adapters import available  # late import: adapters needs this module
    return list(CONFIGS) + [name for name in available() if name not in CONFIGS]


def validate_configs(configs):
    """Requested configurations in canonical order; unknown, duplicate or empty requests are errors."""
    if (not isinstance(configs, (list, tuple)) or not configs or any(not isinstance(c, str) for c in configs)
            or len(set(configs)) != len(configs)):
        raise ValueError('configs must be a non-empty list of unique configuration names')
    known = known_configs()
    unknown = [c for c in configs if c not in known]
    if unknown:
        raise ValueError(f'Unknown configurations {unknown}; choose from {known}')
    return [c for c in known if c in configs]
