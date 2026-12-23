"""Fixed settings of the efficiency benchmark. The five configurations come from internvl_baseline_bench (read-only)."""
from internvl_baseline_bench.config import METHODS, method_config  # noqa: F401  (read-only reuse)
from internvl_router.config import LLM  # noqa: F401

SCHEMA = 'internvl-efficiency-v1'
CONFIGS = tuple(m['name'] for m in METHODS)

SAMPLE_COUNT = 2000
SAMPLE_SEED = 42
SAMPLE_FILE = 'efficiency_sample_ids.json'
WARMUP = 10
# Decode is a fixed micro-benchmark: exactly DECODE_STEPS decode steps per sample after the prefill token, EOS ignored,
# so that every dataset (DriveLM, DriveLMM-o1, MAPLM, ...) reports Decode (ms/tok) under one identical protocol.
DECODE_STEPS = 32
EOS_TOKEN_ID = 92542          # <|im_end|>; ignored while timing decode, only recorded in environment.json
VISUAL_TOKENS = 1536
LAYERS = 24
# InternVL2.5-2B language model (InternLM2-1.8B) KV geometry, FP16.
KV_HEADS = LLM['kv_heads']
HEAD_DIM = LLM['head_dim']
DTYPE_BYTES = 2
KV_TOLERANCE_MB = 1e-4

# Representativeness thresholds of the 2,000-question subset.
PROMPT_LEN_TOLERANCE_PCT = 1.0
MEAN_K_TOLERANCE = 0.5
GEN_LEN_TOLERANCE_PCT = 2.0


def known_configs():
    """The five baselines in canonical order, then every other registered adapter in registration order."""
    from .adapters import available  # late import: adapters needs this module
    registered = available()
    return list(CONFIGS) + [name for name in registered if name not in CONFIGS]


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
