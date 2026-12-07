"""Configuration and validation for Visual Attention Sink (arXiv:2503.03321 Fig. 3)."""
from internvl_benchmark.cache import CAMERAS

LAYERS = 24
VISUAL_TOKENS = 1536
TOKENS_PER_CAMERA = 256
GRID_SIZE = 16
SEED = 42

DEFAULT_SAMPLE_COUNT = 1000
DEFAULT_CALIBRATION_COUNT = 128
DEFAULT_TAU = 20.0
DEFAULT_FALLBACK_MIN_K = 4
DEFAULT_MAX_SINK_RATIO = 0.15
DEFAULT_BATCH_SIZE = 4
DEFAULT_MAX_WORKERS = 1
DEFAULT_REP_LAYERS = (1, 6, 12, 18, 23)

GENERATION = dict(
    do_sample=False,
    num_beams=1,
    max_new_tokens=512,
    use_cache=True,
    eos_token_id=92542,
    pad_token_id=2,
    repetition_penalty=1.0,
    no_repeat_ngram_size=0,
    min_length=0,
    min_new_tokens=0,
    output_attentions=False,
    output_hidden_states=False,
    return_dict_in_generate=False,
)


def validate_options(
    *,
    sample_count=DEFAULT_SAMPLE_COUNT,
    calibration_count=DEFAULT_CALIBRATION_COUNT,
    tau=DEFAULT_TAU,
    fallback_min_k=DEFAULT_FALLBACK_MIN_K,
    max_sink_ratio=DEFAULT_MAX_SINK_RATIO,
    batch_size=DEFAULT_BATCH_SIZE,
    max_workers=DEFAULT_MAX_WORKERS,
):
    """Validate user-configurable experiment parameters."""
    if sample_count is not None and (type(sample_count) is not int or sample_count < 1):
        raise ValueError("sample_count must be a positive integer or None (full)")
    if type(calibration_count) is not int or calibration_count < 1:
        raise ValueError("calibration_count must be a positive integer")
    if not isinstance(tau, (int, float)) or isinstance(tau, bool) or tau <= 0:
        raise ValueError("tau must be a positive number")
    if type(fallback_min_k) is not int or not 1 <= fallback_min_k <= VISUAL_TOKENS:
        raise ValueError("fallback_min_k must be in 1..1536")
    if isinstance(max_sink_ratio, (int, float)) is False or isinstance(max_sink_ratio, bool) or not 0 < max_sink_ratio <= 1.0:
        raise ValueError("max_sink_ratio must be in (0, 1.0]")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(max_workers) is not int or max_workers not in (1, 2):
        raise ValueError("max_workers must be 1 or 2")
    return dict(
        sample_count=sample_count,
        calibration_count=calibration_count,
        tau=float(tau),
        fallback_min_k=fallback_min_k,
        max_sink_ratio=float(max_sink_ratio),
        batch_size=batch_size,
        max_workers=max_workers,
    )
