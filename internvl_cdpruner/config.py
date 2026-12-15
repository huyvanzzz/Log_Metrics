"""User-selectable CDPruner settings and validation."""

COUNT = 16817
VISUAL = 1536
LAYERS = 24
PRE_LLM = 'pre_llm'
DEFAULT_LAYERS = [PRE_LLM, 8, 15, 16, 17]
DEFAULT_RELEVANCE_SIGN = -1
SCHEMA = 'internvl-cdpruner-topk-v1'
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
    forced_bos_token_id=None,
    forced_eos_token_id=None,
    output_attentions=False,
    output_hidden_states=False,
    return_dict_in_generate=False,
)


def normalize_layer(value):
    """Normalize layer spec: 'pre_llm' or -1 -> 'pre_llm', 0..23 -> int."""
    if value == PRE_LLM or (type(value) is int and value == -1):
        return PRE_LLM
    if type(value) is int and 0 <= value < LAYERS:
        return value
    raise ValueError("LAYER_IDS elements must be 'pre_llm' (or -1) or integer 0-23")


def validate_options(layers, k, batch_size, relevance_sign=DEFAULT_RELEVANCE_SIGN):
    if not isinstance(layers, (list, tuple)) or not layers:
        raise ValueError("LAYER_IDS must be a non-empty list of 'pre_llm' and/or integers 0-23")
    normalized = [normalize_layer(x) for x in layers]
    if len(set(normalized)) != len(normalized):
        raise ValueError('LAYER_IDS must contain unique layer specs')
    if type(k) is not int or not 1 <= k <= VISUAL:
        raise ValueError('TOP_K must be an integer 1-1536')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('BATCH_SIZE must be a positive integer')
    if relevance_sign not in (1, -1) or isinstance(relevance_sign, bool):
        raise ValueError('RELEVANCE_SIGN must be 1 or -1')
    return normalized, k, batch_size, int(relevance_sign)


def assignments(layers):
    mid = (len(layers) + 1) // 2
    return [list(layers[:mid])] + ([list(layers[mid:])] if mid < len(layers) else [])


def config_name(layer, k):
    layer = normalize_layer(layer)
    if layer == PRE_LLM:
        return f'pre_llm_top_{k:04d}'
    return f'layer_{layer:02d}_top_{k:04d}'


def layer_tag(layer):
    layer = normalize_layer(layer)
    return PRE_LLM if layer == PRE_LLM else f'{layer:02d}'
