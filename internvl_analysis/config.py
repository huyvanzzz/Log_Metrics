"""Approved measurement definitions; training and benchmark recipes are separate."""
LAYERS=tuple(range(24))
RANKING_LAYERS=(1,6,12,18,23)
LAYER_GROUPS=tuple((i,i+3) for i in range(0,24,4))
VISUAL_TOKENS=1536
BATCH_SIZE=16
QUERY_CHUNK=8
MAX_NEW_TOKENS=64
TOP_K=64
SEED=42
COUNTS={'prompt':16817,'generated':1000,'probing':2581}
SCHEMA='internvl-analysis-v1'
POLICY=dict(query='last_valid_native_prompt_or_generated_content_including_self',
    forward='fp16_sdpa',attention='post_rope_qk_fp32_all_valid_causal_keys_softmax',
    mean_order='heads_then_queries_then_equal_samples',image_renormalization=False,
    precision='fp16_forward_fp32_logits_scores',batch_size=16,max_new_tokens=64,
    generation='greedy_natural_eos',query_chunk=8,layers=list(LAYERS),
    ranking_layers=list(RANKING_LAYERS),layer_groups=[list(g) for g in LAYER_GROUPS],
    causal='zero_projected_embeddings_before_block0_geometric_mean_probability_ratio',
    localization='literal_unique_phrase_global_peak_16x16_bbox_center_inclusive',seed=42,k=TOP_K)


def validate_batch_size(value):
    if type(value) is not int or value < 1:
        raise ValueError("batch_size must be a positive integer")
    return value


def validate_top_k(value):
    if type(value) is not int or not 1 <= value <= VISUAL_TOKENS:
        raise ValueError(f"top_k must be an integer from 1 to {VISUAL_TOKENS}")
    return value
