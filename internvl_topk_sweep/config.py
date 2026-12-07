"""Ordered layer owners and sequential K configurations, without baselines."""
from internvl_topk_benchmark.config import COUNT, GENERATION, VISUAL, LAYERS, config_name

SCHEMA='internvl-layer-topk-sweep-v1'


def validate_options(layer_ids,top_k_values,batch_size):
    if (not isinstance(layer_ids,(list,tuple)) or not 1<=len(layer_ids)<=2
            or any(type(x) is not int or not 0<=x<LAYERS for x in layer_ids)
            or len(set(layer_ids))!=len(layer_ids)):
        raise ValueError('LAYER_IDS must contain one or two unique integer indices 0–23')
    if (not isinstance(top_k_values,(list,tuple)) or not top_k_values
            or any(type(x) is not int or not 1<=x<=VISUAL for x in top_k_values)
            or len(set(top_k_values))!=len(top_k_values)):
        raise ValueError('TOP_K_VALUES must contain unique integers 1–1536')
    if type(batch_size) is not int or batch_size<1:raise ValueError('BATCH_SIZE must be a positive integer')
    return list(layer_ids),list(top_k_values),batch_size


def configs(layer_ids,top_k_values):
    layers,ks,_=validate_options(layer_ids,top_k_values,1)
    return [dict(layer=layer,k=k,name=config_name(layer,k),rank=rank)
            for rank,layer in enumerate(layers) for k in ks]


def assignments(layer_ids,top_k_values,pending_names=None):
    values=configs(layer_ids,top_k_values)
    pending={c['name'] for c in values} if pending_names is None else set(pending_names)
    if pending-{c['name'] for c in values}:raise ValueError('Unknown pending config')
    return {str(rank):[c for c in values if c['rank']==rank and c['name'] in pending]
            for rank in range(len(layer_ids)) if any(c['rank']==rank and c['name'] in pending for c in values)}
