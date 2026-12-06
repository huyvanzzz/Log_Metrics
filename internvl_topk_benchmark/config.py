"""User-selectable settings, independent of the historical timing protocol."""
COUNT=16817
VISUAL=1536
LAYERS=24
SCHEMA='internvl-offline-attention-topk-v1'
GENERATION=dict(do_sample=False,num_beams=1,max_new_tokens=512,use_cache=True,
    eos_token_id=92542,pad_token_id=2,repetition_penalty=1.,no_repeat_ngram_size=0,
    min_length=0,min_new_tokens=0,forced_bos_token_id=None,forced_eos_token_id=None,
    output_attentions=False,output_hidden_states=False,output_scores=False,
    return_dict_in_generate=False)


def validate_options(layers,k,batch_size):
    if not isinstance(layers,(list,tuple)) or not layers or any(type(x) is not int or not 0<=x<LAYERS for x in layers) or len(set(layers))!=len(layers):
        raise ValueError('LAYER_IDS must contain unique integer indices 0–23; fill it before preparing artifacts')
    if type(k) is not int or not 1<=k<=VISUAL:raise ValueError('TOP_K must be an integer 1–1536')
    if type(batch_size) is not int or batch_size<1:raise ValueError('BATCH_SIZE must be a positive integer')
    return list(layers),k,batch_size


def assignments(layers):
    mid=(len(layers)+1)//2
    return [list(layers[:mid])]+([list(layers[mid:])] if mid<len(layers) else [])


def config_name(layer,k):return f'layer_{layer:02d}_top_{k:04d}'
