"""Fixed two-method full-corpus online pruning protocol."""
COUNT=16817
VISUAL=1536
LAYERS=24
SCHEMA='online-pruning-v1'
GENERATION=dict(do_sample=False,num_beams=1,max_new_tokens=512,use_cache=True,
    eos_token_id=92542,pad_token_id=2,repetition_penalty=1.,no_repeat_ngram_size=0,
    min_length=0,min_new_tokens=0,forced_bos_token_id=None,forced_eos_token_id=None,
    output_attentions=False,output_hidden_states=False,output_scores=False,
    return_dict_in_generate=False)


METHODS=(dict(name='mvpruner',rank=0,stages=[dict(before=0,keep=256),dict(before=15,keep=64)],attention_layer=14),
         dict(name='v2drop',rank=1,stages=[dict(before=3,keep=384),dict(before=13,keep=128),dict(before=18,keep=32)]))
def method_config(method):
    name=method['name'] if isinstance(method,dict) else method
    for value in METHODS:
        if value['name']==name:return value
    raise ValueError('Unknown online pruning method')
def config_name(method):return method_config(method)['name']
def validate_batch(batch_size):
    if type(batch_size) is not int or batch_size<1:raise ValueError('BATCH_SIZE must be positive integer')
    return batch_size
