"""Natural generation, fixed-answer scoring and 26 causal interventions."""
import hashlib
import json
import math
import numpy as np
from .config import RANKING_LAYERS, MAX_NEW_TOKENS, TOP_K, SEED, validate_top_k


def stable_indices(scores,k=TOP_K,largest=True):
    scores=np.asarray(scores)
    if scores.ndim!=1 or not np.isfinite(scores).all() or not 0<=k<=len(scores):raise ValueError('Invalid selection scores')
    return np.argsort(-scores if largest else scores,kind='stable')[:k].tolist()


def random_indices(sample_id,k=TOP_K,visual_tokens=1536,seed=SEED):
    result=[]
    for repeat in range(3):
        raw=json.dumps([seed,str(sample_id),repeat],separators=(',',':'),ensure_ascii=False).encode()
        rng=np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(raw).digest(),'big')))
        result.append(rng.choice(visual_tokens,size=k,replace=False).tolist())
    return result


def condition_specs():
    return [dict(key=f'{kind}_{layer}_{action}',kind=kind,layer=layer,action=action)
            for layer in RANKING_LAYERS for kind in ('top','bottom') for action in ('remove','keep')]+[
        dict(key=f'random_{repeat}_{action}',kind='random',repeat=repeat,action=action)
        for repeat in range(3) for action in ('remove','keep')]


def relative_drop(base,changed):
    if not math.isfinite(base) or not math.isfinite(changed):raise ValueError('Nonfinite causal score')
    try:value=-math.expm1(changed-base)
    except OverflowError:raise ValueError('Nonfinite causal ratio') from None
    if not math.isfinite(value):raise ValueError('Nonfinite causal ratio')
    return value


def trim_response(tokenizer,ids):
    raw=list(map(int,ids));end=raw.index(92542) if 92542 in raw else len(raw)
    generated=raw[:end];special=set(tokenizer.all_special_ids)
    mask=[v not in special for v in generated]
    status='invalid_multimodal_generation' if 92546 in generated else ('valid' if any(mask) else 'empty')
    return dict(raw_generated_ids=raw,generated_ids=generated,content_mask=mask,
                response=tokenizer.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                stop_reason='eos' if end<len(raw) else 'length',generation_status=status)


def generate(model,tokenizer,rows,projected):
    import torch
    from transformers import GenerationConfig
    from internvl_benchmark.adapter import fuse_and_compact
    with torch.inference_mode():
        fused=fuse_and_compact(model,rows,projected,topk=False)
        width=fused['input_ids'].shape[1]
        policy=GenerationConfig(do_sample=False,num_beams=1,num_return_sequences=1,max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=92542,pad_token_id=2,bos_token_id=getattr(model.config,'bos_token_id',1),use_cache=True,
            repetition_penalty=1.,no_repeat_ngram_size=0,min_length=0,output_attentions=False,output_hidden_states=False,
            return_dict_in_generate=False)
        values=model.generate(**fused,generation_config=policy)[:,width:].cpu().tolist()
    return [dict(sample_id=row['sample_id'],**trim_response(tokenizer,ids)) for row,ids in zip(rows,values)]


def selected_for_condition(spec,rows,ranking,*,top_k=TOP_K):
    top_k=validate_top_k(top_k)
    if spec['kind']=='random':return [random_indices(r['sample_id'],k=top_k)[spec['repeat']] for r in rows]
    slot=list(RANKING_LAYERS).index(spec['layer'])
    return [stable_indices(scores[slot],k=top_k,largest=spec['kind']=='top') for scores in ranking]


def zero_embeddings(batch,selected,action):
    import torch
    fused=dict(batch);fused['inputs_embeds']=batch['inputs_embeds'].clone()
    positions=batch['image_positions']
    for i,keep in enumerate(selected):
        chosen=keep if action=='remove' else sorted(set(range(positions.shape[1]))-set(keep))
        fused['inputs_embeds'][i,positions[i,torch.as_tensor(chosen,device=positions.device,dtype=torch.long)]]=0
    return fused
