"""Small same-prefix numerical oracles followed by configured-batch stress."""
import gc
import torch
from transformers import GenerationConfig
from internvl_benchmark.adapter import fuse_and_compact
from internvl_benchmark.preflight import eager_oracle
from internvl_analysis.parity import compare_logits
from .config import GENERATION


def _args(fused):
    return dict(inputs_embeds=fused['inputs_embeds'],attention_mask=fused['attention_mask'],position_ids=fused['prompt_positions'])


def batch_single_parity(batch_logits,singles,probes):
    # Singleton reference logits are deliberately kept on CPU to free probe VRAM.
    # Normalize the batch once to the same device before applying unchanged tolerances.
    observed=batch_logits.detach().float().cpu()
    return {f'batch_single_{index}':compare_logits(observed[slot:slot+1],singles[index])
            for slot,index in enumerate(probes)}


@torch.inference_mode()
def numerical_preflight(model,tokenizer,rows,cache,selections,batch_size,progress=lambda x:None):
    device=model.get_input_embeddings().weight.device
    if device.type!='cuda':raise RuntimeError('Production numerical preflight requires CUDA')
    if any(p.dtype!=torch.float16 for p in model.parameters()):raise ValueError('FP16 model required')
    if len(model.model.layers)!=24 or model.get_input_embeddings().weight.shape[1]!=2048:raise ValueError('Unexpected InternVL language architecture')
    ordered=sorted(range(len(rows)),key=lambda i:(len(rows[i]['input_ids']),rows[i]['sample_id']))
    probes=list(dict.fromkeys([ordered[0],ordered[-1]]))[:min(2,batch_size)]
    report=dict(atol=.1,rtol=.01,checks={},batch_size=batch_size,top_k=selections.shape[1])
    def mark(name,value):report['checks'][name]=value;progress(name)
    short=rows[probes[0]]
    ids=torch.tensor(short['input_ids'][-8:],device=device)[None]
    native=model._native_forward(input_ids=ids,use_cache=False).logits[:,-1:]
    observed=model(input_ids=ids,use_cache=False).logits
    mark('last_position_head',compare_logits(observed,native));del native,observed,ids
    singles={}
    for index in probes:
        row=dict(rows[index],selection=selections[index].tolist());features=[cache[row['feature_index']]]
        # All-keep is only a local oracle, never a benchmark config.
        fused=fuse_and_compact(model,[row],features,topk=False)
        optimized=model(**_args(fused),use_cache=False).logits
        with eager_oracle(model):reference=model(**_args(fused),use_cache=False).logits
        mark(f'allkeep_{index}',compare_logits(optimized,reference));del fused,optimized,reference
        fused=fuse_and_compact(model,[row],features,topk=True);args=_args(fused)
        output=model(**args,use_cache=True)
        length=int(fused['attention_mask'].sum())
        expected=len(row['input_ids'])-len(row['image_positions'])+len(row['selection'])
        if length!=expected or output.past_key_values[0][0].shape[-2]!=expected:raise ValueError('Physical prompt/KV was not pruned')
        expected_positions=[j for j in range(len(row['input_ids'])) if j not in set(row['image_positions']) or j in {row['image_positions'][v] for v in row['selection']}]
        if fused['prompt_positions'][0].tolist()!=expected_positions:raise ValueError('Original RoPE positions differ')
        singles[index]=output.logits.float().cpu()
        with eager_oracle(model):reference=model(**args,use_cache=False).logits
        mark(f'pruned_eager_{index}',compare_logits(output.logits,reference));del reference
        embeds=fused['inputs_embeds'];mask=fused['attention_mask'];positions=fused['prompt_positions']
        cache_state=output.past_key_values;logits=output.logits;del output
        for step in range(4):
            token=logits[:,-1].argmax(-1,keepdim=True)
            mask=torch.cat([mask,torch.ones_like(token)],dim=1)
            pos=torch.full_like(token,len(row['input_ids'])+step)
            decoded=model(input_ids=token,attention_mask=mask,position_ids=pos,past_key_values=cache_state,use_cache=True)
            embeds=torch.cat([embeds,model.get_input_embeddings()(token)],dim=1);positions=torch.cat([positions,pos],dim=1)
            full=model(inputs_embeds=embeds,attention_mask=mask,position_ids=positions,use_cache=False)
            mark(f'cached_{index}_{step}',compare_logits(decoded.logits,full.logits))
            cache_state,logits=decoded.past_key_values,decoded.logits
            del decoded,full
        del cache_state,logits,embeds,positions,mask,fused,args,features
    selected=[dict(rows[i],selection=selections[i].tolist()) for i in probes]
    fused=fuse_and_compact(model,selected,[cache[r['feature_index']] for r in selected],topk=True)
    batch_logits=model(**_args(fused),use_cache=False).logits
    for name,diagnostic in batch_single_parity(batch_logits,singles,probes).items():mark(name,diagnostic)
    del fused,batch_logits,singles
    gc.collect();torch.cuda.empty_cache()
    stress_ids=list(reversed(ordered[-batch_size:]));stress=[dict(rows[i],selection=selections[i].tolist()) for i in stress_ids]
    progress(f'Stress batch {len(stress)}, K={selections.shape[1]}, 512 forced decode steps')
    torch.cuda.reset_peak_memory_stats(device)
    fused=fuse_and_compact(model,stress,[cache[r['feature_index']] for r in stress],topk=True)
    # Force full diagnostic workload only; production generation never uses this setting.
    policy=GenerationConfig(**dict(GENERATION,min_new_tokens=512))
    output=model.generate(**fused,generation_config=policy)
    if output.shape[1]-fused['input_ids'].shape[1]!=512:raise ValueError('Stress did not execute 512 steps')
    report.update(stress_steps=512,stress_batch=len(stress),peak_vram_bytes=int(torch.cuda.max_memory_allocated(device)),device=torch.cuda.get_device_name())
    del output,fused,stress
    gc.collect();torch.cuda.empty_cache()
    return report
