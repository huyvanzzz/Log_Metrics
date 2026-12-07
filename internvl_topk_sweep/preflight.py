"""Shared native checks once per model, followed by exact-K probes and stress."""
import gc
import torch
from transformers import GenerationConfig
from internvl_benchmark.adapter import fuse_and_compact
from internvl_benchmark.preflight import eager_oracle
from internvl_analysis.parity import compare_logits
from .config import GENERATION


def compare(actual,reference):
    return compare_logits(actual.detach().float().cpu(),reference.detach().float().cpu(),atol=.1,rtol=.01)


def validate_model(model):
    if model.get_input_embeddings().weight.device.type!='cuda':raise RuntimeError('Production preflight requires CUDA')
    if any(p.dtype!=torch.float16 for p in model.parameters()):raise ValueError('FP16 model required')
    if len(model.model.layers)!=24 or model.get_input_embeddings().weight.shape[1]!=2048:raise ValueError('Unexpected native InternVL geometry')


def _args(fused):
    return dict(inputs_embeds=fused['inputs_embeds'],attention_mask=fused['attention_mask'],position_ids=fused['prompt_positions'])


def _ordered(rows):return sorted(range(len(rows)),key=lambda i:(len(rows[i]['input_ids']),rows[i]['sample_id']))


def shared_checks(model,tokenizer,rows,cache,batch_size,progress):
    device=model.get_input_embeddings().weight.device;short=rows[_ordered(rows)[0]]
    ids=torch.tensor(short['input_ids'][-8:],device=device)[None]
    native=model._native_forward(input_ids=ids,use_cache=False).logits[:,-1:]
    observed=model(input_ids=ids,use_cache=False).logits
    report=dict(last_position_head=compare(observed,native));del native,observed,ids
    progress('Shared last-position head passed')
    fused=fuse_and_compact(model,[short],[cache[short['feature_index']]],topk=False)
    optimized=model(**_args(fused),use_cache=False).logits
    with eager_oracle(model):reference=model(**_args(fused),use_cache=False).logits
    report['all_keep']=compare(optimized,reference);del optimized,reference
    progress('Shared native all-keep probe passed (not a benchmark config)')
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profiler:
        out=model(**_args(fused),use_cache=False)
        torch.cuda.synchronize(device)
    kernels=sorted({e.key for e in profiler.key_averages() if 'attention' in e.key.lower() or 'fmha' in e.key.lower()})
    if any('attention_math' in k.lower() for k in kernels) or not any('flash' in k.lower() or 'efficient' in k.lower() for k in kernels):raise RuntimeError(f'Efficient CUDA SDPA kernel not proven: {kernels}')
    report['kernels']=kernels;del out,fused
    gc.collect();torch.cuda.empty_cache()
    return report


def config_checks(model,tokenizer,rows,cache,config,selections,batch_size,progress):
    if selections.shape!=(len(rows),config['k']):raise ValueError('Preflight selection shape mismatch')
    ordered=_ordered(rows);probes=list(dict.fromkeys([ordered[0],ordered[-1]]))[:min(2,batch_size)]
    device=model.get_input_embeddings().weight.device;report={};singles={}
    for index in probes:
        row=dict(rows[index],selection=selections[index].tolist())
        fused=fuse_and_compact(model,[row],[cache[row['feature_index']]],topk=True);args=_args(fused)
        expected_positions=[j for j in range(len(row['input_ids'])) if j not in set(row['image_positions']) or j in {row['image_positions'][v] for v in row['selection']}]
        if fused['prompt_positions'][0].tolist()!=expected_positions:raise ValueError('Original RoPE positions differ')
        output=model(**args,use_cache=True)
        expected=len(row['input_ids'])-len(row['image_positions'])+config['k']
        if int(fused['attention_mask'].sum())!=expected or any(p[0].shape[-2]!=expected for p in output.past_key_values):raise ValueError('Physical prompt/KV not compacted')
        singles[index]=output.logits.detach().float().cpu()
        with eager_oracle(model):reference=model(**args,use_cache=False).logits
        report[f'eager_{index}']=compare(output.logits,reference);del reference
        embeds,mask,positions=fused['inputs_embeds'],fused['attention_mask'],fused['prompt_positions']
        past,logits=output.past_key_values,output.logits;del output
        for step in range(4):
            token=logits[:,-1].argmax(-1,keepdim=True);mask=torch.cat([mask,torch.ones_like(token)],1)
            pos=torch.full_like(token,len(row['input_ids'])+step)
            decoded=model(input_ids=token,attention_mask=mask,position_ids=pos,past_key_values=past,use_cache=True)
            embeds=torch.cat([embeds,model.get_input_embeddings()(token)],1);positions=torch.cat([positions,pos],1)
            full=model(inputs_embeds=embeds,attention_mask=mask,position_ids=positions,use_cache=False)
            report[f'cached_{index}_{step}']=compare(decoded.logits,full.logits)
            past,logits=decoded.past_key_values,decoded.logits;del decoded,full
        del past,logits,embeds,mask,positions,fused,args
    selected=[dict(rows[i],selection=selections[i].tolist()) for i in probes]
    fused=fuse_and_compact(model,selected,[cache[r['feature_index']] for r in selected],topk=True)
    batched=model(**_args(fused),use_cache=False).logits.detach().cpu()
    report['batch_single']={str(i):compare(batched[slot:slot+1],singles[i]) for slot,i in enumerate(probes)}
    del batched,fused,singles,selected
    gc.collect();torch.cuda.empty_cache()
    stress=[dict(rows[i],selection=selections[i].tolist()) for i in reversed(ordered[-batch_size:])]
    progress(f"Stress {config['name']}: batch {len(stress)}, 512 diagnostic steps")
    torch.cuda.reset_peak_memory_stats(device)
    fused=fuse_and_compact(model,stress,[cache[r['feature_index']] for r in stress],topk=True)
    output=model.generate(**fused,generation_config=GenerationConfig(**dict(GENERATION,min_new_tokens=512)))
    if output.shape[1]-fused['input_ids'].shape[1]!=512:raise RuntimeError('Configured-batch stress did not execute 512 steps')
    torch.cuda.synchronize(device)
    report.update(stress_steps=512,stress_batch=len(stress),peak_vram_bytes=int(torch.cuda.max_memory_allocated(device)))
    del output,fused,stress
    gc.collect();torch.cuda.empty_cache()
    return report


@torch.inference_mode()
def numerical_preflight(model,tokenizer,rows,cache,configs,selection_loader,batch_size,progress=lambda detail:None):
    validate_model(model)
    if not configs:raise ValueError('No pending preflight configs')
    result=dict(atol=.1,rtol=.01,shared=shared_checks(model,tokenizer,rows,cache,batch_size,progress),configs={})
    for config in configs:
        result['configs'][config['name']]=config_checks(model,tokenizer,rows,cache,config,selection_loader(config),batch_size,progress)
        progress(f"Preflight passed: {config['name']}")
    result['passed']=True
    return result
