"""Real GPU gating: sequential unmerged/merged models and bounded eager oracle."""
import gc
import inspect
import os
import torch
from .checkpoint import load_merged,load_reference
from .parity import compare_logits
from .collector import collect_prompt_attention,collect_replay_attention,prepare_replay_batch,score_fixed_answer,_decoder_args
from internvl_benchmark.adapter import fuse_and_compact

def probe_rows(rows,batch_size=16):
    from .config import validate_batch_size
    batch_size=validate_batch_size(batch_size)
    ordered=sorted(rows,key=lambda r:(len(r['input_ids']),r['sample_id']))
    if not ordered:raise ValueError('Preflight needs real test rows')
    probes=[ordered[0]] if len(ordered)==1 else [ordered[0],ordered[-1]]
    return probes,list(reversed(ordered[-batch_size:]))

def _frames(rows,cache):return [cache[int(row['feature_index'])] for row in rows]

@torch.inference_mode()
def _generate(model,rows,features,*,force64=False):
    fused=fuse_and_compact(model,rows,features,topk=False)
    width=fused['input_ids'].shape[1]
    outputs=model.generate(**fused,do_sample=False,num_beams=1,max_new_tokens=64,
        min_new_tokens=64 if force64 else 0,eos_token_id=None if force64 else 92542,
        pad_token_id=2,use_cache=True,repetition_penalty=1.,no_repeat_ngram_size=0)
    result=outputs[:,width:].detach().cpu().tolist()
    if not force64:result=[ids[:ids.index(92542)+1] if 92542 in ids else ids for ids in result]
    return result

@torch.inference_mode()
def _prefix_logits(model,rows,features,generated):
    # Every score is on the same reference history; no divergent-prefix comparisons.
    batch=prepare_replay_batch(model,rows,features,generated,special_ids=())
    hidden=model.model(**_decoder_args(batch)).last_hidden_state
    all_logits=[]
    for i,(row,ids) in enumerate(zip(rows,generated)):
        end=hidden.shape[1];start=end-len(ids)-1
        positions=torch.arange(start,end-1,device=hidden.device)
        chunks=[model.output(hidden[i,positions[j:j+8]]).float().cpu() for j in range(0,len(positions),8)]
        all_logits.append(torch.cat(chunks))
    return all_logits

@torch.inference_mode()
def _native_attention_probe(model,row,features):
    fused=fuse_and_compact(model,[row],features,topk=False)
    fused['image_positions']=[row['image_positions']]
    originals=[];expected={}
    for index,layer in enumerate(model.model.layers):
        attn=layer.attention;saved=attn.forward;originals.append((attn,saved))
        def eager(*args,_attn=attn,_index=index,**kwargs):
            kwargs['output_attentions']=True
            output,weights,cache=_attn._native_forward(*args,**kwargs)
            expected[_index]=weights[0,:,-1,row['image_positions']].float().mean(0).cpu()
            return output,None,cache
        eager.__signature__=inspect.signature(saved)
        attn.forward=eager
    try:
        # Observer sees this exact eager pass's Q/K; no hidden-state drift oracle.
        actual=collect_prompt_attention(model,fused,query_chunk_size=8)
        for index in range(len(originals)):torch.testing.assert_close(actual[0,index],expected[index],atol=1e-3,rtol=1e-2)
    finally:
        for attn,forward in originals:attn.forward=forward
    a=collect_prompt_attention(model,fused,query_chunk_size=1)
    b=collect_prompt_attention(model,fused,query_chunk_size=8)
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-4)
    return dict(native_fp16_attention=True,chunk_equivalence=True)

@torch.inference_mode()
def numerical_preflight(config,rank,rows,cache_reader,progress=None):
    if not torch.cuda.is_available():raise RuntimeError('GPU preflight requires CUDA; CPU tests cannot approve a run')
    local_rank=0 if os.environ.get('CUDA_VISIBLE_DEVICES') is not None else rank
    device=f'cuda:{local_rank}';torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    def say(detail):
        if progress is not None:progress(dict(stage='numerical_preflight',detail=detail))
    probes,stress=probe_rows(rows,batch_size=config.get("batch_size",16));artifacts=config['artifacts'];features=_frames(probes,cache_reader)
    say('Loading unmerged FP16 reference for fixed-prefix parity')
    reference=load_reference(artifacts['model_dir'],artifacts['adapter_dir'],device)
    histories=_generate(reference,probes,features,force64=False)
    # Empty answers still need a fixed next-token probe.
    histories=[ids if ids else [2] for ids in histories]
    oracle=_prefix_logits(reference,probes,features,histories)
    del reference;gc.collect();torch.cuda.empty_cache()
    say('Loading merged artifact after reference has been released')
    merged=artifacts['merged'];path=merged['path'] if isinstance(merged,dict) else merged
    model=load_merged(path,device)
    if any(p.dtype!=torch.float16 for p in model.parameters()):raise ValueError('Analysis GPU weights must be FP16')
    observed=_prefix_logits(model,probes,features,histories)
    parity=[compare_logits(a,b) for a,b in zip(observed,oracle)]
    report=dict(reference_parity=parity,probe_ids=[r['sample_id'] for r in probes],same_prefix=True)
    report['batch_single']=[compare_logits(observed[i],_prefix_logits(model,[r],[features[i]],[histories[i]])[0]) for i,r in enumerate(probes)]
    say('Checking per-layer native FP16 attention and chunk equivalence')
    report.update(_native_attention_probe(model,probes[0],[features[0]]))
    # Cached decode logits must agree with uncached same-prefix replay.
    fused=fuse_and_compact(model,probes,features,topk=False)
    outputs=model(inputs_embeds=fused['inputs_embeds'],attention_mask=fused['attention_mask'],position_ids=fused['prompt_positions'],use_cache=True,return_dict=True)
    prefix=outputs.logits[:,-1].float().cpu()
    report['cached_prefill']=[compare_logits(prefix[i:i+1],observed[i][:1]) for i in range(len(probes))]
    step_ids=torch.tensor([[h[0]] for h in histories],device=device)
    extended=torch.cat((fused['attention_mask'],torch.ones((len(probes),1),dtype=fused['attention_mask'].dtype,device=device)),dim=1)
    decoded=model(input_ids=step_ids,attention_mask=extended,position_ids=fused['original_lengths'][:,None],past_key_values=outputs.past_key_values,use_cache=True,return_dict=True)
    report['cached_decode']=[compare_logits(decoded.logits[i,-1:].float().cpu(),observed[i][1:2]) for i,h in enumerate(histories) if len(h)>1]
    del decoded
    del outputs,fused,observed,oracle
    say(f'Stress batch{len(stress)}: longest prompts, 64 decode steps, replay and zero ablation')
    stress_features=_frames(stress,cache_reader)
    torch.cuda.reset_peak_memory_stats(device)
    prompt=fuse_and_compact(model,stress,stress_features,topk=False)
    prompt['image_positions']=[(len(prompt['input_ids'][i])-len(r['input_ids'])+torch.tensor(r['image_positions'])).tolist() for i,r in enumerate(stress)]
    collect_prompt_attention(model,prompt)
    del prompt
    generated=_generate(model,stress,stress_features,force64=True)
    replay=prepare_replay_batch(model,stress,stress_features,generated,special_ids=())
    collect_replay_attention(model,replay,replay['content_query_positions'],prompt_mask=replay['prompt_mask'])
    score_fixed_answer(model,replay)
    for i,positions in enumerate(replay['image_positions']):replay['inputs_embeds'][i,positions]=0
    score_fixed_answer(model,replay)
    report.update(batch_size=len(stress),stress_generation_steps=64,peak_vram_bytes=int(torch.cuda.max_memory_allocated(device)),device=torch.cuda.get_device_name(device),torch_version=torch.__version__)
    del replay,generated,stress_features,features,histories
    return model,report
