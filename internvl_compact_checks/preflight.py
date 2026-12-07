"""GPU gates for full-context observation and true compact fixed-answer scoring."""
import gc


def efficient_kernel_names(names):
    names=sorted({str(n) for n in names if any(s in str(n).lower() for s in ('attention','fmha'))})
    if not any('efficient' in n.lower() or 'flash' in n.lower() for n in names):raise RuntimeError('No efficient CUDA SDPA kernel proven: '+str(names))
    return names


def predecessor_logits(model,batch,*,chunk_size=8):
    import torch
    from internvl_analysis.collector import _decoder_args
    if chunk_size<1:raise ValueError('Invalid head chunk size')
    with torch.inference_mode():
        h=model.model(**_decoder_args(batch)).last_hidden_state;labels=batch['content_labels'];result=[]
        for row in range(len(labels)):
            pos=labels[row].ne(-100).nonzero().flatten()
            if not len(pos) or (pos==0).any():raise ValueError('Preflight needs valid scored predecessor positions')
            result.append(torch.cat([model.output(h[row,pos[start:start+chunk_size]-1]).float().cpu() for start in range(0,len(pos),chunk_size)]))
        return result


def numerical_preflight(model,tokenizer,rows,cache,batch_size,*,top_k=64,tasks=None,progress=lambda detail:None):
    import torch
    if not torch.cuda.is_available():raise RuntimeError('Production preflight requires CUDA')
    from .config import validate_options
    top_k,batch_size,tasks=validate_options(top_k,batch_size,tasks)
    from .measurement import prepare_compact_replay
    from internvl_analysis.collector import _decoder_args,collect_replay_attention,score_fixed_answer
    from internvl_analysis.preflight import _native_attention_probe,_generate
    from internvl_analysis.parity import compare_logits
    from internvl_benchmark.preflight import eager_oracle
    from internvl_benchmark.adapter import fuse_and_compact
    device=model.get_input_embeddings().weight.device
    if device.type!='cuda' or any(p.dtype!=torch.float16 for p in model.parameters()):raise ValueError('FP16 CUDA model required')
    if len(rows)<batch_size or len(model.model.layers)!=24:raise ValueError('Need full configured batch and24 layers')
    ordered=sorted(rows,key=lambda r:(len(r['input_ids']),r['sample_id']))
    probes=[ordered[0]] if batch_size==1 else [ordered[0],ordered[-1]]
    features=[cache[r['feature_index']] for r in probes]
    causal=any(t.startswith('causal_') for t in tasks)
    layers=list(range(24)) if 'causal_sum24' in tasks else sorted({int(t.rsplit('_',1)[1]) for t in tasks})
    report=dict(batch_size=batch_size,top_k=top_k,tasks=tasks,checks={},atol=.1,rtol=.01)
    def record(label,value):report['checks'][label]=value;progress(label)
    def finite_score(batch):
        values=score_fixed_answer(model,batch)
        if not torch.isfinite(values).all():raise ValueError('Nonfinite preflight score')
        return values
    with torch.inference_mode():
        progress('bounded_eager_sdpa_and_last_head')
        ids=torch.tensor(probes[0]['input_ids'][-8:],device=device)[None]
        observed=model(input_ids=ids,use_cache=False).logits.float().cpu()
        native=model._native_forward(input_ids=ids,use_cache=False).logits[:,-1:].float().cpu()
        record('last_head',compare_logits(observed,native))
        with eager_oracle(model):eager=model(input_ids=ids,use_cache=False).logits.float().cpu()
        record('eager_sdpa',compare_logits(observed,eager))
        del observed,native,eager
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as trace:
            model(input_ids=ids,use_cache=False)
        record('efficient_kernel',efficient_kernel_names([e.key for e in trace.key_averages()]))
        del ids,trace
        progress('native_attention_oracle_shortest_prompt')
        record('attention',_native_attention_probe(model,probes[0],[features[0]]))
        fixed=tokenizer.encode('A car.',add_special_tokens=False)[:3]
        if not fixed:raise ValueError('Fixed preflight prefix has no tokens')
        histories=[list(fixed) for _ in probes]
        for action in (('full','keep','remove') if causal else ('full',)):
            selections=None if action=='full' else [list(range(top_k)) for _ in probes]
            batch=prepare_compact_replay(model,probes,features,histories,selections=selections,action='keep' if action=='full' else action,special_ids=())
            for i,row in enumerate(probes):
                visual=len(row['image_positions']) if selections is None else top_k if action=='keep' else len(row['image_positions'])-top_k
                expected=len(row['input_ids'])-len(row['image_positions'])+visual+len(fixed)
                if int(batch['attention_mask'][i].sum())!=expected or len(batch['image_positions'][i])!=visual:raise ValueError('Compact layout mismatch')
                actual=batch['position_ids'][i,batch['generated_positions'][i]].tolist()
                if actual!=list(range(len(row['input_ids']),len(row['input_ids'])+len(fixed))):raise ValueError('Generated logical positions changed')
            if causal:
                batched=finite_score(batch);batched_logits=predecessor_logits(model,batch);single=[];logit_checks=[]
                for i,row in enumerate(probes):
                    sb=prepare_compact_replay(model,[row],[features[i]],[histories[i]],selections=None if selections is None else [selections[i]],action='keep' if action=='full' else action,special_ids=())
                    single.append(finite_score(sb));single_logits=predecessor_logits(model,sb)[0]
                    logit_checks.append(compare_logits(batched_logits[i],single_logits));del sb,single_logits
                # Score tolerance is recorded independently of logit parity policy.
                torch.testing.assert_close(batched,torch.cat(single),atol=.1,rtol=.01)
                record(action+'_batch_single',dict(max_absolute_score_error=float((batched-torch.cat(single)).abs().max()),logits=logit_checks))
                del batched,single,batched_logits
            del batch
        del features,histories
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device)
        stress=list(reversed(ordered[-batch_size:]));frames=[cache[r['feature_index']] for r in stress]
        progress('stress_full_prompt_generation64')
        generated=_generate(model,stress,frames,force64=True)
        if any(len(g)!=64 for g in generated):raise ValueError('Stress must execute64 decode steps')
        full=prepare_compact_replay(model,stress,frames,generated,special_ids=())
        progress('stress_replay')
        if causal:
            observed=collect_replay_attention(model,full,full['content_query_positions'],layer_ids=layers)
            finite_score(full);del observed
        else:
            observed=collect_replay_attention(model,full,[[] for _ in stress],layer_ids=layers,query_groups={'phrase_stress':full['content_query_positions']})
            if not torch.isfinite(observed['targets']['phrase_stress']).all():raise ValueError('Nonfinite phrase maps')
            del observed
        del full
        if causal:
            for action in ('keep','remove'):
                progress('stress_compact_'+action)
                compact=prepare_compact_replay(model,stress,frames,generated,selections=[list(range(top_k)) for _ in stress],action=action,special_ids=())
                finite_score(compact);del compact
        report.update(stress_steps=64,peak_vram_bytes=int(torch.cuda.max_memory_allocated(device)),device=torch.cuda.get_device_name(device))
        del stress,frames,generated
    gc.collect();torch.cuda.empty_cache()
    return report
