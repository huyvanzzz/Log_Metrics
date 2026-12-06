"""Stage-aware GPU checks; localization-only never invokes causal scoring."""
def numerical_preflight(model,tokenizer,rows,cache,selections,batch_size,*,stage,name='base',tasks=(),progress=lambda detail:None):
    from .preflight import numerical_preflight as original
    if stage=='benchmark' or 'causal' in tasks:
        return original(model,tokenizer,rows,cache,selections,batch_size,stage=stage,name=name,progress=progress)
    if stage!='probing' or tuple(tasks)!=('localization',):raise ValueError('Unknown preflight task selection')
    import gc
    import torch
    from internvl_analysis.preflight import _native_attention_probe,_generate
    from internvl_analysis.collector import prepare_replay_batch,collect_replay_attention
    from internvl_analysis.parity import compare_logits
    from internvl_benchmark.adapter import fuse_and_compact
    device=model.get_input_embeddings().weight.device
    if device.type!='cuda' or any(p.dtype!=torch.float16 for p in model.parameters()):raise RuntimeError('FP16 CUDA model required')
    if len(rows)<batch_size or len(model.model.layers)!=24:raise ValueError('Invalid localization stress workload')
    ordered=sorted(rows,key=lambda r:(len(r['input_ids']),r['sample_id']))
    report=dict(stage='localization',batch_size=batch_size,checks={})
    with torch.inference_mode():
        progress('localization_native_attention_oracle')
        report['checks']['collector']=_native_attention_probe(model,ordered[0],[cache[ordered[0]['feature_index']]])
        ids=torch.tensor(ordered[0]['input_ids'][-8:],device=device)[None]
        report['checks']['last_head']=compare_logits(model(input_ids=ids,use_cache=False).logits,model._native_forward(input_ids=ids,use_cache=False).logits[:,-1:])
        del ids
        probes=[ordered[0],ordered[-1]][:min(2,batch_size)]
        features=[cache[r['feature_index']] for r in probes]
        fused=fuse_and_compact(model,probes,features,topk=False)
        logits=model(inputs_embeds=fused['inputs_embeds'],attention_mask=fused['attention_mask'],position_ids=fused['prompt_positions'],use_cache=False).logits.float().cpu()
        del fused
        for i,row in enumerate(probes):
            single=fuse_and_compact(model,[row],[features[i]],topk=False)
            observed=model(inputs_embeds=single['inputs_embeds'],attention_mask=single['attention_mask'],position_ids=single['prompt_positions'],use_cache=False).logits.float().cpu()
            report['checks'][f'batch_single_{i}']=compare_logits(logits[i:i+1],observed)
            del single,observed
        del logits,features
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(device)
        stress=list(reversed(ordered[-batch_size:]));features=[cache[r['feature_index']] for r in stress]
        progress('localization_stress64_replay')
        generated=_generate(model,stress,features,force64=True)
        if any(len(ids)!=64 for ids in generated):raise ValueError('Localization stress must execute 64 steps')
        replay=prepare_replay_batch(model,stress,features,generated,special_ids=())
        # Phrase-query reconstruction uses the identical collector path. Stress all
        # generated rows, regardless of whether a literal target occurs in the probe.
        groups={'phrase_stress':replay['content_query_positions']}
        result=collect_replay_attention(model,replay,[[] for _ in stress],layer_ids=list(range(24)),query_groups=groups)
        maps=result['targets']['phrase_stress']
        if not torch.isfinite(maps).all() or (maps<0).any():raise ValueError('Invalid localization stress maps')
        report.update(stress_steps=64,peak_vram_bytes=int(torch.cuda.max_memory_allocated(device)),device=str(device))
        del replay,result,maps,generated,features,stress
    gc.collect();torch.cuda.empty_cache()
    return report
