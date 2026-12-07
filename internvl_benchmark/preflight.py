"""Fail-closed numerical and peak-workload checks, run before benchmark timing."""
import contextlib
import types
import torch
from .adapter import build_adapter, fuse_and_compact, generate_batch

# Relaxed at user request for FP16 kernel comparisons. Exact greedy-token
# parity below remains mandatory; this tolerance alone does not prove parity.
LOGIT_ATOL = 1e-1
LOGIT_RTOL = 1e-2


@contextlib.contextmanager
def eager_oracle(adapter):
    """Native eager attention with rotary tables extended to original positions."""
    saved=[]
    for layer in adapter.model.layers:
        attn=layer.attention
        saved.append((attn,attn.forward,attn.rotary_emb.forward))
        native_rope=attn.rotary_emb.forward
        # Native eager requests physical KV size. Retain enough table for original RoPE.
        def rotary(self,x,seq_len=None,_native=native_rope):
            return _native(x,seq_len=max(seq_len or 0,self.max_position_embeddings))
        attn.rotary_emb.forward=types.MethodType(rotary,attn.rotary_emb)
        attn.forward=attn._native_forward
    try:
        yield
    finally:
        for attn,forward,rotary in saved:
            attn.forward=forward
            attn.rotary_emb.forward=rotary


def _read(reader, rows):
    if callable(reader):
        return reader(rows)
    if hasattr(reader,'read_batch'):
        return reader.read_batch(rows)
    if hasattr(reader,'__getitem__'):
        import numpy as np
        return np.stack([reader[row['feature_index']] for row in rows])
    raise TypeError('projected_reader must support callable, read_batch, or feature_index lookup')


def _forward_args(fused):
    return dict(inputs_embeds=fused['inputs_embeds'],attention_mask=fused['attention_mask'],
                position_ids=fused['prompt_positions'])


def _assert_close(a,b,label):
    difference=(a.float()-b.float()).abs()
    metrics={'max_abs':float(difference.max()),'max_rel':float((difference/b.float().abs().clamp_min(1e-6)).max())}
    try:
        torch.testing.assert_close(a,b,atol=LOGIT_ATOL,rtol=LOGIT_RTOL)
    except AssertionError as exc:
        raise RuntimeError(f'{label} failed numerical parity; benchmark must stop: {exc}') from exc
    return metrics


@torch.inference_mode()
def numerical_preflight(adapter,tokenizer,rows,projected_reader,progress=None):
    device=adapter.get_input_embeddings().weight.device
    if device.type!='cuda':
        raise RuntimeError('Numerical production preflight requires CUDA; CPU tests are not GPU validation')
    if adapter.get_input_embeddings().weight.dtype!=torch.float16:
        raise RuntimeError('Production preflight requires FP16 weights')
    if len(rows)<16:
        raise ValueError('Preflight requires at least 16 real rows for batch-16 stress')
    adapter=build_adapter(adapter)
    report={'device':str(device),'dtype':'float16','atol':LOGIT_ATOL,'rtol':LOGIT_RTOL,'checks':{}}
    def mark(name,detail=True):
        report['checks'][name]=detail
        if progress is not None:
            progress(name)
    selection_counts={len(row['selection']) for row in rows}
    if len(selection_counts)!=1:
        raise ValueError('Preflight requires a consistent top_k selection policy')
    top_label=f'top{selection_counts.pop()}'
    report['top_k']=len(rows[0]['selection'])
    sample=[max(rows,key=lambda r:len(r['input_ids']))]
    projected=_read(projected_reader,sample)
    # Check final hidden slicing against native full-vocabulary projection on a short real token prefix.
    ids=torch.as_tensor(sample[0]['input_ids'][-8:],device=device)[None]
    direct=adapter._native_forward(input_ids=ids,use_cache=False).logits[:,-1:]
    limited=adapter(input_ids=ids,use_cache=False).logits
    mark('last_head',_assert_close(direct,limited,'last-position head'))
    for topk in (False,True):
        label=top_label if topk else 'base'
        fused=fuse_and_compact(adapter,sample,projected,topk=topk)
        args=_forward_args(fused)
        optimized=adapter(**args,use_cache=True)
        with eager_oracle(adapter):
            reference=adapter(**args,use_cache=True)
        mark(label+'_eager_sdpa',_assert_close(optimized.logits,reference.logits,label+' eager/SDPA'))
        actual_len=int(fused['attention_mask'].sum())
        if optimized.past_key_values[0][0].shape[-2]!=actual_len:
            raise RuntimeError('KV cache retains removed visual tokens')
        mark(label+'_physical_kv',actual_len)
        # Greedy parity is stricter than logit tolerance: any changed token stops execution.
        cache_a,cache_b=optimized.past_key_values,reference.past_key_values
        logits_a,logits_b=optimized.logits,reference.logits
        embeds=fused['inputs_embeds']
        mask=fused['attention_mask']
        positions=fused['prompt_positions']
        for step in range(4):
            token_a=logits_a[:,-1].argmax(-1,keepdim=True)
            token_b=logits_b[:,-1].argmax(-1,keepdim=True)
            if not torch.equal(token_a,token_b):
                raise RuntimeError(f'{label} greedy parity failed at step {step}: FP16 SDPA changed argmax; stop benchmark')
            position=fused['original_lengths'][:,None]+step
            mask=torch.cat((mask,torch.ones_like(token_a)),dim=1)
            positions=torch.cat((positions,position),dim=1)
            embeds=torch.cat((embeds,adapter.get_input_embeddings()(token_a)),dim=1)
            a=adapter(input_ids=token_a,position_ids=position,attention_mask=mask,past_key_values=cache_a,use_cache=True)
            with eager_oracle(adapter):
                b=adapter(input_ids=token_b,position_ids=position,attention_mask=mask,past_key_values=cache_b,use_cache=True)
            uncached=adapter(inputs_embeds=embeds,position_ids=positions,attention_mask=mask,use_cache=False)
            _assert_close(a.logits,uncached.logits,label+' cached/uncached')
            _assert_close(a.logits,b.logits,label+' decode eager/SDPA')
            cache_a,cache_b=a.past_key_values,b.past_key_values
            logits_a,logits_b=a.logits,b.logits
        mark(label+'_greedy_cached_uncached',_assert_close(a.logits,uncached.logits,label+' cached/uncached final'))
        # Attention itself forces non-math CUDA SDPA. Profile both phases to record actual dispatch.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profiler:
            out=adapter(**args,use_cache=True)
            adapter(input_ids=token_a,position_ids=fused['original_lengths'][:,None],
                attention_mask=torch.cat((fused['attention_mask'],torch.ones_like(token_a)),1),
                past_key_values=out.past_key_values,use_cache=True)
            torch.cuda.synchronize()
        kernels=sorted({event.key for event in profiler.key_averages() if 'attention' in event.key.lower() or 'fmha' in event.key.lower()})
        if not any('flash' in name.lower() or 'efficient' in name.lower() for name in kernels):
            raise RuntimeError(f'No efficient CUDA SDPA kernel proven: {kernels}')
        mark(label+'_efficient_kernels',kernels)
    pair=sorted(rows,key=lambda row:len(row['input_ids']))[:2]
    pair_projected=_read(projected_reader,pair)
    pair_fused=fuse_and_compact(adapter,pair,pair_projected,topk=True)
    pair_logits=adapter(**_forward_args(pair_fused)).logits
    batch_metrics=[]
    for index,row in enumerate(pair):
        single=fuse_and_compact(adapter,[row],pair_projected[index:index+1],topk=True)
        single_logits=adapter(**_forward_args(single)).logits
        batch_metrics.append(_assert_close(pair_logits[index:index+1],single_logits,'batched/single'))
    mark(top_label+'_batched_single',batch_metrics)
    allkeep=[dict(sample[0],selection=list(range(torch.as_tensor(projected).flatten(1,-2).shape[1])))]
    base=fuse_and_compact(adapter,allkeep,projected,topk=False)
    kept=fuse_and_compact(adapter,allkeep,projected,topk=True)
    for name in ('input_ids','inputs_embeds','attention_mask','prompt_positions'):
        if not torch.equal(base[name],kept[name]):
            raise RuntimeError('All-keep compaction differs from base fusion')
    mark('allkeep',_assert_close(adapter(**_forward_args(base)).logits,adapter(**_forward_args(kept)).logits,'all-keep'))
    del optimized,reference,cache_a,cache_b,base,kept,a,b,uncached,out
    del fused,args,embeds,mask,positions,logits_a,logits_b
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    # No retries, batch reduction, truncation, or automatic fallback on OOM.
    longest=sorted(rows,key=lambda r:len(r['input_ids']),reverse=True)[:16]
    stress_rows=[dict(row,quota=512) for row in longest]
    stress_projected=_read(projected_reader,stress_rows)
    for topk in (False,True):
        torch.cuda.reset_peak_memory_stats(device)
        result=generate_batch(adapter,tokenizer,stress_rows,stress_projected,topk=topk)
        torch.cuda.synchronize()
        if len(result)!=16 or any(len(item['generated_ids'])!=512 for item in result):
            raise RuntimeError('Batch-16 quota-512 stress did not complete fixed workload')
        mark((top_label if topk else 'base')+'_batch16_quota512',{'peak_allocated':torch.cuda.max_memory_allocated(device)})
    report['passed']=True
    return report
