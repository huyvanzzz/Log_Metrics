"""Thin dense-K integration around the original stable ranking and native compactor.

No edits/monkey patches to the benchmark selector, VLM, generation config or scorer.
"""
import csv
from pathlib import Path
import time
import numpy as np
import torch
from filelock import FileLock
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from . import EXPERIMENTS, K7
from .training import load_model, predict_raw
from .model import predict_curve
from .policy import grid, cost_matrix, choose


def topk(order, k):
    if type(k) is not int or not 8<=k<=512 or len(order)!=1536 or len(np.unique(order))!=1536:
        raise ValueError('Invalid global top-K request/ranking')
    return np.sort(np.asarray(order)[:k]).astype('uint16')


def plan_batches(ks, prompt_lengths, batch_size=8):
    ks, lengths=np.asarray(ks),np.asarray(prompt_lengths)
    if ks.ndim!=1 or lengths.shape!=ks.shape or not np.equal(ks,np.floor(ks)).all() or (ks<8).any() or (ks>512).any() or batch_size<1:
        raise ValueError('Invalid generation plan')
    order=np.lexsort((np.arange(len(ks)),lengths,ks))
    batches=[]
    for k in np.unique(ks):
        rows=order[ks[order]==k].tolist()
        batches.extend(rows[i:i+batch_size] for i in range(0,len(rows),batch_size))
    return batches


def route(work, selection_path, offline, output, experiment, target=64, mode='mean_k', device='cpu'):
    """Uses frozen validation lambda, without official/test calibration."""
    from internvl_router_crb.training import Inputs
    work,output=Path(work),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    head,_,checkpoint,policy=EXPERIMENTS[experiment]
    selected=read_json(selection_path)['selected'][checkpoint]
    path=Path(selected['folder'])/'checkpoints/best.pt'
    model,meta=load_model(path,device)
    if meta is None or digest(path)!=selected['checkpoint_sha']:
        raise ValueError('Unverified checkpoint')
    cals=read_json(Path(offline)/experiment/'calibration.json')['points']
    points=[p for p in cals if p['nominal_k_target']==target and p['mode']==mode]
    if len(points)!=1:
        raise ValueError('Missing unique validation calibration')
    cal=points[0]
    if cal['checkpoint_sha']!=digest(path) or cal['selection_sha']!=digest(selection_path) or cal['source']!='validation':
        raise ValueError('Calibration/checkpoint/selection mismatch')
    data=Inputs(work,'E1',device)
    ids=read_jsonl(work/'inputs.jsonl')
    if torch.device(device).type=='cuda':torch.cuda.synchronize()
    forward_started=time.monotonic()
    raw=predict_raw(model,data,np.arange(len(ids)))
    if torch.device(device).type=='cuda':torch.cuda.synchronize()
    forward_seconds=time.monotonic()-forward_started
    policy_started=time.monotonic()
    k=grid(policy)
    p=predict_curve(raw,head,k,interpolation=policy=='log_k_linear')
    cost=cost_matrix(data.a['prompt_length'],k)
    chosen=choose(p,cost,cal['lam'],k)
    policy_seconds=time.monotonic()-policy_started
    ks=k[chosen]
    receipt=dict(calibration=cal,checkpoint_sha=digest(path),inputs_sha=digest(work/'inputs.jsonl'),
        raw_sha=identity(raw.tolist()),selected_k_sha=identity(ks.tolist()),experiment=experiment,
        mean_k=float(ks.mean()),mean_prefill_tflops=float(cost[np.arange(len(ks)),chosen].mean()),
        deviation=float(ks.mean()-target),evaluation_source='prediction_only',cost_unit='tflops')
    if (output/'routing.json').exists() and read_json(output/'routing.json')!=receipt:
        raise ValueError('Official route identity changed; use another output')
    np.save(output/'selected_k.npy',ks)
    np.savez_compressed(output/'predictions.npz',raw=raw,head_type=head,checkpoint_sha=digest(path),
        sample_ids=np.asarray([r['sample_id'] for r in ids]))
    atomic_json(output/'routing.json',receipt)
    atomic_json(output/'routing_runtime.json',dict(forward_seconds=forward_seconds,policy_seconds=policy_seconds,
        count=len(ids),device=str(device),dtype='fp32',batch_size=64,warmup_batches=0,repeat_count=1,
        includes_input_transfer=True,scope='whole-dataset forward and CPU curve/cost/argmin; not isolated kernel latency'))
    with (output/'allocation.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.writer(stream);writer.writerow(['sample_id','eval_id','selected_k','predicted_degradation','true_degradation','evaluation_source','cost_tflops'])
        for i,row in enumerate(ids):
            writer.writerow([row['sample_id'],row['eval_id'],int(ks[i]),float(p[i,chosen[i]]),None,'prediction_only',float(cost[i,chosen[i]])])
    return ks


def generate(work, output, batch_size=8, *, pilot_count=0):
    """One visible GPU per worker; journal resumes whole batches, exact K buckets."""
    from transformers import AutoTokenizer
    from internvl_analysis.checkpoint import load_merged
    from internvl_benchmark.cache import CacheReader
    from internvl_router.layer17_prompt import Layer17Reader
    from internvl_router.selection import stable_order
    from internvl_sum24.benchmark import generate_batch
    from internvl_sum24.preflight import numerical_preflight
    from internvl_router.flops import physical_tokens,llm_prefill_flops
    work,output=Path(work),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    routing=read_json(output/'routing.json')
    all_rows=read_jsonl(work/'inputs.jsonl')
    all_ks=np.load(output/'selected_k.npy')
    if routing['inputs_sha']!=digest(work/'inputs.jsonl') or identity(all_ks.tolist())!=routing['selected_k_sha']:
        raise ValueError('Official inputs/allocation mismatch')
    if len(all_rows)!=16817 or len(all_ks)!=len(all_rows):
        raise ValueError('Official manifest must contain all 16817 QA before pilot selection')
    count=pilot_count or len(all_rows)
    if not 1<=count<=len(all_rows):
        raise ValueError('Invalid pilot size')
    rows,ks=all_rows[:count],all_ks[:count]
    plan=plan_batches(ks,[len(r['input_ids']) for r in rows],batch_size)
    execution=read_json(work/'execution.json')
    ident=dict(routing_sha=digest(output/'routing.json'),batch_size=batch_size,count=count,
               pilot=bool(pilot_count),plan=plan,generation='pinned_greedy_512',ranking='stable_layer17_global_prefix',
               model=execution['model_dir'],code='continuous-rd-v1')
    fingerprint=identity(ident)
    cfg=output/'generation_config.json'
    if cfg.exists() and read_json(cfg)!=ident:
        raise ValueError('Generation identity changed; use another output')
    atomic_json(cfg,ident)
    journal=output/'batches';journal.mkdir(exist_ok=True)
    with FileLock(str(output/'generation.lock'),timeout=0):
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        model=load_merged(execution['model_dir'],'cuda:0').eval().requires_grad_(False)
        tokenizer=AutoTokenizer.from_pretrained(execution['model_dir'],trust_remote_code=True,use_fast=False,local_files_only=True)
        cache=CacheReader(execution['cache'])
        reader=Layer17Reader(work/'prompt')
        order=np.concatenate([stable_order(reader.array[s:s+256]) for s in range(0,count,256)])[:count]
        # Same native compactor and numerical preflight as baseline. Dense K only
        # broadens valid prefix lengths; no camera quotas exist in this selector.
        report=numerical_preflight(model,tokenizer,rows,cache,np.sort(order[:,:int(ks.max())],axis=1),
                                  batch_size,name='top_k',stage='benchmark')
        atomic_json(output/'preflight.json',report)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        records=[]
        for b,members in enumerate(plan):
            path=journal/f'{b:06d}.json'
            if path.exists():
                old=read_json(path)
                if old['fingerprint']!=fingerprint or old['members']!=members or old['sha']!=identity(old['rows']):
                    raise ValueError('Batch journal integrity mismatch')
                records.extend(old['rows']);continue
            batch=[]
            for i in members:
                row=dict(rows[i]);row['selection']=topk(order[i],int(ks[i])).tolist();batch.append(row)
            features=[cache[r['feature_index']] for r in batch]
            torch.cuda.synchronize();started=time.monotonic()
            values=generate_batch(model,tokenizer,batch,features,name='top_k')
            torch.cuda.synchronize();elapsed=time.monotonic()-started
            if len(values)!=len(batch):
                raise ValueError('Generation count mismatch')
            physical=[len(r['input_ids'])-1536+int(ks[i]) for i,r in zip(members,batch)]
            results=[dict(v,sample_id=r['sample_id'],eval_id=r['eval_id'],question=r['question'],reference=r['answer'],
                          k=int(ks[i]),prompt_length=len(r['input_ids'])) for i,r,v in zip(members,batch,values)]
            payload=dict(fingerprint=fingerprint,members=members,rows=results,sha=identity(results),seconds=elapsed,
                         mean_logical_k=float(ks[members].mean()),padded_mean_k=float(ks[members].max()),
                         padded_physical_tokens=int(max(physical)),logical_physical_tokens=float(np.mean(physical)),
                         padded_prefill_tflops=float(llm_prefill_flops(max(physical))/1e12))
            atomic_json(path,payload);records.extend(results)
            print('generation',len(records),'/',count,flush=True)
        records.sort(key=lambda r:r['eval_id'])
        if len(records)!=count or len(set(r['eval_id'] for r in records))!=count:
            raise ValueError('Incomplete/duplicate generation')
        atomic_jsonl(output/'predictions.jsonl',records)
        atomic_json(output/'generation_complete.json',dict(fingerprint=fingerprint,count=count,pilot=bool(pilot_count),
                    predictions_sha=digest(output/'predictions.jsonl'),evaluation_source='generation'))
        commits=[read_json(journal/f'{b:06d}.json') for b in range(len(plan))]
        seconds=sum(b['seconds'] for b in commits)
        atomic_json(output/'runtime.json',dict(batch_size=batch_size,count=count,device=torch.cuda.get_device_name(0),
            dtype='fp16',repeat_count=1,warmup='baseline_numerical_preflight',generation_seconds=seconds,
            tps=sum(r['generated_length'] for r in records)/seconds if seconds else None,
            peak_vram_bytes=int(torch.cuda.max_memory_allocated()),peak_scope='current_invocation_after_preflight',
            padded_mean_k=sum(b['padded_mean_k']*len(b['members']) for b in commits)/count,
            padded_physical_tokens=sum(b['padded_physical_tokens']*len(b['members']) for b in commits)/count,
            padded_prefill_tflops=sum(b['padded_prefill_tflops']*len(b['members']) for b in commits)/count,
            prefill_latency=None,latency_scope='generate_batch including compaction, transfer and decoding; excludes router',
            router_runtime_file='routing_runtime.json'))
    return records


def score(output):
    from drivevqa_eval.score import score_rows
    output=Path(output)
    done=read_json(output/'generation_complete.json')
    if done['pilot'] or done['count']!=16817 or done['predictions_sha']!=digest(output/'predictions.jsonl'):
        raise ValueError('Full official scoring requires verified complete 16817-QA output')
    records=read_jsonl(output/'predictions.jsonl')
    if any(r['stop_reason'] not in ('eos','length') or r['generated_length']!=len(r['generated_ids']) or r['generated_length']>512 for r in records):
        raise ValueError('Invalid natural generation records')
    result=score_rows(records)
    result['evaluation_source']='generation'
    result['routing']=read_json(output/'routing.json')
    atomic_json(output/'scores.json',result)
    return result
