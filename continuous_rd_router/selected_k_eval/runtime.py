"""Exact reference/ranking preparation and two-GPU journaled NLL replay."""
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from filelock import FileLock
from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,identity,read_json,read_jsonl
from rd_router import K7
from .plan import validate_plan

EOS=92542


def reference_tokens(ids,eos=EOS):
    if not isinstance(ids,list) or any(type(i) is not int or not 0<=i<92553 for i in ids):
        raise ValueError('Require exact native generated_ids, not decoded/re-tokenized text')
    # Same attach_generated_tokens policy used to create the original NLL labels.
    result=ids[:-1] if ids and ids[-1]==eos else list(ids)
    return result or [eos]


def find_references(explicit,expected_sha,root='/kaggle/input'):
    if explicit:
        p=Path(explicit)
        if not p.is_file() or digest(p)!=expected_sha:
            raise ValueError('REFERENCES_INPUT must be the original full_answers/predictions.jsonl with the NLL manifest checksum')
        return p
    candidates=[]
    for p in Path(root).rglob('predictions.jsonl'):
        if digest(p)==expected_sha:candidates.append(p)
    if not candidates:
        raise FileNotFoundError('Missing original baseline generated token IDs. Attach full_answers/predictions.jsonl '
            f'with SHA256={expected_sha}; the results ZIP/NLL numbers alone are insufficient. '
            'Do not substitute GT A, re-tokenized text, or newly generated answers.')
    return sorted(candidates)[0]


def partition_jobs(jobs,qa,answer_lengths,gpu_count):
    if gpu_count not in (1,2):raise ValueError('Use one or two GPU workers')
    groups={}
    for row,k in jobs:
        frame=qa[row]['frame_key']
        groups.setdefault(frame,[]).append([row,k])
    weights={f:sum((qa[row]['prompt_length']-1536+k+answer_lengths[row])**2 for row,k in work)
             for f,work in groups.items()}
    parts=[[] for _ in range(gpu_count)];loads=[0]*gpu_count
    for frame in sorted(groups,key=lambda f:(-weights[f],f)):
        rank=min(range(gpu_count),key=lambda r:(loads[r],r))
        parts[rank].extend(groups[frame]);loads[rank]+=weights[frame]
    for part in parts:
        part.sort(key=lambda j:(j[1],qa[j[0]]['prompt_length']+answer_lengths[j[0]],j[0]))
    return parts


def batch_jobs(jobs,batch_size):
    if type(batch_size) is not int or batch_size<1:raise ValueError('Positive batch size required')
    batches=[]
    for k in sorted({j[1] for j in jobs}):
        members=[j for j in jobs if j[1]==k]
        batches.extend(members[s:s+batch_size] for s in range(0,len(members),batch_size))
    return batches


def prepare(output,*,references='',target_input='',projected='',base='',merged='',work='',gpu_count=2,batch_size=4,
            parity_atol=2e-3,parity_rtol=2e-3,reference_mode='regenerate_internal',generation_batch_size=4):
    if reference_mode=='regenerate_internal':
        from .fresh import prepare as fresh_prepare
        return fresh_prepare(output,target_input=target_input,projected=projected,base=base,merged=merged,work=work,
            gpu_count=gpu_count,batch_size=batch_size,generation_batch_size=generation_batch_size,
            parity_atol=parity_atol,parity_rtol=parity_rtol)
    if reference_mode!='original':raise ValueError('Unknown reference mode')
    import router_kaggle as rk
    output=Path(output);plan=validate_plan(output)
    qa=read_json(output/'qa.json');jobs=read_json(output/'jobs.json')
    work=Path(work or output/'work');work.mkdir(parents=True,exist_ok=True)
    if gpu_count not in (1,2) or batch_size<1 or parity_atol<0 or parity_rtol<0:
        raise ValueError('Invalid execution configuration')
    # Fail before any weight download if original token IDs/ranking are missing.
    ref_path=find_references(references,plan['policy']['references_sha256'])
    if not target_input:
        matching=[]
        for p in Path('/kaggle/input').rglob('targets.npy'):
            m=p.with_name('manifest.json')
            if m.exists() and read_json(m).get('targets_sha256')==plan['policy']['targets_sha256']:
                matching.append(p.parent)
        if not matching:raise FileNotFoundError('Attach original target_last_layer17/targets.npy + manifest.json + samples.jsonl')
        target_input=sorted(matching)[0]
    target=Path(target_input)
    if target.is_file():target=target.parent
    if digest(target/'targets.npy')!=plan['policy']['targets_sha256']:
        raise ValueError('Ranking differs from the original NLL measurement; cannot mix it with cached K7 labels')
    rows,frames,subset=rk.read_subset(plan['nll_path'],'main')
    if subset!=plan['policy']['subset_id']:raise ValueError('Original QA subset changed')
    all_refs=read_jsonl(ref_path)
    if len(all_refs)!=len(rows):raise ValueError('Reference row count mismatch')
    scores=rk.open_target(target,rows,{k:plan['policy'][k] for k in ('subset_id','cache_id','model','dependency_revision')})
    internal_rows=[];tokens=[]
    for item in qa:
        i=item['global_row'];row=rows[i];ref=all_refs[i]
        if ref.get('sample_id')!=row['sample_id'] or ref.get('eval_id')!=i:
            raise ValueError('Original generated references have different QA identity/order')
        if row['frame_key']!=item['frame_key'] or row['question']!=item['question'] or row['answer']!=item['answer']:
            raise ValueError('Internal QA metadata differs')
        internal_rows.append(row);tokens.append(reference_tokens(ref['generated_ids']))
    index=np.asarray([r['global_row'] for r in qa])
    order=np.argsort(-scores[index],axis=1,kind='stable').astype('uint16')
    np.save(output/'order.npy',order)
    if merged:
        from internvl_analysis.checkpoint import verify_artifact
        artifact=verify_artifact(merged)
        model_id=artifact['identity'];model_dir=artifact['path'];tokenizer_dir=artifact['path']
    else:
        base_dir,base_id=rk.get_base(base)
        if base_id!=plan['policy']['model']['base']:raise ValueError('Base model differs from NLL labels')
        model_dir,model_id=rk.prepare_llm(base_dir,work)
        tokenizer_dir=str(base_dir)
    if model_id!=plan['policy']['model']:raise ValueError('Frozen merged model identity differs from original NLL labels')
    frame_subset={r['frame_key']:frames[r['frame_key']] for r in internal_rows}
    cache=rk.find_cache(projected,frame_subset,model_id['base'],required_id=plan['policy']['cache_id'])
    if cache is None:raise FileNotFoundError('Attach original all-splits projected cache; no image downloading/extraction is performed')
    prompts=rk.encode(internal_rows,tokenizer_dir)
    encoded=[]
    for row,prompt,ids in zip(qa,prompts,tokens):
        if len(prompt['input_ids'])!=row['prompt_length']:raise ValueError('Native tokenization differs from cached router prompt lengths')
        full=np.concatenate((prompt['input_ids'],np.asarray(ids,dtype='int32')))
        if len(full)>4096:raise ValueError('Reference exceeds original NLL context limit')
        encoded.append(dict(input_ids=full.tolist(),image_positions=prompt['image_positions'].tolist(),answer_len=len(ids)))
    atomic_jsonl(output/'prepared.jsonl',encoded)
    lengths=[len(ids) for ids in tokens]
    parts=partition_jobs(jobs,qa,lengths,gpu_count)
    spec=dict(fingerprint=plan['fingerprint'],gpu_count=gpu_count,batch_size=batch_size,
        parity_atol=float(parity_atol),parity_rtol=float(parity_rtol),reference_source_sha=digest(ref_path),
        targets_sha=plan['policy']['targets_sha256'],model_identity=model_id,
        files={name:digest(output/name) for name in ('prepared.jsonl','order.npy')},
        partitions=parts,answer_policy='mean generated tokens; excludes terminal EOS except empty generation',
        position_policy='original RoPE positions',scope='3413_internal_test_only',
        kernel='original collector.score_fixed_answer, FP16 decoder / FP32 logits / FP64 reduction',
        no_generation=True,no_training=True)
    execution_path=output/'execution_spec.json'
    if execution_path.exists() and read_json(execution_path)!=spec:
        raise ValueError('Teacher-forcing execution protocol changed; use a new output')
    atomic_json(execution_path,spec)
    # Paths may change on another Kaggle session; identities and payload hashes may not.
    atomic_json(output/'execution_paths.json',dict(cache=cache,model_dir=str(model_dir)))
    print('Prepared internal QA:',len(encoded),'GPU unique jobs:',[len(p) for p in parts],flush=True)
    return spec


def nll_for_jobs(model,prepared,qa,reader,order,jobs):
    import torch
    from internvl_benchmark.adapter import fuse_and_compact
    from internvl_analysis.collector import score_fixed_answer
    batch=[];features=[];feature_cache={}
    for row,k in jobs:
        item=dict(prepared[row])
        if k!=1536:item['selection']=np.sort(order[row,:k]).tolist()
        batch.append(item)
        key=qa[row]['frame_key']
        if key not in feature_cache:
            feature=np.array(reader[reader.index[key]],copy=True)
            if feature.shape!=(6,256,2048) or feature.dtype!=np.float16 or not np.isfinite(feature).all():
                raise ValueError('Invalid frozen visual feature payload')
            feature_cache[key]=feature
        feature=feature_cache[key]
        features.append(feature)
    if any(k==1536 for _,k in jobs) and not all(k==1536 for _,k in jobs):
        raise ValueError('Full/pruned requests must use separate batches')
    with torch.inference_mode():
        fused=fuse_and_compact(model,batch,features,topk=jobs[0][1]!=1536)
        labels=torch.full_like(fused['input_ids'],-100)
        for i,item in enumerate(batch):
            n=item['answer_len'];labels[i,-n:]=fused['input_ids'][i,-n:]
        nll=-score_fixed_answer(model,fused,labels,chunk_size=64).numpy()
    if not np.isfinite(nll).all() or (nll<0).any():raise FloatingPointError('Invalid measured NLL')
    return nll


def worker(output,rank,*,preflight_only=False):
    if read_json(Path(output)/'execution_spec.json').get('reference_mode')=='regenerate_internal':
        from .fresh import worker as fresh_worker
        return fresh_worker(output,rank,preflight_only=preflight_only)
    import torch
    from internvl_analysis.checkpoint import load_merged,verify_artifact
    from internvl_benchmark.cache import CacheReader
    output=Path(output);plan=validate_plan(output)
    spec=read_json(output/'execution_spec.json');paths=read_json(output/'execution_paths.json')
    if spec['fingerprint']!=plan['fingerprint'] or not 0<=rank<spec['gpu_count']:
        raise ValueError('Execution/worker identity mismatch')
    for name,sha in spec['files'].items():
        if digest(output/name)!=sha:raise ValueError('Prepared replay inputs changed')
    if verify_artifact(paths['model_dir'])['identity']!=spec['model_identity']:
        raise ValueError('VLM identity changed')
    if not torch.cuda.is_available():raise RuntimeError('Teacher forcing requires CUDA')
    torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    qa=read_json(output/'qa.json');prepared=read_jsonl(output/'prepared.jsonl')
    order=np.load(output/'order.npy',mmap_mode='r')
    with np.load(output/'labels.npz') as labels:
        ref=labels['nll_ref'];nll7=labels['nll7']
    reader=CacheReader(paths['cache'])
    part=spec['partitions'][rank]
    folder=output/f'gpu_{rank}';folder.mkdir(exist_ok=True)
    with FileLock(str(folder/'worker.lock'),timeout=0):
        model=load_merged(paths['model_dir'],'cuda:0').eval().requires_grad_(False)
        ids=sorted({j[0] for j in part}) or list(range(len(qa)))
        ids=sorted(ids,key=lambda i:len(prepared[i]['input_ids']))
        probes=list(dict.fromkeys([ids[0],ids[len(ids)//2],ids[-1]]))
        parity=[]
        for k in (1536,8,64,512):
            jobs=[[i,k] for i in probes]
            measured=nll_for_jobs(model,prepared,qa,reader,order,jobs)
            singles=np.asarray([nll_for_jobs(model,prepared,qa,reader,order,[j])[0] for j in jobs])
            expected=ref[probes] if k==1536 else nll7[probes,K7.index(k)]
            np.testing.assert_allclose(measured,singles,rtol=spec['parity_rtol'],atol=spec['parity_atol'])
            np.testing.assert_allclose(measured,expected,rtol=spec['parity_rtol'],atol=spec['parity_atol'])
            parity.append(dict(k=k,qa_indices=probes,measured=measured.tolist(),expected=expected.tolist(),
                max_abs_error=float(np.max(np.abs(measured-expected)))))
        atomic_json(folder/'preflight.json',dict(fingerprint=plan['fingerprint'],parity=parity,passed=True))
        if preflight_only:return
        batches=batch_jobs(part,spec['batch_size']);journal=folder/'batches';journal.mkdir(exist_ok=True)
        status=folder/'status.json';done=0
        torch.cuda.reset_peak_memory_stats()
        for number,jobs in enumerate(batches):
            path=journal/f'{number:06d}.json'
            if path.exists():
                saved=read_json(path)
                if saved['fingerprint']!=plan['fingerprint'] or saved['jobs']!=jobs or saved['payload_sha']!=identity(saved['nll']):
                    raise ValueError('Teacher-forcing batch receipt differs')
            else:
                torch.cuda.synchronize();started=time.monotonic()
                values=nll_for_jobs(model,prepared,qa,reader,order,jobs)
                torch.cuda.synchronize();seconds=time.monotonic()-started
                atomic_json(path,dict(fingerprint=plan['fingerprint'],jobs=jobs,nll=values.tolist(),
                    payload_sha=identity(values.tolist()),seconds=seconds,evaluation_source='measured_selected_k'))
            done+=len(jobs)
            if number%25==0 or number==len(batches)-1:
                atomic_json(status,dict(done=done,total=len(part),batch=number+1,batches=len(batches)))
                print('GPU',rank,'measured/reused',done,'/',len(part),flush=True)
        atomic_json(folder/'complete.json',dict(fingerprint=plan['fingerprint'],jobs=len(part),batches=len(batches),
            peak_vram_bytes=int(torch.cuda.max_memory_allocated()),device=torch.cuda.get_device_name(0)))


def launch(output,*,preflight_only=False):
    import torch
    output=Path(output);validate_plan(output)
    spec=read_json(output/'execution_spec.json');count=spec['gpu_count']
    if torch.cuda.device_count()<count:raise RuntimeError(f'Enable {count} GPUs in Kaggle settings')
    source=Path(__file__).resolve().parents[1];active=[]
    try:
        for rank in range(count):
            log=output/f'gpu_{rank}.log';stream=log.open('a',encoding='utf8')
            args=[sys.executable,str(source/'run_selected_k.py'),'worker','--output',str(output),'--rank',str(rank)]
            if preflight_only:args.append('--preflight-only')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
            proc=subprocess.Popen(args,cwd=source,env=env,stdout=stream,stderr=subprocess.STDOUT)
            active.append((proc,stream,log))
        last=0
        while any(p.poll() is None for p,_,_ in active):
            for p,_,log in active:
                if p.poll() not in (None,0):raise RuntimeError(log.read_text(encoding='utf8')[-7000:])
            if time.monotonic()-last>=20:
                progress=[]
                for rank in range(count):
                    file=output/f'gpu_{rank}'/'status.json'
                    progress.append(read_json(file) if file.exists() else dict(stage='load / parity check'))
                print('Teacher-forcing progress:',progress,flush=True);last=time.monotonic()
            time.sleep(2)
        for p,_,log in active:
            if p.returncode:raise RuntimeError(log.read_text(encoding='utf8')[-7000:])
    finally:
        for p,stream,_ in active:
            if p.poll() is None:p.terminate();p.wait()
            stream.close()
