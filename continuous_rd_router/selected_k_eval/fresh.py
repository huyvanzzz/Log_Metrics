"""Generate internal-only references and remeasure every quality label consistently."""
from pathlib import Path
import time
import numpy as np
from filelock import FileLock
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,digest,identity
from rd_router import K7
from .plan import validate_plan
from .runtime import partition_jobs,batch_jobs,reference_tokens,nll_for_jobs

MODE='regenerate_internal'


def all_jobs(off_grid_jobs,qa_count):
    return [list(j) for j in sorted(set(map(tuple,off_grid_jobs))|
        {(i,k) for i in range(qa_count) for k in (*K7,1536)})]


def _save_array(path,array):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as stream:np.save(stream,array,allow_pickle=False)
    tmp.replace(path)


def prepare(output,*,target_input='',projected='',base='',merged='',work='',gpu_count=2,batch_size=4,
            generation_batch_size=4,parity_atol=.002,parity_rtol=.002):
    import router_kaggle as rk
    from internvl_topk_benchmark.config import GENERATION
    output=Path(output);plan=validate_plan(output);qa=read_json(output/'qa.json')
    work=Path(work or output/'work');work.mkdir(parents=True,exist_ok=True)
    if gpu_count not in (1,2) or min(batch_size,generation_batch_size)<1:raise ValueError('Invalid GPU/batch configuration')
    rows,frames,subset=rk.read_subset(plan['nll_path'],'main')
    if subset!=plan['policy']['subset_id']:raise ValueError('QA subset changed')
    internal=[rows[q['global_row']] for q in qa]
    for a,b in zip(qa,internal):
        if any(a[k]!=b[k] for k in ('frame_key','question','answer')):raise ValueError('QA metadata changed')
    # Original attention is optional because ALL NLL labels will be measured anew.
    matching=[]
    if target_input:
        target=Path(target_input);target=target.parent if target.is_file() else target
        matching=[target]
    else:
        for p in Path('/kaggle/input').rglob('targets.npy'):
            m=p.with_name('manifest.json')
            if m.exists() and read_json(m).get('targets_sha256')==plan['policy']['targets_sha256']:matching.append(p.parent)
    ranking='recomputed_last_prompt_layer17'
    files={}
    if matching:
        target=sorted(matching)[0]
        if digest(target/'targets.npy')!=plan['policy']['targets_sha256']:raise ValueError('Attached TARGET_INPUT differs from original ranking')
        scores=rk.open_target(target,rows,{k:plan['policy'][k] for k in ('subset_id','cache_id','model','dependency_revision')})
        order=np.argsort(-scores[[q['global_row'] for q in qa]],axis=1,kind='stable').astype('uint16')
        _save_array(output/'order.npy',order);files['order.npy']=digest(output/'order.npy')
        ranking='original_layer17_targets'
    if merged:
        from internvl_analysis.checkpoint import verify_artifact
        artifact=verify_artifact(merged);model_id=artifact['identity'];model_dir=artifact['path'];tokenizer_dir=model_dir
    else:
        base_dir,base_id=rk.get_base(base)
        if base_id!=plan['policy']['model']['base']:raise ValueError('Frozen base identity changed')
        model_dir,model_id=rk.prepare_llm(base_dir,work);tokenizer_dir=str(base_dir)
    if model_id!=plan['policy']['model']:raise ValueError('Frozen baseline/LoRA differs from the trained router experiment')
    frame_subset={r['frame_key']:frames[r['frame_key']] for r in internal}
    cache=rk.find_cache(projected,frame_subset,model_id['base'],required_id=plan['policy']['cache_id'])
    if cache is None:raise FileNotFoundError('Attach all-splits projected cache; raw NLL alone does not contain image features')
    prompts=rk.encode(internal,tokenizer_dir)
    prepared=[]
    for q,p in zip(qa,prompts):
        if len(p['input_ids'])!=q['prompt_length']:raise ValueError('Native prompt tokenization differs from router cache')
        prepared.append(dict(input_ids=p['input_ids'].tolist(),image_positions=p['image_positions'].tolist()))
    atomic_jsonl(output/'prepared_prompts.jsonl',prepared);files['prepared_prompts.jsonl']=digest(output/'prepared_prompts.jsonl')
    jobs=all_jobs(read_json(output/'jobs.json'),len(qa))
    parts=partition_jobs(jobs,qa,[512]*len(qa),gpu_count)
    spec=dict(fingerprint=plan['fingerprint'],reference_mode=MODE,gpu_count=gpu_count,batch_size=batch_size,
        generation_batch_size=generation_batch_size,parity_atol=float(parity_atol),parity_rtol=float(parity_rtol),
        generation=dict(GENERATION),
        model_identity=model_id,files=files,partitions=parts,ranking_source=ranking,
        baseline_generations=len(qa),unique_nll_jobs=len(jobs),reuse_original_nll=False,
        answer_policy='fresh baseline generated_ids; excludes terminal EOS except empty generation',
        position_policy='original RoPE positions',scope='3413_internal_test_only',no_training=True,
        evaluation_protocol='fresh_references_all_nll_remeasured',kernel='FP16 decoder; FP32 chunked logits; FP64 reduction')
    config=output/'execution_spec.json'
    if config.exists() and read_json(config)!=spec:raise ValueError('Fresh-reference execution protocol changed; choose another output')
    atomic_json(config,spec);atomic_json(output/'execution_paths.json',dict(cache=cache,model_dir=str(model_dir)))
    print('Fresh baseline generations:',len(qa),'NLL examples:',len(jobs),'GPU jobs:',[len(p) for p in parts],flush=True)
    return spec


def _features(ids,qa,reader):
    cached={};result=[]
    for i in ids:
        key=qa[i]['frame_key']
        if key not in cached:cached[key]=np.array(reader[reader.index[key]],copy=True)
        result.append(cached[key])
    return result


def validate_generated(rows,members,qa):
    if len(rows)!=len(members):raise ValueError('Baseline generation count changed')
    for row,i in zip(rows,members):
        if row['qa_index']!=i or row['qa_id']!=qa[i]['qa_id']:raise ValueError('Generated reference QA identity changed')
        ids=row['generated_ids'];reference_tokens(ids)
        if row['generated_length']!=len(ids) or len(ids)>512 or row['stop_reason'] not in ('eos','length'):
            raise ValueError('Invalid natural baseline generation')


def append_references(prompts,references,qa_count):
    prepared=[None]*qa_count
    for ref in references:
        i=ref['qa_index'];tokens=reference_tokens(ref['generated_ids']);p=prompts[i]
        if prepared[i] is not None:raise ValueError('Duplicate baseline reference')
        if len(p['input_ids'])+len(tokens)>4096:raise ValueError('Generated reference exceeds original context policy')
        prepared[i]=dict(p,input_ids=p['input_ids']+tokens,answer_len=len(tokens))
    return prepared


def worker(output,rank,*,preflight_only=False):
    import torch
    from transformers import AutoTokenizer
    from internvl_analysis.checkpoint import load_merged,verify_artifact
    from internvl_benchmark.cache import CacheReader
    from internvl_sum24.benchmark import generate_batch
    from internvl_benchmark.adapter import fuse_and_compact
    from internvl_analysis.collector import collect_prompt_attention
    from internvl_topk_benchmark.config import GENERATION
    output=Path(output);plan=validate_plan(output);spec=read_json(output/'execution_spec.json');paths=read_json(output/'execution_paths.json')
    if spec['reference_mode']!=MODE or spec['fingerprint']!=plan['fingerprint'] or not 0<=rank<spec['gpu_count']:raise ValueError('Invalid fresh-reference worker')
    if spec['generation']!=GENERATION:raise ValueError('Generation config changed')
    for name,sha in spec['files'].items():
        if digest(output/name)!=sha:raise ValueError('Fresh replay inputs changed')
    if verify_artifact(paths['model_dir'])['identity']!=spec['model_identity']:raise ValueError('VLM identity changed')
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    qa=read_json(output/'qa.json');prompts=read_jsonl(output/'prepared_prompts.jsonl');part=spec['partitions'][rank]
    ids=sorted({i for i,k in part},key=lambda i:(qa[i]['prompt_length'],i))
    folder=output/f'gpu_{rank}';folder.mkdir(exist_ok=True);status=folder/'status.json'
    protocol=identity(dict(plan=plan['fingerprint'],spec=spec))
    with FileLock(str(folder/'worker.lock'),timeout=0):
        model=load_merged(paths['model_dir'],'cuda:0').eval().requires_grad_(False)
        model.model.config.output_hidden_states=False
        tokenizer=AutoTokenizer.from_pretrained(paths['model_dir'],trust_remote_code=True,use_fast=False,local_files_only=True)
        reader=CacheReader(paths['cache']);references=[]
        generation=folder/'generation_batches';generation.mkdir(exist_ok=True)
        bs=spec['generation_batch_size']
        for b,left in enumerate(range(0,len(ids),bs)):
            members=ids[left:left+bs];file=generation/f'{b:06d}.json'
            if file.exists():
                saved=read_json(file)
                if saved['protocol']!=protocol or saved['members']!=members or saved['rows_sha']!=identity(saved['rows']):raise ValueError('Baseline generation journal changed')
                values=saved['rows']
            else:
                generated=generate_batch(model,tokenizer,[prompts[i] for i in members],_features(members,qa,reader),name='base')
                if len(generated)!=len(members):raise ValueError('Baseline generation batch count mismatch')
                values=[dict(v,qa_index=i,qa_id=qa[i]['qa_id'],global_row=qa[i]['global_row'],visual_tokens=1536)
                        for i,v in zip(members,generated)]
                validate_generated(values,members,qa)
                atomic_json(file,dict(protocol=protocol,members=members,rows=values,rows_sha=identity(values)))
            validate_generated(values,members,qa);references.extend(values)
            if b%20==0 or left+bs>=len(ids):
                atomic_json(status,dict(stage='baseline_generation',done=len(references),total=len(ids)))
                print('GPU',rank,'baseline generated/reused',len(references),'/',len(ids),flush=True)
        atomic_jsonl(folder/'generated_ids.jsonl',references);refs_sha=digest(folder/'generated_ids.jsonl')
        prepared=append_references(prompts,references,len(qa))
        # All ranking and quality use the same frozen selector method for every model.
        if spec['ranking_source']=='original_layer17_targets':
            order=np.load(output/'order.npy',mmap_mode='r');order_sha=digest(output/'order.npy')
        else:
            receipt=folder/'ranking.json';file=folder/'order.npy'
            if receipt.exists():
                saved=read_json(receipt)
                if saved['protocol']!=protocol or saved['members']!=ids or saved['order_sha']!=digest(file):raise ValueError('Recomputed ranking changed')
                order=np.load(file,mmap_mode='r')
            else:
                order=np.zeros((len(qa),1536),dtype='uint16')
                for left in range(0,len(ids),spec['batch_size']):
                    members=ids[left:left+spec['batch_size']];batch=[prompts[i] for i in members]
                    with torch.inference_mode():
                        fused=fuse_and_compact(model,batch,_features(members,qa,reader),topk=False)
                        width=fused['input_ids'].shape[1]
                        image_positions=[[p+width-len(r['input_ids']) for p in r['image_positions']] for r in batch]
                        scores=collect_prompt_attention(model,fused,image_positions,layer_ids=[17])[:,0].numpy()
                    if scores.shape!=(len(members),1536) or not np.isfinite(scores).all() or (scores<0).any():raise ValueError('Invalid Layer17 importance scores')
                    order[members]=np.argsort(-scores,axis=1,kind='stable').astype('uint16')
                    if left%(20*spec['batch_size'])==0:atomic_json(status,dict(stage='layer17_ranking',done=left+len(members),total=len(ids)))
                _save_array(file,order);atomic_json(receipt,dict(protocol=protocol,members=ids,order_sha=digest(file)))
            order_sha=digest(file)
        # NLL journals are bound to actual freshly generated token IDs and ranking,
        # so they can never silently reuse values measured on different answers.
        ordered=sorted(part,key=lambda j:(j[1],len(prepared[j[0]]['input_ids']),j[0]))
        batches=batch_jobs(ordered,spec['batch_size'])
        phase=dict(protocol=protocol,plan_fingerprint=plan['fingerprint'],references_sha=refs_sha,order_sha=order_sha,
            members=ids,batches=batches,reference_mode=MODE)
        phase['fingerprint']=identity(phase)
        phase_file=folder/'nll_phase.json'
        if phase_file.exists() and read_json(phase_file)!=phase:raise ValueError('Answers/ranking/batch plan changed; cannot reuse old NLL')
        atomic_json(phase_file,phase)
        probes=[ids[0],ids[len(ids)//2],ids[-1]] if ids else []
        parity=[]
        for k in (1536,8,64,512):
            if not probes:break
            requests=[[i,k] for i in probes]
            measured=nll_for_jobs(model,prepared,qa,reader,order,requests)
            singles=[nll_for_jobs(model,prepared,qa,reader,order,[j])[0] for j in requests]
            np.testing.assert_allclose(measured,singles,rtol=spec['parity_rtol'],atol=spec['parity_atol'])
            parity.append(dict(k=k,qa_indices=probes,max_abs_error=float(np.max(np.abs(measured-singles)))))
        atomic_json(folder/'preflight.json',dict(fingerprint=plan['fingerprint'],phase_fingerprint=phase['fingerprint'],
            passed=True,parity=parity,reference_mode=MODE,comparison='fresh-reference batched vs singleton; old NLL deliberately not reused'))
        if preflight_only:return
        journal=folder/'batches';journal.mkdir(exist_ok=True);done=0
        torch.cuda.reset_peak_memory_stats()
        for b,requests in enumerate(batches):
            file=journal/f'{b:06d}.json'
            if file.exists():
                saved=read_json(file)
                if saved['fingerprint']!=phase['fingerprint'] or saved['jobs']!=requests or saved['payload_sha']!=identity(saved['nll']):raise ValueError('Fresh NLL journal changed')
            else:
                torch.cuda.synchronize();started=time.monotonic()
                values=nll_for_jobs(model,prepared,qa,reader,order,requests)
                torch.cuda.synchronize()
                atomic_json(file,dict(fingerprint=phase['fingerprint'],jobs=requests,nll=values.tolist(),
                    payload_sha=identity(values.tolist()),seconds=time.monotonic()-started,evaluation_source='fresh_teacher_forcing'))
            done+=len(requests)
            if b%25==0 or b==len(batches)-1:
                atomic_json(status,dict(stage='fresh_nll',done=done,total=len(part),batch=b+1,batches=len(batches)))
                print('GPU',rank,'fresh NLL measured/reused',done,'/',len(part),flush=True)
        atomic_json(folder/'complete.json',dict(fingerprint=plan['fingerprint'],phase_fingerprint=phase['fingerprint'],
            jobs=len(part),batches=len(batches),references=len(references),reference_mode=MODE,
            peak_vram_bytes=int(torch.cuda.max_memory_allocated()),device=torch.cuda.get_device_name(0)))


def read_measurements(output,plan):
    output=Path(output);spec=read_json(output/'execution_spec.json');qa=read_json(output/'qa.json')
    if spec['fingerprint']!=plan['fingerprint'] or spec.get('reference_mode')!=MODE:raise ValueError('Fresh execution identity changed')
    protocol=identity(dict(plan=plan['fingerprint'],spec=spec))
    for name,sha in spec['files'].items():
        if digest(output/name)!=sha:raise ValueError('Fresh prepared input changed')
    result={};references=[];seconds=0.
    for rank,part in enumerate(spec['partitions']):
        folder=output/f'gpu_{rank}';phase=read_json(folder/'nll_phase.json')
        check={k:v for k,v in phase.items() if k!='fingerprint'}
        if identity(check)!=phase['fingerprint'] or phase['plan_fingerprint']!=plan['fingerprint'] or phase['protocol']!=protocol:raise ValueError('NLL phase identity changed')
        order_file=output/'order.npy' if spec['ranking_source']=='original_layer17_targets' else folder/'order.npy'
        if digest(order_file)!=phase['order_sha']:raise ValueError('Ranking changed after NLL measurement')
        if digest(folder/'generated_ids.jsonl')!=phase['references_sha']:raise ValueError('Generated IDs changed after scoring')
        values=read_jsonl(folder/'generated_ids.jsonl');validate_generated(values,phase['members'],qa);references.extend(values)
        complete=read_json(folder/'complete.json');preflight=read_json(folder/'preflight.json')
        if complete['phase_fingerprint']!=phase['fingerprint'] or complete['jobs']!=len(part) or not preflight['passed'] or preflight['phase_fingerprint']!=phase['fingerprint']:
            raise ValueError('Fresh measurement incomplete/preflight failed')
        if sorted(j for batch in phase['batches'] for j in batch)!=sorted(part):raise ValueError('NLL batch coverage changed')
        for b,jobs in enumerate(phase['batches']):
            payload=read_json(folder/'batches'/f'{b:06d}.json')
            nll=payload['nll']
            if payload['fingerprint']!=phase['fingerprint'] or payload['jobs']!=jobs or payload['payload_sha']!=identity(nll) or len(nll)!=len(jobs):raise ValueError('Fresh NLL receipt changed')
            for job,value in zip(jobs,nll):
                key=tuple(job)
                if key in result or not np.isfinite(value) or value<0:raise ValueError('Duplicate/nonfinite NLL')
                result[key]=float(value)
            seconds+=payload['seconds']
    expected=all_jobs(read_json(output/'jobs.json'),len(qa))
    if set(result)!=set(map(tuple,expected)):raise ValueError('Missing freshly measured ref/K7/selected-K labels')
    if sorted(r['qa_index'] for r in references)!=list(range(len(qa))):raise ValueError('Missing/duplicate baseline generated references')
    references.sort(key=lambda r:r['qa_index'])
    (output/'full_answers').mkdir(exist_ok=True)
    atomic_jsonl(output/'full_answers'/'predictions.jsonl',references)
    ref=np.asarray([result[(i,1536)] for i in range(len(qa))])
    nll7=np.asarray([[result[(i,k)] for k in K7] for i in range(len(qa))])
    return result,seconds,ref,nll7
