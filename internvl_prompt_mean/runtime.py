"""Two data shards collect mean-query Sum24, then existing benchmark consumes export."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import numpy as np
from filelock import FileLock
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,identity,digest
from internvl_analysis.storage import Journal
from internvl_sum24.data import SumReader,validate_sum
from internvl_sum24.config import PROMPT_SCHEMA

SCHEMA='internvl-prompt-mean-sum24-v1'
QUERY='mean_all_valid_nonvisual_native_prompt'
_PROCESSES={}


def sources():
    root=Path(__file__).resolve().parents[1]
    names=['internvl_prompt_mean/runtime.py','internvl_prompt_mean/collector.py','internvl_analysis/collector.py','internvl_benchmark/adapter.py']
    return dict(files={n:digest(root/n) for n in names},versions={n:importlib.metadata.version(n) for n in ('torch','transformers','tokenizers','numpy')})


def resolve_inputs(root,*,adapter_repo='',adapter_revision='',merged_model_input='',projected_cache_input='',base_input='',prepared_input=''):
    from internvl_analysis.checkpoint import verify_artifact,prepare_model,resolve_adapter,MODEL_ID,REVISION
    from internvl_analysis.runtime import find_cache
    from internvl_analysis.cache import validate_analysis_cache,cache_identity
    from internvl_analysis.inputs import prepare_test_inputs
    if merged_model_input:
        artifact=verify_artifact(merged_model_input);model=artifact['identity']
        from internvl_compact_checks.artifacts import _prepared,require_artifact_files
        require_artifact_files(artifact)
        if model['base'].get('model_id')!=MODEL_ID or model['base'].get('revision')!=REVISION:raise ValueError('Merged checkpoint is not pinned InternVL')
        if adapter_repo or adapter_revision:
            if not adapter_repo or not adapter_revision:raise ValueError('Set both adapter repo/revision or use merged provenance')
            requested=resolve_adapter(adapter_repo,adapter_revision)
            if {k:v for k,v in requested.items() if k not in ('path','config')}!=model['adapter']:raise ValueError('Adapter differs from merged artifact')
        p=_prepared(prepared_input)
        artifacts=dict(model_dir=artifact['path'],prepared_file=str(p.resolve()),test_sha256=digest(p),model_identity=model['base'])
    else:
        if not adapter_repo or not adapter_revision:raise ValueError('Set adapter repo/revision or merged model input')
        from internvl_benchmark.artifacts import resolve_artifacts
        artifacts=resolve_artifacts(root/'sources',checkpoint=base_input,prepared_input=prepared_input)
        adapter=resolve_adapter(adapter_repo,adapter_revision)
        destination=root.parent/'shared_models'/identity(dict(base=artifacts['model_identity'],adapter=adapter['hashes'],commit=adapter['revision']))
        if (destination/'manifest.json').exists():
            artifact=verify_artifact(destination)
            expected=dict(base=artifacts['model_identity'],adapter={k:v for k,v in adapter.items() if k not in ('path','config')},merge='fp32-cpu-to-fp16-v1')
            if any(artifact['identity'].get(k)!=v for k,v in expected.items()):raise ValueError('Merged artifact differs')
        else:artifact=prepare_model(artifacts['model_dir'],adapter_repo,adapter['revision'],destination,adapter_input=adapter['path'])
    cache=validate_analysis_cache(find_cache(projected_cache_input),model_identity=artifacts['model_identity'])
    rows=prepare_test_inputs(artifacts,cache)
    if len(rows)!=16817:raise ValueError('Expected full16817 test questions')
    measure=dict(model=artifact['identity'],merged_files=artifact['files'],prepared=artifacts['test_sha256'],cache=cache_identity(cache),mapping=identity(rows),
        policy=dict(kind='prompt_mean_nonvisual',query=QUERY,heads='mean_after_softmax',queries='mean_nonvisual_including_specials_and_camera_labels_excluding_padding',layers=list(range(24)),layer_reduction='sum',image_renormalization=False,precision='fp16_forward_fp32_attention_fp64_layer_sum',query_chunk=8))
    return rows,measure,dict(model_dir=artifact['path'],cache_receipt=cache,prepared_file=artifacts['prepared_file'])


def read_run(path,*,check_execution=False):
    path=Path(path).resolve();run=read_json(path)
    if run.get('schema')!=SCHEMA or identity({k:v for k,v in run.items() if k not in ('fingerprint','requests')})!=run.get('fingerprint'):raise ValueError('Mean-query run identity mismatch')
    if digest(path.parent/'samples.jsonl')!=run['samples_sha256']:raise ValueError('Mapping checksum mismatch')
    if check_execution and run['sources']!=sources():raise ValueError('Mean-query measurement code/library changed; choose new OUTPUT')
    return run


def prepare_prompt(output,*,adapter_repo='',adapter_revision='',merged_model_input='',projected_cache_input='',base_input='',prepared_input='',batch_size=8,mode='auto',source_identity=None):
    if type(batch_size) is not int or batch_size<1:raise ValueError('Invalid batch size')
    if mode not in ('auto','measure','resume','report'):raise ValueError('Unknown mode')
    output=Path(output).resolve();root=output/'mean_prompt';path=root/'run.json'
    if (output/'prompt/manifest.json').exists():
        existing=SumReader(output/'prompt')
        if existing.metadata['measurement']['policy'].get('query')!=QUERY:raise ValueError('Existing attention uses another query; choose new OUTPUT')
    if path.exists():
        old=read_run(path)
        if old['batch_size']!=batch_size:raise ValueError('Resume batch differs; choose new OUTPUT')
        if mode=='measure':raise FileExistsError('Measurement exists; use auto/resume')
        if mode=='report':finalize_prompt(path);return path
        read_run(path,check_execution=True)
        # Location receipt still validated by workers; avoid rehashing cache on same session.
        execution=read_json(root/'execution.json')
        requests=dict(adapter_repo=adapter_repo,adapter_revision=adapter_revision,merged_model_input=merged_model_input,projected_cache_input=projected_cache_input,base_input=base_input,prepared_input=prepared_input)
        if requests==old['requests'] and _locations_unchanged(execution):return path
    elif mode in ('resume','report'):raise FileNotFoundError('No mean-query measurement to resume')
    else:old=None
    from internvl_compact_checks.runtime import pid_alive
    for record in root.glob('worker*.json'):
        if pid_alive(read_json(record)['pid']):raise RuntimeError('Attention workers still alive; wait before prepare')
    root.mkdir(parents=True,exist_ok=True)
    with FileLock(str(root/'prepare.lock')):
        requests=dict(adapter_repo=adapter_repo,adapter_revision=adapter_revision,merged_model_input=merged_model_input,projected_cache_input=projected_cache_input,base_input=base_input,prepared_input=prepared_input)
        rows,measurement,execution=resolve_inputs(output,**requests)
        run=dict(schema=SCHEMA,count=len(rows),batch_size=batch_size,measurement=measurement,sources=sources(),requests=requests)
        if old:
            if any(old[k]!=run[k] for k in ('count','measurement','sources')):raise ValueError('Mean-query input identity differs; choose new OUTPUT')
            if read_jsonl(root/'samples.jsonl')!=rows:raise ValueError('Prompt mapping differs')
        else:atomic_jsonl(root/'samples.jsonl',rows)
        run['samples_sha256']=digest(root/'samples.jsonl');run['fingerprint']=identity({k:v for k,v in run.items() if k not in ('fingerprint','requests')})
        execution['signatures']=_signatures(execution)
        atomic_json(root/'execution.json',execution);atomic_json(path,run)
        atomic_json(root/'provenance.json',dict(source=source_identity or {},measurement=measurement))
    return path


def _signatures(execution):
    model=Path(execution['model_dir']);cache=Path(execution['cache_receipt']['path'])
    names=[model/'manifest.json']+[model/n for n in read_json(model/'manifest.json')['files']]+[cache/n for n in ('manifest.json','index.json','projected.npy')]
    return {str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in names}


def _locations_unchanged(execution):
    try:return execution.get('signatures')==_signatures(execution)
    except (OSError,KeyError):return False


def execution_paths(path):
    e=read_json(Path(path).parent/'execution.json')
    return dict(merged_model_input=e['model_dir'],projected_cache_input=e['cache_receipt']['path'],prepared_input=e['prepared_file'])


def assigned(run,rank):
    mid=(run['count']+1)//2
    return list(range(0,mid)) if rank==0 else list(range(mid,run['count']))


def load_batch(path,rank,start,*,run=None):
    run=read_run(path) if run is None else run;value=Journal(Path(path).parent/'shards',run['fingerprint']).load('rank'+str(rank),str(start))
    if value is not None:
        meta,arrays=value;expected=assigned(run,rank)[start:start+run['batch_size']]
        if meta['rows']!=expected or len(meta['query_counts'])!=len(expected) or any(type(c) is not int or c<1 for c in meta['query_counts']):raise ValueError('Invalid batch mapping/query counts')
        validate_sum(arrays['scores'])
        if arrays['scores'].shape!=(len(expected),1536):raise ValueError('Invalid batch shape')
    return value


def commit(path,rank,start,rows,values,query_counts,*,run=None):
    run=read_run(path) if run is None else run;values=np.asarray(values);validate_sum(values)
    expected=assigned(run,rank)[start:start+run['batch_size']]
    if rows!=expected or values.shape!=(len(expected),1536) or len(query_counts)!=len(rows) or any(type(c) is not int or c<1 for c in query_counts):raise ValueError('Invalid attention batch')
    Journal(Path(path).parent/'shards',run['fingerprint']).save('rank'+str(rank),str(start),dict(rows=rows,query_counts=query_counts),dict(scores=values))


def finalize_prompt(path):
    path=Path(path).resolve();run=read_run(path);out=path.parent.parent/'prompt'
    if (out/'manifest.json').exists():
        reader=SumReader(out)
        if reader.metadata.get('measurement_fingerprint')!=run['fingerprint']:raise ValueError('Final attention identity differs')
        return out
    out.mkdir(parents=True,exist_ok=True)
    with FileLock(str(out/'finalize.lock')):
        temp=out/'attention.partial.npy';a=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float32,shape=(run['count'],1536));seen=set();counts=[0]*run['count']
        try:
            for rank in (0,1):
                own=assigned(run,rank)
                for start in tqdm(range(0,len(own),run['batch_size']),desc=f'Finalize GPU{rank}',unit='batch'):
                    value=load_batch(path,rank,start,run=run)
                    if value is None:raise ValueError('Attention measurement incomplete; run/wait attention first')
                    meta,arrays=value;rows=meta['rows']
                    if seen.intersection(rows):raise ValueError('Duplicate attention rows')
                    a[rows]=arrays['scores'];seen.update(rows)
                    for i,c in zip(rows,meta['query_counts']):counts[i]=c
            if len(seen)!=run['count']:raise ValueError('Attention coverage incomplete')
            a.flush();del a
            with temp.open('r+b') as f:os.fsync(f.fileno())
            os.replace(temp,out/'attention.npy')
        finally:
            if 'a' in locals():del a
        samples=read_jsonl(path.parent/'samples.jsonl');atomic_jsonl(out/'samples.jsonl',samples)
        metadata=dict(schema=PROMPT_SCHEMA,measurement=run['measurement'],measurement_fingerprint=run['fingerprint'],layer_reduction='sum',query_reduction='mean_nonvisual',layers=list(range(24)),accumulator='float64_then_float32',query_counts=counts,shape=[run['count'],1536],dtype='float32')
        atomic_json(out/'metadata.json',metadata)
        (out/'README.md').write_text('Mean heads -> mean all valid nonvisual native prompt queries -> SUM layers0-23. FP32 per sample; not renormalized over image positions. Nonvisual queries before image keys contribute zero by causality and remain in denominator.\n',encoding='utf-8')
        files={n:digest(out/n) for n in ('attention.npy','samples.jsonl','metadata.json','README.md')}
        atomic_json(out/'manifest.json',dict(schema=PROMPT_SCHEMA,complete=True,fingerprint=identity(metadata),shape=metadata['shape'],files=files))
    return out


def measurement_complete(path,run=None):
    path=Path(path);run=read_run(path) if run is None else run
    out=path.parent.parent/'prompt'
    if (out/'manifest.json').exists():
        reader=SumReader(out)
        if reader.metadata.get('measurement_fingerprint')!=run['fingerprint']:raise ValueError('Final attention identity differs')
        return True
    return all(load_batch(path,rank,start,run=run) is not None
        for rank in (0,1) for start in range(0,len(assigned(run,rank)),run['batch_size']))


def launch_workers(path):
    from internvl_compact_checks.runtime import pid_alive
    path=Path(path).resolve();root=path.parent;run=read_run(path,check_execution=True)
    with FileLock(str(root/'launch.lock')):
        records=[read_json(p) for p in root.glob('worker[01].json')]
        live=[r for r in records if pid_alive(r['pid'])]
        if live:
            attempt=read_json(root/'attempt.json')['id']
            by_rank={r['rank']:r for r in records}
            for rank in (0,1):
                record=by_rank.get(rank);status=root/f'status{rank}.json'
                if record is None or record.get('attempt')!=attempt or not status.exists():raise RuntimeError('Partial attention worker group; inspect logs')
                state=read_json(status)
                if state.get('attempt')!=attempt or state.get('state')=='failed':raise RuntimeError('Attention worker failed/stale; inspect logs')
                if not pid_alive(record['pid']) and state.get('state')!='done':raise RuntimeError('Attention worker exited before completion; inspect logs')
            return
        if measurement_complete(path,run):return
        from scripts.kaggle_source_setup import ensure_no_workers
        ensure_no_workers([root])
        attempt=uuid.uuid4().hex;atomic_json(root/'attempt.json',dict(id=attempt))
        registry=Path(tempfile.gettempdir())/'internvl-analysis-processes'
        try:
            for rank in (0,1):
                log=root/f'worker{rank}.log';atomic_json(root/f'status{rank}.json',dict(state='starting',rank=rank,attempt=attempt,heartbeat=time.time(),processed=0))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),PYTHONPATH=str(Path(__file__).resolve().parents[1])+os.pathsep+os.environ.get('PYTHONPATH',''))
                with log.open('a',encoding='utf-8') as f:proc=subprocess.Popen([sys.executable,'-u','-m','internvl_prompt_mean.runtime','--run',str(path),'--rank',str(rank),'--attempt',attempt],env=env,stdout=f,stderr=subprocess.STDOUT)
                _PROCESSES[proc.pid]=proc;record=dict(pid=proc.pid,rank=rank,attempt=attempt,log=str(log))
                atomic_json(root/f'worker{rank}.json',record);atomic_json(registry/f'worker-{proc.pid}.json',record)
        except BaseException:
            atomic_json(root/'abort.json',dict(attempt=attempt,error='Worker launch failed'));raise


def wait_workers(path):
    from internvl_compact_checks.runtime import pid_alive
    path=Path(path).resolve();root=path.parent;run=read_run(path)
    if not any(pid_alive(read_json(p)['pid']) for p in root.glob('worker[01].json')) and measurement_complete(path,run):return
    bars={r:tqdm(total=len(assigned(run,r)),desc=f'GPU{r} mean-query attention',unit='question') for r in (0,1)}
    try:
        while True:
            states=[read_json(root/f'status{r}.json') for r in (0,1)]
            for rank,s in enumerate(states):
                record=read_json(root/f'worker{rank}.json')
                if s['state']=='failed':raise RuntimeError(f'GPU{rank}: {s.get("error")}; log: {record["log"]}')
                if s['state']!='done' and (not pid_alive(record['pid']) or time.time()-s['heartbeat']>180):raise RuntimeError('Attention worker died/stale; log: '+record['log'])
                bars[rank].n=s.get('processed',0);bars[rank].set_postfix(stage=s.get('stage'),batch=run['batch_size']);bars[rank].refresh()
            if all(s['state']=='done' for s in states) and all(not pid_alive(read_json(root/f'worker{r}.json')['pid']) for r in (0,1)):return
            time.sleep(1)
    finally:
        for b in bars.values():b.close()


def worker(path,rank,attempt):
    import torch
    from internvl_analysis.checkpoint import load_merged
    from internvl_benchmark.cache import open_cache
    from .collector import collect_prompt_mean_sum24,native_mean_oracle
    path=Path(path).resolve();root=path.parent;run=read_run(path,check_execution=True);e=read_json(root/'execution.json');stop=threading.Event();mutex=threading.Lock()
    state=dict(rank=rank,state='running',attempt=attempt,heartbeat=time.time(),processed=0)
    def update(**kw):
        with mutex:state.update(kw);state['heartbeat']=time.time();atomic_json(root/f'status{rank}.json',state)
    def beat():
        while not stop.wait(2):update()
    thread=threading.Thread(target=beat,daemon=True);thread.start()
    def check():
        if (root/'abort.json').exists() and read_json(root/'abort.json').get('attempt')==attempt:raise RuntimeError('Sibling attention worker failed; see logs')
    try:
        with FileLock(str(root/f'worker{rank}.lock'),timeout=0),torch.inference_mode():
            check()
            if not _locations_unchanged(e):raise ValueError('Artifacts changed after parent validation')
            update(stage='load_model');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            model=load_merged(e['model_dir'],'cuda:0');cache=open_cache(e['cache_receipt']);samples=read_jsonl(root/'samples.jsonl');own=assigned(run,rank)
            update(stage='preflight');short=min(own,key=lambda i:len(samples[i]['input_ids']))
            report=native_mean_oracle(model,samples[short],[cache[samples[short]['feature_index']]])
            long=max(own,key=lambda i:len(samples[i]['input_ids']))
            probes=list(dict.fromkeys([short,long]))
            batched=collect_prompt_mean_sum24(model,[samples[i] for i in probes],[cache[samples[i]['feature_index']] for i in probes])['scores']
            errors=[]
            for slot,index in enumerate(probes):
                single=collect_prompt_mean_sum24(model,[samples[index]],[cache[samples[index]['feature_index']]])['scores'][0]
                np.testing.assert_allclose(batched[slot],single,atol=24e-3,rtol=1e-2)
                errors.append(float(np.max(np.abs(batched[slot]-single))))
            report['batch_single_max_absolute_errors']=errors
            del batched
            stress=sorted(own,key=lambda i:len(samples[i]['input_ids']),reverse=True)[:run['batch_size']]
            values=collect_prompt_mean_sum24(model,[samples[i] for i in stress],[cache[samples[i]['feature_index']] for i in stress]);validate_sum(values['scores']);del values
            atomic_json(root/f'preflight{rank}.json',dict(attempt=attempt,report=report))
            while not all((root/f'preflight{r}.json').exists() and read_json(root/f'preflight{r}.json').get('attempt')==attempt for r in (0,1)):check();time.sleep(.25)
            done=0
            for start in range(0,len(own),run['batch_size']):
                check();rows=own[start:start+run['batch_size']]
                if load_batch(path,rank,start,run=run) is None:
                    update(stage='measure');features=[cache[samples[i]['feature_index']] for i in rows]
                    if any(a.shape!=(6,256,2048) or a.dtype!=np.float16 or not np.isfinite(a).all() for a in features):raise ValueError('Invalid projected batch')
                    value=collect_prompt_mean_sum24(model,[samples[i] for i in rows],features)
                    commit(path,rank,start,rows,value['scores'],value['query_counts'],run=run)
                done+=len(rows);update(stage='committed',processed=done)
            update(state='done',stage='done',processed=len(own))
    except BaseException as error:
        atomic_json(root/'abort.json',dict(attempt=attempt,error=str(error)));update(state='failed',error=f'{type(error).__name__}: {error}');raise
    finally:
        stop.set();thread.join(timeout=3)
        (Path(tempfile.gettempdir())/'internvl-analysis-processes'/f'worker-{os.getpid()}.json').unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--rank',type=int,required=True);p.add_argument('--attempt',required=True);a=p.parse_args();worker(a.run,a.rank,a.attempt)
