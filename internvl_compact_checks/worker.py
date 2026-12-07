"""One model per GPU; explicit commands run tasks sequentially until stopped."""
import argparse
import os
from pathlib import Path
import tempfile
import threading
import time
import traceback
from filelock import FileLock
from internvl_benchmark.store import atomic_json,read_json,read_jsonl


def check_group(root,rank,attempt):
    from .runtime import pid_alive
    root=Path(root);folder=root/'workers';schedule=read_json(folder/'active.json')
    if schedule['attempt']!=attempt:raise RuntimeError('Worker attempt superseded')
    stop=folder/'stop.json'
    if stop.exists() and read_json(stop).get('attempt')==attempt:raise InterruptedError('Safe stop requested')
    for peer in schedule['participants']:
        if peer==rank:continue
        status=folder/f'status{peer}.json';record=folder/f'worker{peer}.json'
        if not status.exists():continue
        state=read_json(status)
        if state.get('attempt')!=attempt:raise RuntimeError('Sibling attempt changed')
        if state.get('state')=='failed':raise RuntimeError('Sibling failed: '+state.get('error','unknown'))
        if record.exists() and read_json(record).get('attempt')==attempt and state.get('state')!='done' and not pid_alive(read_json(record)['pid']):raise RuntimeError('Sibling exited abruptly')
        if time.time()-state.get('heartbeat',0)>180 and state.get('state')!='done':raise RuntimeError('Sibling heartbeat stale')


def check_model_manifest(execution,run):
    root=Path(execution['merged_model_dir']).resolve();manifest=read_json(root/'manifest.json')
    if manifest.get('status')!='complete' or manifest.get('schema')!='internvl-analysis-merged-v1' or manifest.get('dtype')!='float16' or manifest.get('identity')!=run['source']['model'] or manifest.get('files')!=run['source']['merged_files']:
        raise ValueError('Merged model manifest identity differs from measurement run')
    return root


def open_projected(execution,run):
    import numpy as np
    from internvl_analysis.cache import cache_identity
    from internvl_benchmark.cache import open_cache
    receipt=execution['cache_receipt'];root=Path(execution['cache_dir']).resolve()
    if Path(receipt['path']).resolve()!=root:raise ValueError('Projected receipt path differs from cache_dir')
    if cache_identity(receipt)!=run['source']['cache']:raise ValueError('Projected cache receipt identity differs from run')
    array=open_cache(receipt).array
    if array.dtype!=np.float16 or list(array.shape)!=receipt['manifest']['shape'] or array.shape[1:]!=(6,256,2048):raise ValueError('Projected cache header dtype/shape differs')
    if receipt.get('payload_sample'):
        from internvl_lora.cache import _sample
        if _sample(root/'projected.npy')!=receipt['payload_sample']:raise ValueError('Projected payload sample changed')
    return array


def worker_rows(run,rows,rank):
    own={sid for b in run['batches'] if b['rank']==rank for sid in b['sample_ids']}
    return own,[r for r in rows if r['sample_id'] in own]


def requires_preflight(previous,current):
    return (not set(current['tasks'])<=set(previous['tasks']) or set(current['work_ids'])!=set(previous['work_ids']) or current['batches']!=previous['batches'])


def execute_command(root,run,rank,command,model,tokenizer,cache,update,check,*,shared_fn=None,causal_fn=None):
    from .engine import execute_shared,execute_causal
    shared_fn=shared_fn or execute_shared;causal_fn=causal_fn or execute_causal
    task=command['task']
    if task=='shared':return shared_fn(root,run,rank,model,tokenizer,cache,progress=update,check=check)
    if task.startswith('causal_'):return causal_fn(root,run,rank,task,model,tokenizer,cache,progress=update,check=check)
    if task.startswith('localization_'):
        from .state import ready_for
        if not ready_for(root,run,task):raise ValueError('Run shared preparation cell first')
        return
    raise ValueError('Unknown task command')


def run_worker(output,rank,attempt):
    root=Path(output).resolve();folder=root/'workers';status=folder/f'status{rank}.json'
    current=dict(attempt=attempt,rank=rank,state='starting',heartbeat=time.time(),processed=0)
    mutex=threading.Lock();end=threading.Event()
    def update(value=None,**values):
        with mutex:
            current.update(value or {});current.update(values);current['heartbeat']=time.time();atomic_json(status,current)
    def heartbeat():
        while not end.wait(2):update()
    thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
    check=lambda:check_group(root,rank,attempt)
    registry=Path(tempfile.gettempdir())/'internvl-compact-processes'/f'{os.getpid()}.json'
    legacy_registry=Path(tempfile.gettempdir())/'internvl-analysis-processes'/f'worker-{os.getpid()}.json'
    try:
        with FileLock(str(folder/f'rank{rank}.lock'),timeout=0):
            import numpy as np
            import torch
            from transformers import AutoTokenizer
            from internvl_analysis.checkpoint import load_merged
            from .state import read_run
            from .preflight import numerical_preflight
            run=read_run(root,check_execution=True);execution=read_json(root/'execution.json')
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            check_model_manifest(execution,run)
            cache=open_projected(execution,run)
            update(stage='loading_model');model=load_merged(execution['merged_model_dir'],'cuda:0')
            tokenizer=AutoTokenizer.from_pretrained(execution['merged_model_dir'],trust_remote_code=True,use_fast=False,local_files_only=True)
            all_rows=read_jsonl(root/'inputs.jsonl');own,rows=worker_rows(run,all_rows,rank)
            check();update(stage='preflight')
            report=numerical_preflight(model,tokenizer,rows,cache,run['batch_size'],top_k=run['top_k'],tasks=run['tasks'],progress=lambda detail:update(detail=detail))
            atomic_json(folder/f'preflight{rank}.json',dict(attempt=attempt,report=report))
            update(stage='preflight_barrier')
            participants=read_json(folder/'active.json')['participants']
            while True:
                check()
                if all((folder/f'preflight{p}.json').exists() and read_json(folder/f'preflight{p}.json').get('attempt')==attempt for p in participants):break
                time.sleep(.25)
            update(state='idle',stage='idle');last=None
            while True:
                check();active=root/'commands'/'active.json'
                if active.exists():
                    command=read_json(active)
                    if command['attempt']==attempt and command['id']!=last:
                        from .state import read_run
                        revised=read_run(root,check_execution=True)
                        changed=requires_preflight(run,revised)
                        own,rows=worker_rows(revised,all_rows,rank)
                        run=revised
                        if changed:
                            update(state='running',stage='task_preflight',command=command['id'],processed=0,total=None)
                            report=numerical_preflight(model,tokenizer,rows,cache,run['batch_size'],top_k=run['top_k'],tasks=run['tasks'],progress=lambda detail:update(detail=detail))
                            ready=folder/f"preflight{rank}-{command['id']}.json"
                            atomic_json(ready,dict(attempt=attempt,command=command['id'],report=report))
                            update(stage='task_preflight_barrier')
                            while True:
                                check()
                                if all((folder/f"preflight{p}-{command['id']}.json").exists() and read_json(folder/f"preflight{p}-{command['id']}.json").get('attempt')==attempt for p in participants):break
                                time.sleep(.25)
                        task=command['task'];total=len(own)
                        initial=0
                        if task.startswith('causal_'):
                            from .measurement import causal_specs
                            from .state import load_record
                            specs=causal_specs([task.removeprefix('causal_')]);total=len(own)*len(specs)
                            initial=sum(load_record(root,run,sid,'condition_'+spec['key']) is not None for sid in own for spec in specs)
                        update(state='running',stage=task,command=command['id'],processed=initial,initial_processed=initial,started=time.time(),total=total,condition='',detail='')
                        def task_update(value=None,**values):
                            values=dict(value or {},**values)
                            if task.startswith('causal_') and 'processed' in values:values['processed']+=initial
                            update(values)
                        execute_command(root,run,rank,command,model,tokenizer,cache,task_update,check)
                        last=command['id'];update(state='idle',stage='idle',completed_command=last)
                time.sleep(.25)
    except InterruptedError:
        update(state='done',stage='stopped')
    except BaseException as error:
        update(state='failed',error=f'{type(error).__name__}: {error}');traceback.print_exc();raise
    finally:
        end.set();thread.join(timeout=3);registry.unlink(missing_ok=True);legacy_registry.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--rank',required=True,type=int);parser.add_argument('--attempt',required=True)
    args=parser.parse_args();run_worker(args.output,args.rank,args.attempt)


if __name__=='__main__':main()
