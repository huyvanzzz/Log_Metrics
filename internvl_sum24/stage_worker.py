"""A model is loaded once per independent GPU stage, never per condition."""
import argparse
from pathlib import Path
import threading
import time
from filelock import FileLock
from internvl_benchmark.store import atomic_json,read_json,read_jsonl


def check_attempt(root,stage,rank,attempt):
    from .stages import pid_alive
    folder=Path(root)/'stages'/stage;schedule=read_json(folder/'active.json')
    if schedule['id']!=attempt:raise RuntimeError('Attempt superseded')
    abort=folder/'attempts'/attempt/'abort.json'
    if abort.exists():raise RuntimeError('Stage aborted: '+read_json(abort)['error'])
    for peer in schedule['participants']:
        if peer==rank:continue
        path=folder/f'status{peer}.json'
        if not path.exists():continue
        state=read_json(path)
        if state['attempt']!=attempt:raise RuntimeError('Peer status belongs to another attempt')
        if state['state']=='failed':raise RuntimeError(f'GPU{peer} failed: {state.get("error")}')
        if state['state']!='done':
            if time.time()-state['heartbeat']>180:raise RuntimeError(f'GPU{peer} heartbeat stale')
            record=folder/f'worker{peer}.json'
            if record.exists():
                peer_record=read_json(record)
                if peer_record.get('attempt')==attempt and not pid_alive(peer_record['pid']):raise RuntimeError(f'GPU{peer} exited abruptly')


def ready_barrier(root,stage,rank,attempt,run,schedule,check):
    folder=Path(root)/'stages'/stage/'attempts'/attempt
    atomic_json(folder/f'ready{rank}.json',dict(fingerprint=run['fingerprint']))
    started=time.monotonic()
    while True:
        check();ready=True
        for peer in schedule['participants']:
            path=folder/f'ready{peer}.json'
            if not path.exists():ready=False
            elif read_json(path)['fingerprint']!=run['fingerprint']:raise ValueError('Readiness identity mismatch')
        if ready:return
        if time.monotonic()-started>3600:raise RuntimeError('Preflight barrier timed out')
        time.sleep(1)


class BenchmarkProgress:
    """Translate physical batch offsets into monotonic committed rows after resume."""
    def __init__(self,emit,initial,total):
        self.emit=emit;self.initial=initial;self.total=total;self.new=0;self.offset=None

    def __call__(self,**values):
        if values.get('stage')=='benchmark' and 'batch_start' in values:
            if values['batch_start'] is not None:self.offset=values['processed']
            elif self.offset is not None:
                self.new+=values['processed']-self.offset;self.offset=None
        if 'processed' in values:values['processed']=min(self.total,self.initial+self.new)
        values['new_committed']=self.new
        self.emit(**values)


def execute_loaded(root,run,schedule,rank,attempt,model,tokenizer,cache,update,check,*,preflight_fn=None,benchmark_fn=None,probing_fn=None):
    import numpy as np
    from .stages import select_probe_rows,probe_rows,validate_selection
    from .state import benchmark_store
    from .stage_preflight import numerical_preflight
    from .benchmark import execute_benchmark
    from .stage_probing import execute_probing,pending_rows
    from internvl_analysis.storage import shard_indices
    preflight_fn=preflight_fn or numerical_preflight;benchmark_fn=benchmark_fn or execute_benchmark;probing_fn=probing_fn or execute_probing
    stage=schedule['stage'];tasks=tuple(schedule['tasks']);root=Path(root)
    if stage=='benchmark':
        validate_selection(root,run)
        rows=read_jsonl(root/'inputs.jsonl');name=('top_k','base')[rank]
        selection=np.load(root/'benchmark/top_k/selection.npy',mmap_mode='r',allow_pickle=False) if name=='top_k' else None
    else:
        rows=select_probe_rows(probe_rows(root),tasks);name='base';selection=None
    check();update(stage='preflight',processed=0)
    report=preflight_fn(model,tokenizer,rows,cache,selection,run['policy']['batch_size'],stage=stage,name=name,tasks=tasks,progress=lambda detail:update(detail=detail))
    folder=root/'stages'/stage/'attempts'/attempt;atomic_json(folder/f'preflight{rank}.json',report)
    update(stage='preflight_barrier');ready_barrier(root,stage,rank,attempt,run,schedule,check)
    if stage=='benchmark':
        store=benchmark_store(root,run,name)
        initial=sum(len(saved['rows']) for start in range(0,len(rows),run['policy']['batch_size']) if (saved:=store.load(start)) is not None)
    else:
        assigned=[rows[i] for i in shard_indices(len(rows),rank)];initial=len(assigned)-len(pending_rows(root,run,assigned,tasks))
    device=model.get_input_embeddings().weight.device
    if device.type=='cuda':
        import torch
        torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
    started=time.monotonic();update(stage=stage,production_started=time.time(),processed=initial,initial_processed=initial)
    if stage=='benchmark':
        benchmark_fn(root,run,name,rows,model,tokenizer,cache,attempt=attempt,check=check,progress=BenchmarkProgress(update,initial,len(rows)))
        if device.type=='cuda':torch.cuda.synchronize(device)
        timing_file=root/'benchmark'/name/'timing.json'
        timing=read_json(timing_file)
        if timing.get('attempt')==attempt:
            timing.update(seconds=time.monotonic()-started)
            atomic_json(timing_file,timing);atomic_json(root/'benchmark'/name/'attempts'/f'{attempt}.json',timing)
        count=len(rows)
    else:
        result=probing_fn(root,dict(run,attempt=attempt),rank,rows,model,tokenizer,cache,tasks=tasks,progress=update,check=check)
        count=result['processed'];atomic_json(folder/f'work_timing{rank}.json',dict(result,seconds=time.monotonic()-started,tasks=list(tasks)))
    update(state='done',stage='done',processed=count,production_ended=time.time(),batch_start=None)


def run_worker(path,stage,rank,attempt):
    from .stages import read_run
    root=Path(path);run=read_run(root,check_execution=True,stage=stage);folder=root/'stages'/stage
    schedule=read_json(folder/'attempts'/attempt/'schedule.json')
    if rank not in schedule['participants'] or schedule['fingerprint']!=run['fingerprint']:raise ValueError('Worker not scheduled')
    status=dict(attempt=attempt,state='loading',stage='loading_model',processed=0,heartbeat=time.time())
    with FileLock(str(folder/f'worker{rank}.lock'),timeout=0):
        stop=threading.Event();lock=threading.Lock()
        def update(**values):
            with lock:status.update(values,heartbeat=time.time());atomic_json(folder/f'status{rank}.json',status)
        def heartbeat():
            while not stop.wait(5):update()
        update();thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        try:
            import torch
            from transformers import AutoTokenizer
            from internvl_analysis.checkpoint import load_merged
            from internvl_benchmark.cache import CacheReader
            if not torch.cuda.is_available():raise RuntimeError('CUDA required')
            torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            execution=read_json(root/'execution.json');model=load_merged(execution['model_dir'],'cuda:0');model.eval().requires_grad_(False)
            if hasattr(model,'gradient_checkpointing_disable'):model.gradient_checkpointing_disable()
            tokenizer=AutoTokenizer.from_pretrained(execution['model_dir'],trust_remote_code=True,use_fast=False,local_files_only=True)
            cache=CacheReader(execution['cache_receipt'])
            execute_loaded(root,run,schedule,rank,attempt,model,tokenizer,cache,update,lambda:check_attempt(root,stage,rank,attempt))
        except BaseException as exc:
            update(state='failed',stage='failed',error=f'{type(exc).__name__}: {exc}');raise
        finally:
            stop.set();thread.join(timeout=6)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--stage',choices=('benchmark','probing'),required=True)
    parser.add_argument('--rank',type=int,choices=(0,1),required=True);parser.add_argument('--attempt',required=True)
    args=parser.parse_args();run_worker(args.output,args.stage,args.rank,args.attempt)
