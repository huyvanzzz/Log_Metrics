"""One model per GPU; finish every full-test config before the next."""
import argparse
import os
from pathlib import Path
import threading
import time
import numpy as np
from filelock import FileLock
from internvl_benchmark.store import atomic_json,read_json,read_jsonl,digest
from .config import config_name
from .data import read_selection
from .state import read_run,BatchStore


def check_attempt(root,rank,attempt):
    """Respect controller aborts and abrupt peer exits at every batch boundary."""
    root=Path(root);abort=root/'attempts'/attempt/'abort.json'
    if abort.exists():raise RuntimeError(f'Benchmark attempt aborted: {read_json(abort)["error"]}')
    from .runtime import pid_alive
    for peer in (0,1):
        if peer==rank:continue
        state_path=root/f'status{peer}.json';pid_path=root/f'worker{peer}.json'
        if not state_path.exists():continue
        state=read_json(state_path)
        if state.get('attempt')!=attempt:continue
        if state.get('state')=='failed':raise RuntimeError(f'GPU {peer} failed: {state.get("error")}')
        if state.get('state')!='done' and pid_path.exists():
            record=read_json(pid_path)
            if record.get('attempt')==attempt and not pid_alive(record['pid']):
                if read_json(state_path).get('state')!='done':raise RuntimeError(f'GPU {peer} exited abruptly; inspect its worker log')


def prefetch_batches(rows,cache,starts,batch_size):
    """One CPU reader and one future batch; staging transfer is owned by engine."""
    from concurrent.futures import ThreadPoolExecutor
    def read(start):
        features=[cache[r['feature_index']] for r in rows[start:start+batch_size]]
        if any(np.asarray(a).shape!=(6,256,2048) or np.asarray(a).dtype!=np.float16 or not np.isfinite(a).all() for a in features):raise ValueError('Invalid projected cache batch')
        return features
    starts=iter(starts)
    with ThreadPoolExecutor(max_workers=1) as pool:
        start=next(starts,None)
        if start is None:return
        future=pool.submit(read,start)
        while True:
            features=future.result();following=next(starts,None)
            if following is not None:future=pool.submit(read,following)
            yield start,features
            if following is None:break
            start=following


def execute_config(root,run,config,rows,model,tokenizer,cache,attempt,*,generate_fn=None,progress=lambda **k:None,check=lambda:None):
    from internvl_topk_benchmark.generation import generate_batch
    generate_fn=generate_fn or generate_batch
    root=Path(root);store=BatchStore(root,run,config);exp=run['experiment'];folder=store.folder
    layer=config['layer'];k=config['k'];name=config['name']
    resumed=any(store.load(i) is not None for i in range(0,len(rows),exp['batch_size']))
    remaining=sum(len(store.expected(i)) for i in range(0,len(rows),exp['batch_size']) if store.load(i) is None)
    new_processed=0
    import torch
    device=next(model.parameters()).device if model is not None else torch.device('cpu')
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    with FileLock(str(folder/'config.lock'),timeout=0):
        sync()
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
        started_config=time.monotonic()
        progress(remaining=remaining,new_processed=0,production_started_at=time.time(),stage='generation',config=name,layer=layer,k=k,resumed=resumed)
        selection=read_selection(folder,len(rows),k)
        pending=[i for i in range(0,len(rows),exp['batch_size']) if store.load(i) is None]
        for start,features in prefetch_batches(rows,cache,pending,exp['batch_size']):
            check();sync();started=time.monotonic()
            progress(layer=layer,processed=start,stage='generation',batch_start=time.time(),batch_offset=start)
            batch=[dict(r,selection=selection[i].tolist()) for i,r in enumerate(rows[start:start+exp['batch_size']],start)]
            generated=generate_fn(model,tokenizer,batch,features)
            if len(generated)!=len(batch):raise ValueError('Generation count differs')
            records=[dict(value,sample_id=r['sample_id'],eval_id=r['eval_id'],question=r['question'],reference=r['answer']) for r,value in zip(batch,generated)]
            # Receipt is the durable completion boundary. Batch duration excludes only its own final write.
            store.commit(start,records,dict(attempt=attempt,seconds=time.monotonic()-started))
            sync()
            atomic_json(folder/'attempts'/f'{attempt}-{start:06d}.json',dict(start=start,end=start+len(batch),seconds=time.monotonic()-started))
            new_processed+=len(batch)
            progress(layer=layer,processed=start+len(batch),new_processed=new_processed,stage='generation',batch_start=None)
            del features,batch,generated
        result=store.complete_rows()
        from internvl_benchmark.store import atomic_jsonl
        atomic_jsonl(folder/'predictions.jsonl',result)
        sync()
        peak=int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else 0
        atomic_json(root/'attempts'/attempt/f'timing_{name}.json',dict(config=name,name=name,layer=layer,k=k,new_processed=new_processed,seconds=time.monotonic()-started_config,resumed=resumed,peak_vram_bytes=peak))
        atomic_json(folder/'complete.json',dict(fingerprint=store.fingerprint,count=len(result),predictions_sha256=digest(folder/'predictions.jsonl')))
        progress(layer=layer,processed=len(rows),stage='config_done',peak_vram_bytes=peak)


def run_worker(root,rank,attempt):
    root=Path(root);run=read_run(root);request=read_json(root/'attempts'/attempt/'schedule.json')
    assigned=request['assignments'][str(rank)];status=dict(rank=rank,attempt=attempt,state='loading',stage='loading_model',processed=0,completed_configs=[],heartbeat=time.time(),pid=os.getpid())
    lock=FileLock(str(root/f'worker{rank}.lock'),timeout=0)
    with lock:
        stop=threading.Event();guard=threading.Lock()
        def update(**value):
            with guard:
                status.update(value,heartbeat=time.time());atomic_json(root/f'status{rank}.json',status)
        def heartbeat():
            while not stop.wait(5):update()
        update();thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        def check():
            check_attempt(root,rank,attempt)
        try:
            from .runtime import assert_execution
            assert_execution(run)
            import torch
            if not torch.cuda.is_available():raise RuntimeError('CUDA required')
            torch.cuda.set_device(0);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            from .artifacts import assert_execution_receipt
            execution=assert_execution_receipt(root,run)
            from internvl_benchmark.adapter import load_llm,build_adapter
            from internvl_benchmark.cache import CacheReader
            from transformers import AutoTokenizer
            model=load_llm(execution['model_dir'],'cuda:0');model.eval().requires_grad_(False)
            if hasattr(model,'gradient_checkpointing_disable'):model.gradient_checkpointing_disable()
            model=build_adapter(model)
            tokenizer=AutoTokenizer.from_pretrained(execution['model_dir'],trust_remote_code=True,use_fast=False,local_files_only=True)
            reader=CacheReader(execution['cache_receipt']);rows=read_jsonl(root/'inputs.jsonl')
            from .preflight import numerical_preflight
            def selection_loader(config):
                return read_selection(root/'configs'/config['name'],len(rows),config['k'])
            report=numerical_preflight(model,tokenizer,rows,reader,assigned,selection_loader,run['experiment']['batch_size'],progress=lambda detail:update(stage='preflight',detail=detail))
            atomic_json(root/'attempts'/attempt/f'preflight{rank}.json',report)
            update(state='ready',stage='preflight_passed')
            while not (root/'attempts'/attempt/'go.json').exists():
                check()
                if time.time()-request['created_at']>3600:raise RuntimeError('Preflight barrier timed out')
                time.sleep(1)
            update(state='running')
            from internvl_benchmark.store import identity
            env=dict(torch=torch.__version__,transformers=__import__('transformers').__version__,gpu=torch.cuda.get_device_name(),dtype='float16',backend='native-adapted-sdpa',schedule_fingerprint=identity(request))
            atomic_json(root/'attempts'/attempt/f'environment{rank}.json',env)
            for position,config in enumerate(assigned,1):
                check()
                with guard:
                    status.pop('remaining',None)
                update(config_position=run['experiment']['top_k_values'].index(config['k'])+1,config_total=len(run['experiment']['top_k_values']),pending_position=position,pending_total=len(assigned),config=config['name'],layer=config['layer'],k=config['k'],new_processed=0,processed=0,stage='config_prepare',remaining=None,production_started_at=None,batch_start=None)
                execute_config(root,run,config,rows,model,tokenizer,reader,attempt,check=check,progress=update)
                update(completed_configs=[*status['completed_configs'],config['name']])
            update(state='done',stage='done')
        except BaseException as exc:
            update(state='failed',stage='failed',error=f'{type(exc).__name__}: {exc}');raise
        finally:stop.set();thread.join(timeout=6)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--rank',type=int,required=True);p.add_argument('--attempt',required=True)
    a=p.parse_args();run_worker(a.output,a.rank,a.attempt)


if __name__=='__main__':main()
