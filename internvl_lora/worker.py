"""One persistent language model; durable state advances at optimizer boundaries."""
import argparse
import itertools
import json
import os
from pathlib import Path
import random
import threading
import time
import traceback

import numpy as np
import torch
from filelock import FileLock
from internvl_benchmark.store import atomic_json,read_json,digest
from .checkpoint import latest_checkpoint,restore_checkpoint,save_checkpoint,save_best_adapter
from .training import optimizer_and_scheduler,train_window,validate


def execute_training(config,model,inputs,*,loader_fn=None,loss_fn=None,on_progress=None,adapter_loader=None):
    if loader_fn is None:
        from .data import make_loader
        loader_fn=make_loader
    if loss_fn is None:
        from .model import supervised_loss
        loss_fn=supervised_loss
    root=Path(config['output']); drive=Path(config['drive'])
    root.mkdir(parents=True,exist_ok=True); drive.mkdir(parents=True,exist_ok=True)
    train=inputs.split('train'); val=inputs.split('val')
    optimizer,scheduler=optimizer_and_scheduler(model,len(train))
    state=dict(epoch=0,cursor=0,step=0,best_loss=None)
    previous=latest_checkpoint(drive/'checkpoints',fingerprint=config['fingerprint'])
    if previous is not None:
        state=restore_checkpoint(previous,model,optimizer,scheduler,fingerprint=config['fingerprint'],adapter_loader=adapter_loader)
    profile=config['profile']; gas=profile['gradient_accumulation_steps']; micro=profile['microbatch']
    attempt_id=f'{time.time_ns()}-{os.getpid()}'
    local_attempt=root/'attempts'/attempt_id;local_attempt.mkdir(parents=True)
    durable_attempt=drive/'attempts'/attempt_id;durable_attempt.mkdir(parents=True)
    from .backend import inspect_environment
    provenance=dict(attempt=attempt_id,environment=inspect_environment(),profile=profile,backend=profile.get('backend'),
        fingerprint=config['fingerprint'],started_at=time.time(),resumed_from=str(previous) if previous else None,
        source_identity=config.get('source_identity',{}))
    probes=sorted(root.glob('preflight-*.json'))
    if probes:provenance['preflight']=read_json(probes[-1])
    atomic_json(durable_attempt/'environment.json',provenance)
    log_offsets={}
    if previous is not None and (root/'train.log').exists():log_offsets['train.log']=(root/'train.log').stat().st_size
    status={}; status_lock=threading.Lock(); stopped=threading.Event()
    def publish(**values):
        with status_lock:
            status.update(values,heartbeat=time.time(),pid=os.getpid())
            atomic_json(root/'status.json',status)
        if on_progress is not None:on_progress(dict(status))
    def heartbeat():
        while not stopped.wait(5):
            with status_lock:
                status['heartbeat']=time.time(); atomic_json(root/'status.json',status)
    thread=threading.Thread(target=heartbeat,daemon=True); thread.start()
    last_save=time.monotonic()
    def sync_attempt():
        # Upload immutable deltas at checkpoint boundaries, never Drive I/O per step.
        segment=durable_attempt/f'segment-{time.time_ns()}';segment.mkdir()
        files={};next_offsets=dict(log_offsets)
        for name in ('training.jsonl','validation.jsonl','train.log'):
            source=(root if name=='train.log' else local_attempt)/name
            if not source.exists():continue
            start=log_offsets.get(name,0);end=source.stat().st_size
            if end<start:raise ValueError('Attempt log was truncated')
            if end==start:continue
            with source.open('rb') as src,(segment/name).open('wb') as dst:
                src.seek(start);remaining=end-start
                while remaining:
                    block=src.read(min(4*1024*1024,remaining))
                    if not block:raise IOError('Attempt log changed during archive')
                    dst.write(block);remaining-=len(block)
                dst.flush();os.fsync(dst.fileno())
            files[name]=digest(segment/name);next_offsets[name]=end
        atomic_json(segment/'complete.json',dict(files=files,fingerprint=config['fingerprint'],
                    step=state['step'],epoch=state['epoch'],cursor=state['cursor'],status=dict(status)))
        log_offsets.update(next_offsets)
    def checkpoint():
        nonlocal last_save
        publish(stage='checkpointing')
        sync_attempt()
        save_checkpoint(model,optimizer,scheduler,root/'checkpoints',drive/'checkpoints',
                        state=dict(state),fingerprint=config['fingerprint'])
        last_save=time.monotonic()
    try:
        publish(stage='training',step=state['step'],epoch=state['epoch']+1,
                committed=state['epoch']*len(train)+state['cursor'])
        while state['epoch']<2:
            epoch=state['epoch']
            loader=loader_fn(train,config['cache_receipt'],micro,epoch=epoch,start=state['cursor'],shuffle=True)
            iterator=iter(loader)
            while True:
                batches=list(itertools.islice(iterator,gas))
                if not batches:break
                result=train_window(model,batches,optimizer,scheduler,loss_fn=loss_fn)
                consumed=sum(len(b['sample_ids']) for b in batches)
                state['cursor']+=consumed; state['step']+=1
                if state['cursor']>len(train):raise ValueError('Committed cursor exceeds training split')
                record=dict(step=state['step'],epoch=epoch+1,cursor=state['cursor'],
                            committed=epoch*len(train)+state['cursor'],lr=optimizer.param_groups[0]['lr'],**result)
                with (local_attempt/'training.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(dict(record,time=time.time()),allow_nan=False)+'\n')
                publish(stage='training',**record)
                del batches
                if (root/'stop.json').exists():
                    checkpoint(); publish(stage='stopped'); return dict(status)
                if time.monotonic()-last_save>=900:
                    checkpoint(); publish(stage='training')
            if state['cursor']!=len(train):raise ValueError('Training split coverage is incomplete')
            # Do not retain a prefetched training iterator while running full validation.
            del iterator,loader
            publish(stage='validation',validation_batch=0)
            from .runtime import default_eval_batch_size
            val_batch=config.get('eval_batch_size') or default_eval_batch_size(micro)
            val_loader=loader_fn(val,config['cache_receipt'],val_batch,epoch=epoch,shuffle=False)
            validation_loss=validate(model,val_loader,loss_fn=loss_fn,
                progress=lambda index,total:publish(stage='validation',validation_batch=index,validation_batches=total))
            del val_loader
            if state['best_loss'] is None or validation_loss<state['best_loss']:
                save_best_adapter(model,drive/'best',fingerprint=config['fingerprint'],
                                  epoch=epoch+1,validation_loss=validation_loss)
                state['best_loss']=validation_loss
            with (local_attempt/'validation.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(dict(epoch=epoch+1,step=state['step'],validation_loss=validation_loss))+'\n')
            state['epoch']+=1; state['cursor']=0
            checkpoint()
            publish(stage='training',epoch=state['epoch']+1,validation_loss=validation_loss,
                    best_loss=state['best_loss'],committed=state['epoch']*len(train))
            if (root/'stop.json').exists():publish(stage='stopped'); return dict(status)
        result=dict(stage='complete',step=state['step'],epochs=2,best_loss=state['best_loss'],fingerprint=config['fingerprint'])
        atomic_json(drive/'training_complete.json',result)
        publish(**result)
        return dict(status)
    except BaseException as exc:
        publish(stage='failed',error=repr(exc))
        raise
    finally:
        stopped.set();thread.join(timeout=6)
        sync_attempt()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('config');args=parser.parse_args()
    from .runtime import validate_run
    from .inputs import load_inputs
    from .backend import inspect_environment
    from .model import load_training_model,padded_preflight
    config=validate_run(read_json(args.config)); root=Path(config['output'])
    with FileLock(str(root/'training.lock'),timeout=0):
        try:
            random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError('Training requires a BF16-capable CUDA GPU')
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            atomic_json(root/'status.json',dict(stage='loading_model',step=0,heartbeat=time.time()))
            model=load_training_model(config['artifacts']['model_dir'],backend=config['profile']['backend'],
                checkpointing=config['profile']['checkpointing'])
            inputs=load_inputs(config['artifacts']['inputs_dir'])
            # Recheck current-GPU kernels with two distinct real lengths, including right padding.
            preflight=padded_preflight(model,inputs.split('train'),config['cache_receipt'])
            atomic_json(root/f'preflight-{time.time_ns()}.json',dict(environment=inspect_environment(),result=preflight))
            execute_training(config,model,inputs)
        except BaseException as exc:
            atomic_json(root/'status.json',dict(stage='failed',error=repr(exc),heartbeat=time.time()))
            traceback.print_exc();raise


if __name__=='__main__':main()
