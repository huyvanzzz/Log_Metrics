"""Source-locked LoRA runs and reconnectable notebook progress."""
import importlib.metadata
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from filelock import FileLock
from internvl_benchmark.store import atomic_json, digest, identity, read_json

_PROCESSES={}
RECIPE=dict(epochs=2,effective_batch=64,seed=42,rank=32,alpha=64,dropout=.05,
    learning_rate=4e-5,weight_decay=.01,betas=[.9,.999],epsilon=1e-8,warmup_ratio=.03,
    scheduler='cosine',clip=1.,precision='base_bf16_lora_fp32',
    loss='mean_microbatch_then_mean_actual_accumulation_window',validation='token_weighted_full_epoch')


def semantic_profile(profile):
    """Batch partition/checkpointing are fixed; a verified backend is per attempt."""
    micro=profile['microbatch'];gas=profile['gradient_accumulation_steps']
    if (type(micro) is not int or type(gas) is not int or micro not in (1,2,4,8,16,32,64)
            or micro*gas!=64 or type(profile['checkpointing']) is not bool):
        raise ValueError('Semantic profile must preserve effective batch 64 and boolean checkpointing')
    if profile.get('backend') not in ('flash_attention_2','sdpa'):
        raise ValueError('Execution profile requires a supported fused backend')
    return {key:profile[key] for key in ('microbatch','gradient_accumulation_steps','checkpointing')}


def approved_profile(report, approved):
    if approved is not True:
        raise ValueError('Inspect calibration report and explicitly approve the profile before full training')
    selected=report['selected']
    micro=selected['microbatch']; gas=selected['gradient_accumulation_steps']
    if (type(micro) is not int or type(gas) is not int or micro not in (1,2,4,8,16,32,64)
            or micro*gas!=64 or not selected.get('passed',True)):
        raise ValueError('Approved profile must preserve effective batch 64')
    return dict(microbatch=micro,gradient_accumulation_steps=gas,
                checkpointing=bool(selected['checkpointing']),backend=report['backend'])


def measurement_sources():
    root=Path(__file__).parent
    return {name:digest(root/name) for name in ('model.py','inputs.py','data.py','training.py',
                                             'checkpoint.py','worker.py','backend.py','runtime.py')}


def versions():
    result={}
    for name in ('torch','transformers','tokenizers','peft','numpy','safetensors'):
        try:result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result[name]=None
    return result


def default_eval_batch_size(fallback=16):
    """Use 64 on <70 GiB GPUs (e.g. A100 40GB) and 128 on >=70 GiB GPUs (A100 80GB / G4)."""
    import torch
    if not torch.cuda.is_available():
        return int(fallback)
    total_vram=torch.cuda.get_device_properties(0).total_memory
    return 128 if total_vram>=70*1024**3 else 64


def prepare_run(output, drive, artifacts, cache_receipt, profile, *, mode='auto', source_identity=None, eval_batch_size=None):
    if mode not in ('auto','measure','resume'):raise ValueError('Mode must be auto, measure or resume')
    if eval_batch_size is not None and (type(eval_batch_size) is not int or eval_batch_size<1):
        raise ValueError('eval_batch_size must be a positive integer or None')
    fixed_profile=semantic_profile(profile)
    root=Path(output).resolve(); durable=Path(drive).resolve()
    root.mkdir(parents=True,exist_ok=True); durable.mkdir(parents=True,exist_ok=True)
    measure=dict(recipe=RECIPE,profile=fixed_profile,inputs=artifacts['inputs_receipt']['fingerprint'],
        model=artifacts['model_identity'],cache=cache_receipt['manifest'],sources=measurement_sources(),versions=versions())
    fingerprint=identity(measure)
    config=dict(output=str(root),drive=str(durable),artifacts=artifacts,cache_receipt=cache_receipt,
        profile=profile,measurement=measure,fingerprint=fingerprint,source_identity=source_identity or {})
    if eval_batch_size is not None:config['eval_batch_size']=eval_batch_size
    path=root/'run.json'; durable_config=durable/'run.json'
    with FileLock(str(root/'prepare.lock')),FileLock(str(root/'launch.lock')):
        present=[p for p in (path,durable_config) if p.exists()]
        if mode=='measure' and present:raise FileExistsError('Run exists; use auto/resume or a new Drive run directory')
        if mode=='resume' and not present:raise FileNotFoundError('No existing run to resume')
        for previous in present:
            if read_json(previous)['fingerprint']!=fingerprint:
                raise ValueError('Resume training identity mismatch; existing run was preserved')
        pidfile=root/'train_worker.json'
        if (path.exists() and pidfile.exists() and pid_alive(read_json(pidfile).get('pid'))
                and read_json(path)['profile']!=profile):
            raise RuntimeError('Training worker is running; change execution backend only for a new attempt')
        # Identity is checked on Drive BEFORE any run or input file is overwritten.
        atomic_json(path,config)
        if not durable_config.exists():atomic_json(durable_config,config)
    return path


def validate_run(config):
    measure=config['measurement']
    if identity(measure)!=config['fingerprint'] or measure['sources']!=measurement_sources() or measure['versions']!=versions():
        raise ValueError('Training sources or library versions changed; refusing unsafe resume')
    if semantic_profile(config['profile'])!=measure['profile']:
        raise ValueError('Operational profile differs from the approved measurement')
    if config['artifacts']['model_identity']!=measure['model'] or config['cache_receipt']['manifest']!=measure['cache']:
        raise ValueError('Operational model/cache identity differs from the measurement')
    receipt=read_json(Path(config['artifacts']['inputs_dir'])/'receipt.json')
    if receipt['fingerprint']!=measure['inputs']:raise ValueError('Training inputs changed')
    return config


def pid_alive(pid):
    try:
        if int(pid) in _PROCESSES:return _PROCESSES[int(pid)].poll() is None
        stat=Path(f'/proc/{int(pid)}/stat')
        if stat.exists() and stat.read_text().rsplit(')',1)[-1].split()[0]=='Z':return False
        os.kill(int(pid),0); return True
    except (OSError,ValueError,TypeError):return False


def launch_training(config_path):
    config_path=Path(config_path).resolve(); config=validate_run(read_json(config_path))
    root=Path(config['output']); pidfile=root/'train_worker.json'
    with FileLock(str(root/'launch.lock')):
        # A preparing notebook may have updated execution settings while this call waited.
        config=validate_run(read_json(config_path))
        if pidfile.exists() and pid_alive(read_json(pidfile).get('pid')):
            record=read_json(pidfile)
            if record['fingerprint']!=config['fingerprint']:raise RuntimeError('Live worker identity differs')
            return record
        state=root/'status.json'
        if state.exists() and read_json(state).get('stage')=='complete':return read_json(state)
        (root/'stop.json').unlink(missing_ok=True)
        atomic_json(state,dict(stage='launching',heartbeat=time.time(),committed=0,step=0))
        log=root/'train.log'
        with log.open('ab') as stream:
            process=subprocess.Popen([sys.executable,'-m','internvl_lora.worker',str(config_path)],
                stdout=stream,stderr=subprocess.STDOUT,cwd=str(Path(__file__).resolve().parents[1]),
                env=dict(os.environ,PYTHONUNBUFFERED='1'))
        _PROCESSES[process.pid]=process
        record=dict(pid=process.pid,fingerprint=config['fingerprint'],log=str(log),launched_at=time.time())
        atomic_json(pidfile,record)
        return record


def request_stop(config_path):
    config=read_json(config_path)
    atomic_json(Path(config['output'])/'stop.json',dict(action='checkpoint_and_stop',requested_at=time.time()))


def wait_training(config_path,poll_interval=1):
    from tqdm.auto import tqdm
    config=read_json(config_path); root=Path(config['output'])
    total=math.ceil(config['artifacts']['inputs_receipt']['counts']['train']/64)*2
    bar=tqdm(total=total,desc='LoRA optimizer steps',unit='step',position=0)
    validation_bar=None;validation_key=None
    try:
        while True:
            state=read_json(root/'status.json') if (root/'status.json').exists() else {}
            bar.update(max(0,state.get('step',0)-bar.n))
            bar.set_postfix({k:state[k] for k in ('stage','epoch','loss','lr','committed','validation_batch') if k in state})
            if state.get('stage')=='validation' and state.get('validation_batches',0)>0:
                key=(state.get('epoch'),state['validation_batches'])
                if validation_bar is None or key!=validation_key:
                    if validation_bar is not None:validation_bar.close()
                    validation_bar=tqdm(total=state['validation_batches'],
                        desc=f"Validation epoch {state.get('epoch','?')}",unit='batch',position=1,leave=False)
                    validation_key=key
                validation_bar.update(max(0,state.get('validation_batch',0)-validation_bar.n))
            elif validation_bar is not None:
                validation_bar.close();validation_bar=None;validation_key=None
            if state.get('stage')=='failed':raise RuntimeError(f"Training failed: {state.get('error')}; log: {root/'train.log'}")
            if state.get('stage') in ('complete','stopped'):
                return state
            pidfile=root/'train_worker.json'
            if pidfile.exists() and time.time()-read_json(pidfile)['launched_at']>5 and not pid_alive(read_json(pidfile)['pid']):
                raise RuntimeError(f"Training worker exited; read {root/'train.log'}")
            time.sleep(poll_interval)
    finally:
        if validation_bar is not None:validation_bar.close()
        bar.close()
