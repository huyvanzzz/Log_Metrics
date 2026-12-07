"""Notebook entry points; network/vision work is skipped for completed reports."""
import os
from pathlib import Path
import subprocess
import sys
import time

from filelock import FileLock
from tqdm.auto import tqdm

from .config import TOP_K, validate_top_k, validate_run_policy
from .store import atomic_json, digest, read_json, read_jsonl

_CACHE_PROCESSES={}


def resolve_mode(output,requested='auto',*,top_k=TOP_K):
    validate_top_k(top_k)
    if requested not in ('auto','measure','resume','report'):
        raise ValueError('RUN_MODE must be auto / measure / resume / report')
    root=Path(output);run=root/'run.json'
    if requested=='measure' and run.exists():raise FileExistsError('Run exists; use resume/auto or a new OUTPUT')
    if requested in ('resume','report') and not run.exists():raise FileNotFoundError(run)
    if run.exists():validate_run_policy(read_json(run),top_k)
    if requested=='auto':
        if not run.exists():return 'measure'
        manifest=root/'results_manifest.json'
        if manifest.exists() and read_json(manifest).get('complete'):
            if read_json(manifest)['fingerprint']!=read_json(run)['fingerprint']:
                raise ValueError('Results manifest fingerprint mismatch')
            return 'report'
        config=read_json(run)
        if 'artifacts' in config and 'inputs_file' in config['artifacts']:
            from .runtime import committed_batches,batch_plan
            rows=read_jsonl(config['artifacts']['inputs_file'])
            if all(len(committed_batches(config,rank,name,rows))==len(batch_plan(config,rank,rows))
                   for rank in range(2) for name in config['configs']):
                return 'report'
        return 'resume'
    return requested


def prepare_artifacts(output,*,mode='auto',checkpoint='',prepared_input='',image_input='',top_k=TOP_K):
    selected=resolve_mode(output,mode,top_k=top_k)
    if selected=='report':return None
    assert_hardware()
    from .artifacts import resolve_artifacts
    from .inputs import prepare_inputs
    from .config import FRAME_COUNT,CAMERA_KEYS
    from .scoring import metric_preflight,_identity
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    started=time.time()
    with FileLock(str(root/'prepare_inputs.lock'),timeout=0):
        artifacts=resolve_artifacts(root,checkpoint=checkpoint,prepared_input=prepared_input,image_input=image_input)
        target=root/'prepared_inputs.jsonl'
        receipt=prepare_inputs(artifacts['prepared_file'],artifacts['model_dir'],target,top_k=top_k)
        if receipt['frame_count']!=FRAME_COUNT:raise ValueError('Expected 189 six-camera test groups')
        rows=read_jsonl(target)
        if len({p for r in rows for p in r['camera_paths'].values()})!=1134:
            raise ValueError('Expected exactly 1134 distinct test images')
        artifacts['inputs_file']=str(target.resolve())
        artifacts['inputs_identity']=receipt
        # A tiny scorer fixture catches missing Java/packages before spending GPU time.
        scorer_path=root/'scorer_preflight.json'
        scorer=read_json(scorer_path) if scorer_path.exists() else {}
        scorer_spec=_identity()
        if not scorer.get('ok') or any(scorer.get(k)!=v for k,v in scorer_spec.items()):
            scorer=metric_preflight()
            atomic_json(scorer_path,scorer)
        else:
            print('Compatible scorer preflight reused.',flush=True)
        atomic_json(root/'artifacts.json',artifacts)
        stamp=dict(started_at=started,finished_at=time.time(),elapsed_seconds=time.time()-started)
        atomic_json(root/'setup_timing.json',dict(artifact_input_preparation=stamp))
        return artifacts


def ensure_cache(output,artifacts,*,projected_input='',download_workers=8):
    """Download on CPU with live tqdm, then run vision in a disposable process."""
    from .cache import validate_cache, frame_key, _resolve_images
    from .runtime import pid_alive
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    cache=Path(projected_input).resolve() if projected_input else (root/'projected_cache').resolve()
    rows=read_jsonl(artifacts['inputs_file'])
    frames=list({frame_key(r['camera_paths']):r['camera_paths'] for r in rows}.values())
    if (cache/'manifest.json').exists():
        before=time.perf_counter()
        receipt=validate_cache(cache,model_identity=artifacts['model_identity'],frame_paths=frames)
        timing=read_json(root/'setup_timing.json') if (root/'setup_timing.json').exists() else {}
        timing['cache_validation_seconds']=time.perf_counter()-before
        atomic_json(root/'setup_timing.json',timing)
        return receipt
    if projected_input:
        raise ValueError('PROJECTED_CACHE_INPUT must name a complete compatible cache; leave blank to build')
    config=root/'cache_build.json';pidfile=root/'cache_worker.json'
    with FileLock(str(root/'cache_launch.lock'),timeout=0):
        previous=read_json(pidfile) if pidfile.exists() else {}
        running=previous and pid_alive(previous.get('pid'))
        if not running:
            before=time.time()
            image_root=artifacts.get('image_input') or str(root/'test_images')
            # This is the sole image download pass; the child finds these local files.
            _resolve_images(frames,artifacts.get('image_input',''),image_root,download_workers=download_workers)
            atomic_json(config,dict(model_dir=artifacts['model_dir'],prepared_file=artifacts['prepared_file'],
                image_input=image_root,output_cache=str(cache),model_identity=artifacts['model_identity']))
            env=dict(os.environ,PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0')
            log=root/'cache_worker.log'
            with log.open('ab') as stream:
                process=subprocess.Popen([sys.executable,'-m','internvl_benchmark.cache','--config',str(config)],
                    stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=str(Path(__file__).resolve().parents[1]))
            _CACHE_PROCESSES[process.pid]=process
            from .runtime import _PROCESSES
            _PROCESSES[process.pid]=process
            previous=dict(pid=process.pid,started_at=before,log=str(log))
            atomic_json(pidfile,previous)
    with tqdm(total=len(frames),desc='Build projected cache',unit='frame') as bar:
        while pid_alive(previous['pid']):
            status=cache/'status.json'
            value=read_json(status) if status.exists() else {}
            bar.update(max(0,value.get('completed',0)-bar.n))
            bar.set_postfix(stage=value.get('stage','load vision/projector'))
            time.sleep(1)
        status=cache/'status.json'
        value=read_json(status) if status.exists() else {}
        bar.update(max(0,value.get('completed',0)-bar.n))
    if not (cache/'manifest.json').exists():
        tail=Path(previous['log']).read_text(encoding='utf-8',errors='replace')[-5000:]
        raise RuntimeError(f'Cache worker failed. Log: {previous["log"]}\n{tail}')
    before=time.perf_counter()
    receipt=validate_cache(cache,model_identity=artifacts['model_identity'],frame_paths=frames)
    atomic_json(root/'cache_receipt.json',receipt)
    timing=read_json(root/'setup_timing.json') if (root/'setup_timing.json').exists() else {}
    timing['download_and_cache']=dict(started_at=previous['started_at'],finished_at=time.time(),
                                    elapsed_seconds=time.time()-previous['started_at'])
    timing['cache_validation_seconds']=time.perf_counter()-before
    atomic_json(root/'setup_timing.json',timing)
    return receipt


def assert_hardware():
    import torch
    if torch.cuda.device_count()!=2:
        raise RuntimeError('Enable Kaggle GPU T4 x2; benchmark requires exactly two visible CUDA GPUs')
    if any('T4' not in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError('This fixed timing protocol requires T4 x2')


def start_benchmark(output,artifacts,cache_receipt,*,mode='auto',source_commit=None,source_sha256=None,top_k=TOP_K):
    validate_top_k(top_k)
    from .runtime import prepare_run,launch_workers
    assert_hardware()
    root=Path(output)
    path=prepare_run(root,artifacts,cache_receipt,mode=mode,source_commit=source_commit,source_sha256=source_sha256,top_k=top_k)
    workflow=root/'workflow_timing.json'
    if not workflow.exists():
        setup=read_json(root/'setup_timing.json') if (root/'setup_timing.json').exists() else {}
        atomic_json(workflow,dict(benchmark_launch_at=time.time(),
             artifact_preparation_seconds=setup.get('artifact_input_preparation',{}).get('elapsed_seconds'),
             excludes='image download/cache construction, ZIP; detailed config timing excludes preflight/warmup'))
    launch_workers(path)
    return path
