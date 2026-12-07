"""Two fixed GPU shards, immutable run identity, and notebook reconnect support."""
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from filelock import FileLock
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,digest,identity
from .config import COUNTS,LAYERS,VISUAL_TOKENS,POLICY,SCHEMA,BATCH_SIZE,TOP_K,validate_batch_size,validate_top_k
from .storage import shard_indices

_PROCESSES={}


def sources():
    root=Path(__file__).parent
    names=('config.py','inputs.py','cache.py','collector.py','measurement.py','localization.py','checkpoint.py','merge_worker.py','parity.py','preflight.py','worker.py','storage.py','runtime.py')
    result={n:digest(root/n) for n in names}
    # Shared fusion/SDPA code is part of the measurement, even though no old
    # benchmark configuration, quota or preflight is imported.
    result['internvl_benchmark/adapter.py']=digest(root.parent/'internvl_benchmark'/'adapter.py')
    return result


def versions():
    return {n:importlib.metadata.version(n) for n in ('torch','transformers','tokenizers','numpy','peft','safetensors')}


def read_run(path,*,check_execution=True):
    config=read_json(path)
    if identity(config['measurement'])!=config['fingerprint']:raise ValueError('Run fingerprint mismatch')
    validate_batch_size(config['batch_size'])
    policy=config['measurement'].get('policy')
    if policy is not None:
        validate_top_k(policy['k'])
        validate_top_k(config.get('top_k',policy['k']))
        if config.get('top_k',policy['k'])!=policy['k']:
            raise ValueError('Run top_k differs from fingerprinted measurement policy')
    if policy is not None and (config['kind']!=policy['kind'] or config['layers']!=policy['layers']
            or config['batch_size']!=policy['batch_size'] or config['count']!=COUNTS[config['kind']]
            or config['visual_tokens']!=VISUAL_TOKENS or config['shards']!=2):
        raise ValueError('Run execution fields differ from fingerprinted measurement policy')
    if digest(config['inputs_file'])!=config['inputs_sha256']:raise ValueError('Input mapping checksum mismatch')
    if check_execution and (config['measurement']['sources']!=sources() or config['measurement']['versions']!=versions()):
        raise ValueError('Resume measurement code/library identity mismatch; choose a new output')
    return config


def publish_run(config,rows,mode='auto'):
    root=Path(config['output']);root.mkdir(parents=True,exist_ok=True)
    path=root/'run.json';inputs=root/'inputs.jsonl'
    with FileLock(str(root/'prepare.lock')):
        if path.exists():
            if mode=='measure':raise FileExistsError('Run already exists; use resume or a new output')
            previous=read_json(path)
            if previous['fingerprint']!=config['fingerprint']:raise ValueError('Resume measurement identity mismatch')
            if inputs.exists() and rows and read_jsonl(inputs)!=rows:raise ValueError('Resume input mapping identity mismatch')
            return path
        if mode=='resume':raise FileNotFoundError('No run to resume')
        if inputs.exists() and read_jsonl(inputs)!=rows:raise ValueError('Orphan input mapping differs; choose a new output')
        atomic_jsonl(inputs,rows)
        if 'inputs_sha256' in config and config['inputs_sha256']!=digest(inputs):raise ValueError('Prepared input checksum mismatch')
        atomic_json(path,config)
    return path


def resolve_mode(output,mode='auto',*,top_k=None):
    if mode not in ('auto','measure','resume','plot'):raise ValueError('Unknown run mode')
    root=Path(output)
    if top_k is not None:
        validate_top_k(top_k)
        if (root/'run.json').exists():
            old=read_json(root/'run.json')
            old_k=old.get('top_k',old.get('measurement',{}).get('policy',{}).get('k',32))
            if old_k!=top_k:raise ValueError('Existing run top_k differs; choose a new OUTPUT directory')
    if mode=='auto':return 'plot' if (root/'complete.json').exists() else ('resume' if (root/'run.json').exists() else 'measure')
    if mode=='plot' and not (root/'complete.json').exists():raise ValueError('Plot requires completed results; finalize a completed measurement first')
    return mode


def find_cache(path=''):
    from .cache import candidate_manifest
    if path:
        root=Path(path)
        if not (root/'manifest.json').is_file():raise ValueError('PROJECTED_CACHE_INPUT must be a complete cache directory, not ZIP')
        return root
    roots=[Path('/kaggle/input'),Path('/kaggle/working'),Path('/kaggle/tmp')]
    found=[]
    for root in roots:
        if not root.exists():continue
        for file in root.rglob('manifest.json'):
            try:value=read_json(file)
            except (OSError,ValueError):continue
            if candidate_manifest(value):
                found.append(file.parent.resolve())
    found=sorted(set(found))
    if len(found)!=1:raise ValueError(f'Found {len(found)} complete projected caches (test-only/all-splits); set PROJECTED_CACHE_INPUT explicitly. No cache is downloaded or built.')
    return found[0]


def prepare_run(kind,output,*,adapter_repo='',adapter_revision='',projected_cache_input='',base_input='',prepared_input='',
                mode='auto',source_identity=None,batch_size=BATCH_SIZE,top_k=TOP_K):
    batch_size=validate_batch_size(batch_size)
    top_k=validate_top_k(top_k)
    if kind not in COUNTS:raise ValueError('Unknown measurement')
    root=Path(output).resolve();resolved=resolve_mode(root,mode,top_k=top_k)
    if resolved=='plot':return root/'run.json'
    if not adapter_repo or not adapter_revision:
        raise ValueError('Set ADAPTER_REPO and ADAPTER_REVISION in Cell 2 before downloading any artifacts')
    if (root/'run.json').exists():
        old=read_run(root/'run.json')  # Fail before changing existing receipt/inputs.
        if old['batch_size']!=batch_size:raise ValueError('Resume batch size differs; choose a new OUTPUT directory')
        if old.get('top_k',old.get('measurement',{}).get('policy',{}).get('k',32))!=top_k:raise ValueError('Resume top_k differs; choose a new OUTPUT directory')
        if old['kind']!=kind:raise ValueError('Existing run kind differs')
    from scripts.kaggle_source_setup import ensure_no_workers
    ensure_no_workers([root])
    from internvl_benchmark.artifacts import resolve_artifacts
    from .cache import validate_analysis_cache,cache_identity
    from .checkpoint import prepare_model,resolve_adapter
    from .inputs import prepare_test_inputs,select_rows,filtered_data
    cache_directory=find_cache(projected_cache_input)
    adapter=resolve_adapter(adapter_repo,adapter_revision)
    artifacts=resolve_artifacts(root/'sources',checkpoint=base_input,prepared_input=prepared_input)
    cache=validate_analysis_cache(cache_directory,model_identity=artifacts['model_identity'])
    merged_dir=root.parent/'shared_models'/identity(dict(base=artifacts['model_identity'],adapter=adapter['hashes'],commit=adapter['revision']))
    merged=prepare_model(artifacts['model_dir'],adapter_repo,adapter['revision'],merged_dir,adapter_input=adapter['path'])
    artifacts.update(merged=merged,adapter_dir=adapter['path'])
    all_rows=prepare_test_inputs(artifacts,cache)
    filtered=None
    if kind=='probing':
        rows,filtered=filtered_data(Path(__file__).resolve().parents[1]/'data'/'drivelm_attention_v1',all_rows)
    else:rows=select_rows(all_rows,kind)
    if len(rows)!=COUNTS[kind]:raise ValueError('Measurement sample count mismatch')
    policy=dict(POLICY,kind=kind,batch_size=batch_size,k=top_k)
    measurement=dict(schema=SCHEMA,policy=policy,model=merged['identity'],merged_files=merged['files'],
        cache=cache_identity(cache),prepared=artifacts['test_sha256'],mapping=identity(rows),filtered=filtered,
        sources=sources(),versions=versions())
    # Build the exact bytes used by atomic_jsonl without touching an old mapping.
    encoded=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n' for r in rows).encode()
    import hashlib
    config=dict(kind=kind,output=str(root),count=len(rows),layers=list(LAYERS),visual_tokens=VISUAL_TOKENS,shards=2,batch_size=batch_size,top_k=top_k,
        measurement=measurement,fingerprint=identity(measurement),inputs_file=str(root/'inputs.jsonl'),
        inputs_sha256=hashlib.sha256(encoded).hexdigest(),artifacts=artifacts,cache_receipt=cache,
        source_provenance=source_identity or {},prepared_at=time.time())
    return publish_run(config,rows,mode=resolved)


def pid_alive(pid):
    if not isinstance(pid,int) or pid<=0:return False
    if pid in _PROCESSES:return _PROCESSES[pid].poll() is None
    stat=Path(f'/proc/{pid}/stat')
    if stat.exists() and stat.read_text().split(') ',1)[1].startswith('Z'):return False
    try:os.kill(pid,0);return True
    except OSError:return False


def launch_workers(path):
    config=read_run(path);root=Path(config['output'])
    if (root/'complete.json').exists():return []
    with FileLock(str(root/'launch.lock')):
        records=[read_json(root/f'worker{rank}.json') if (root/f'worker{rank}.json').exists() else {} for rank in range(2)]
        live=[pid_alive(r.get('pid')) for r in records]
        if all(live):
            if any(r.get('fingerprint')!=config['fingerprint'] for r in records):raise ValueError('Live worker identity mismatch')
            return records
        if any(live):raise RuntimeError('A shard is still running; wait or stop it before relaunching both')
        from scripts.kaggle_source_setup import ensure_no_workers
        ensure_no_workers([root])
        (root/'go.json').unlink(missing_ok=True)
        for rank in range(2):(root/f'status{rank}.json').unlink(missing_ok=True)
        result=[]
        try:
            for rank in range(2):
                log=root/f'worker{rank}.log';env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),PYTHONUNBUFFERED='1')
                with log.open('ab') as stream:
                    process=subprocess.Popen([sys.executable,'-m','internvl_analysis.worker','--config',str(Path(path).resolve()),'--rank',str(rank)],
                        cwd=str(Path(__file__).resolve().parents[1]),env=env,stdout=stream,stderr=subprocess.STDOUT)
                _PROCESSES[process.pid]=process
                record=dict(pid=process.pid,rank=rank,fingerprint=config['fingerprint'],log=str(log),launched_at=time.time())
                atomic_json(root/f'worker{rank}.json',record);result.append(record)
                atomic_json(Path(tempfile.gettempdir())/'internvl-analysis-processes'/f'worker-{process.pid}.json',record)
        except BaseException:
            for record in result:
                process=_PROCESSES[record['pid']]
                if process.poll() is None:process.terminate()
            raise
        return result


def wait_workers(path,poll_interval=1):
    from tqdm.auto import tqdm
    config=read_run(path);root=Path(config['output']);bars=[]
    units=1 if config['kind']=='prompt' else (2 if config['kind']=='generated' else 28)
    totals=[math.ceil(len(shard_indices(config['count'],r))/config['batch_size'])*units for r in range(2)]
    try:
        bars=[tqdm(total=n,desc=f'GPU {r}',unit='batch-stage',position=r) for r,n in enumerate(totals)]
        total=tqdm(total=sum(totals),desc='All committed work',unit='batch-stage',position=2);bars.append(total)
        while True:
            states=[read_json(root/f'status{r}.json') if (root/f'status{r}.json').exists() else {} for r in range(2)]
            for rank,state in enumerate(states):
                if state.get('state')=='failed':raise RuntimeError(f"GPU {rank}: {state.get('error')}; log: {root/f'worker{rank}.log'}")
                pidfile=root/f'worker{rank}.json'
                if state.get('state')!='done' and pidfile.exists():
                    record=read_json(pidfile)
                    if time.time()-record['launched_at']>10 and not pid_alive(record['pid']):raise RuntimeError(f'GPU {rank} exited without completion; log {record["log"]}')
                if state and state.get('state') not in ('done','failed') and time.time()-state.get('heartbeat',time.time())>180:
                    raise RuntimeError(f'GPU {rank} heartbeat stale; inspect worker log before relaunch')
                work=state.get('work',0);bars[rank].update(max(0,work-bars[rank].n))
                bars[rank].set_postfix(stage=state.get('stage','starting'),samples=state.get('processed',0))
            total.update(max(0,sum(b.n for b in bars[:2])-total.n))
            if all(s.get('state') in ('ready','running','done') for s in states) and not (root/'go.json').exists():
                atomic_json(root/'go.json',dict(fingerprint=config['fingerprint']))
            if all(s.get('state')=='done' for s in states):return
            time.sleep(poll_interval)
    finally:
        for bar in bars:bar.close()
