"""Controller: validate once, persist relocatable state, schedule sequential configs."""
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
from filelock import FileLock
from internvl_benchmark.store import atomic_json,read_json,read_jsonl,digest,identity
from .config import COUNT,GENERATION,METHODS,validate_batch,config_name
from .state import initialize,read_run,BatchStore

from internvl_analysis.checkpoint import _PROCESSES


def execution_identity():
    root=Path(__file__).resolve().parents[1]
    files=[f'internvl_online_pruning/{n}.py' for n in ('config','artifacts','engine','selection','state','worker','preflight','runtime')]
    files+=['internvl_benchmark/adapter.py','internvl_analysis/parity.py','internvl_analysis/inputs.py','internvl_analysis/cache.py','internvl_analysis/checkpoint.py','internvl_benchmark/cache.py','internvl_benchmark/inputs.py','internvl_lora/inputs.py','internvl_lora/cache.py','internvl_compact_checks/artifacts.py']
    return dict(sources={n:digest(root/n) for n in files},versions={n:importlib.metadata.version(n) for n in ('torch','transformers','tokenizers','numpy','safetensors')})


def assert_execution(run):
    if run['experiment']['execution']!=execution_identity():raise ValueError('Inference code/library identity changed; choose a new OUTPUT')


def pid_alive(pid):
    if pid in _PROCESSES:return _PROCESSES[pid].poll() is None
    stat=Path(f'/proc/{pid}/stat')
    if stat.exists() and stat.read_text().rsplit(')',1)[1].split()[0]=='Z':return False
    try:os.kill(pid,0);return True
    except OSError:return False


def ensure_idle(root):
    root=Path(root)
    for path in root.glob('worker[01].json'):
        if pid_alive(read_json(path)['pid']):raise RuntimeError('Worker still running; reconnect with wait_workers, do not change schedule')
    from scripts.kaggle_source_setup import ensure_no_workers
    ensure_no_workers([root])


def _complete(root,run,method):
    store=BatchStore(root,run,method)
    if not (store.folder/'complete.json').exists():return False
    store.finalized_rows();return True


def _prepare_run(output,adapter_repo='',adapter_revision='',merged_model_input='',projected_cache_input='',base_input='',prepared_input='',batch_size=8,mode='auto',source_identity=None):
    batch=validate_batch(batch_size)
    if mode not in ('auto','measure','resume','report'):raise ValueError('Unknown RUN_MODE')
    root=Path(output).resolve();old=read_run(root) if (root/'run.json').exists() else None
    ensure_idle(root)
    if old and mode=='measure':raise FileExistsError('Run exists; use auto/resume or new OUTPUT')
    if not old and mode in ('resume','report'):raise FileNotFoundError('No run to resume')
    if old and mode!='report' and old['experiment']['batch_size']!=batch:raise ValueError('Batch size changed; choose new OUTPUT')
    if mode=='report' or (old and mode=='auto' and all(_complete(root,old,m) for m in METHODS)):
        if not all(_complete(root,old,m) for m in METHODS):raise ValueError('Both methods must complete before reporting')
        atomic_json(root/'requested.json',dict(methods=[m['name'] for m in METHODS],mode='report'));return root/'run.json'
    if old and old['experiment']['batch_size']!=batch:raise ValueError('Batch size changed; choose new OUTPUT')
    if old:assert_execution(old)
    from .artifacts import resolve_inputs
    root.mkdir(parents=True,exist_ok=True)
    rows,source,execution=resolve_inputs(root,adapter_repo=adapter_repo,adapter_revision=adapter_revision,merged_model_input=merged_model_input,projected_cache_input=projected_cache_input,base_input=base_input,prepared_input=prepared_input)
    exp=dict(count=COUNT,batch_size=batch,generation=GENERATION,methods=list(METHODS),source=source,mapping=identity(rows),execution=execution_identity(),policy='online-physical-prune-original-rope-fp16-natural-eos-v1')
    run=initialize(root,exp,rows,'resume' if old else 'measure')
    from .artifacts import signature
    execution['verified_files'][str(root/'inputs.jsonl')]=dict(sha256=digest(root/'inputs.jsonl'),signature=signature(root/'inputs.jsonl'))
    atomic_json(root/'execution.json',execution)
    run['execution_sha256']=digest(root/'execution.json')
    atomic_json(root/'run.json',run)
    atomic_json(root/'requested.json',dict(methods=[m['name'] for m in METHODS],mode='resume' if old else 'measure'))
    atomic_json(root/'provenance.json',dict(source_identity=source_identity or {},source=source))
    return root/'run.json'


def prepare_run(output,adapter_repo='',adapter_revision='',merged_model_input='',projected_cache_input='',base_input='',prepared_input='',batch_size=8,mode='auto',source_identity=None):
    root=Path(output).resolve();root.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(root)+'.controller-prepare.lock',timeout=0):
        return _prepare_run(output,adapter_repo,adapter_revision,merged_model_input,projected_cache_input,base_input,prepared_input,batch_size,mode,source_identity)


def launch_workers(path):
    root=Path(path).resolve().parent;run=read_run(root);layers=[m['name'] for m in METHODS]
    assert_execution(run)
    with FileLock(str(root/'launch.lock'),timeout=0):
        active=root/'active.json'
        if active.exists():
            old=read_json(active);records=[read_json(root/f'worker{r}.json') for r in [int(r) for r in old['assignments']] if (root/f'worker{r}.json').exists()]
            live=[r for r in records if r.get('attempt')==old['id'] and pid_alive(r['pid'])]
            if live:
                if old['layers']!=layers:raise RuntimeError('Cannot change a live schedule')
                return old
        ensure_idle(root)
        pending=[l for l in layers if not _complete(root,run,l)]
        if not pending:return dict(id=None,assignments={},layers=layers)
        if not (root/'execution.json').exists():raise ValueError('Prepare artifacts before launch')
        from .artifacts import assert_execution_receipt
        assert_execution_receipt(root,run)
        schedule=dict(id=uuid.uuid4().hex,created_at=time.time(),layers=layers,assignments={str(m['rank']):[m['name']] for m in METHODS if m['name'] in pending},fingerprint=run['fingerprint'])
        attempt=root/'attempts'/schedule['id'];atomic_json(attempt/'schedule.json',schedule);atomic_json(active,schedule)
        registry=Path(tempfile.gettempdir())/'internvl-analysis-processes';registry.mkdir(parents=True,exist_ok=True)
        launched=[]
        try:
            for rank in map(int,schedule['assignments']):
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),PYTHONUNBUFFERED='1')
                source=Path(__file__).resolve().parents[1]
                env['PYTHONPATH']=str(source)+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
                log=attempt/f'worker{rank}.log'
                atomic_json(root/f'status{rank}.json',dict(rank=rank,attempt=schedule['id'],state='launched',heartbeat=time.time(),processed=0,completed_layers=[]))
                with log.open('ab') as stream:
                    p=subprocess.Popen([sys.executable,'-m','internvl_online_pruning.worker','--output',str(root),'--rank',str(rank),'--attempt',schedule['id']],
                        cwd=str(source),env=env,stdout=stream,stderr=subprocess.STDOUT)
                _PROCESSES[p.pid]=p;launched.append(p)
                record=dict(pid=p.pid,rank=rank,attempt=schedule['id'],log=str(log),output=str(root))
                atomic_json(root/f'worker{rank}.json',record);atomic_json(registry/f'worker-{p.pid}.json',record)
        except BaseException:
            for p in launched:
                if p.poll() is None:
                    p.terminate()
                    try:p.wait(timeout=10)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
            raise
        return schedule


def wait_workers(path,poll_interval=1):
    from tqdm.auto import tqdm
    root=Path(path).resolve().parent;run=read_run(root)
    if not (root/'active.json').exists():return
    schedule=read_json(root/'active.json');ranks=list(map(int,schedule['assignments']))
    bars={r:tqdm(total=None,desc=f'GPU {r}',unit='question',bar_format='{desc}: {elapsed} [{postfix}]') for r in ranks}
    done_at=None;production_bars=set()
    try:
        while True:
            states=[]
            for rank in ranks:
                state=read_json(root/f'status{rank}.json');record=read_json(root/f'worker{rank}.json');states.append(state)
                if state.get('attempt')!=schedule['id']:raise RuntimeError('Stale worker attempt')
                if state.get('state')=='failed':raise RuntimeError(f'GPU {rank}: {state.get("error")}; log: {record["log"]}')
                if state.get('state')!='done' and not pid_alive(record['pid']):
                    state=read_json(root/f'status{rank}.json');states[-1]=state
                    if state.get('state')!='done':raise RuntimeError(f'GPU {rank} exited; see {record["log"]}')
                if state.get('state')!='done' and time.time()-state.get('heartbeat',0)>180:raise RuntimeError('Worker heartbeat stale')
                value=state.get('new_processed',0)
                if 'remaining' in state and rank not in production_bars:
                    bars[rank].reset(total=state['remaining']);production_bars.add(rank)
                    bars[rank].bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]'
                bars[rank].update(max(0,value-bars[rank].n));bars[rank].set_postfix(stage=state.get('stage'),method=state.get('method'),batch=run['experiment']['batch_size'],committed=state.get('processed',0),batch_age=round(time.time()-state['batch_start']) if state.get('batch_start') else None)
            if all(s.get('state') in ('ready','running','done') for s in states):
                gate=root/'attempts'/schedule['id']/'go.json'
                if not gate.exists():atomic_json(gate,dict(fingerprint=run['fingerprint']))
            if all(s.get('state')=='done' for s in states):
                if all(not pid_alive(read_json(root/f'worker{r}.json')['pid']) for r in ranks):return
                if done_at is None:done_at=time.time()
                if time.time()-done_at>30:raise RuntimeError('Workers reported done but did not exit')
            time.sleep(poll_interval)
    except Exception as exc:
        atomic_json(root/'attempts'/schedule['id']/'abort.json',dict(error=str(exc),fingerprint=run['fingerprint']));raise
    finally:
        for bar in bars.values():bar.close()

from .reporting import finalize_results,score_results,bundle_results
