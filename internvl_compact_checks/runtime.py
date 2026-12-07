"""Persistent task controller; waiting never owns or cancels GPU processes."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
from filelock import FileLock
from internvl_benchmark.store import atomic_json,read_json

_PROCESSES={}


def root_path(path):
    path=Path(path).resolve()
    return path.parent if path.name=='run.json' else path


def pid_alive(pid):
    if not isinstance(pid,int) or isinstance(pid,bool) or pid<=0:return False
    if pid in _PROCESSES:return _PROCESSES[pid].poll() is None
    stat=Path(f'/proc/{pid}/stat')
    if stat.exists() and stat.read_text().rsplit(')',1)[1].split()[0]=='Z':return False
    try:os.kill(pid,0);return True
    except (OSError,OverflowError):return False


def validate_status(state,record,*,now=None,is_alive=pid_alive):
    if state.get('attempt')!=record.get('attempt'):raise RuntimeError('Worker attempt differs; reconnect after launch')
    if state.get('state')=='failed':raise RuntimeError('GPU worker failed: '+state.get('error','unknown failure'))
    if state.get('state')=='done':return
    if not is_alive(record.get('pid')):raise RuntimeError('GPU worker exited; inspect worker log')
    if (time.time() if now is None else now)-state.get('heartbeat',0)>180:raise RuntimeError('GPU worker heartbeat stale; inspect worker log')


def publish_command(root,attempt,task):
    root=root_path(root);folder=root/'commands';folder.mkdir(exist_ok=True,parents=True)
    with FileLock(str(root/'task.lock')):
        active=folder/'active.json'
        if active.exists():
            old=read_json(active)
            if old['attempt']==attempt and not (folder/f"{old['id']}.complete.json").exists():
                if old['task']==task:return old
                raise RuntimeError('Another GPU task is already running; wait first')
        command=dict(id=uuid.uuid4().hex,attempt=attempt,task=task,created=time.time())
        atomic_json(active,command)
        return command


def resolve_mode(output,mode='auto',*,tasks=None,top_k=64,batch_size=8):
    from .config import validate_options
    from .state import read_run,task_complete
    _,_,selected_tasks=validate_options(top_k,batch_size,tasks)
    if tasks is not None:tasks=selected_tasks
    if mode not in ('auto','measure','resume','report'):raise ValueError('Unknown run mode')
    root=root_path(output);exists=(root/'run.json').exists()
    if mode=='report' and not (root_path(output)/'run.json').exists():raise FileNotFoundError('No run to report')
    if not exists:
        if mode=='resume':raise FileNotFoundError('No run to resume')
        return 'measure'
    if mode=='measure':raise FileExistsError('OUTPUT already contains a run')
    run=read_run(root,check_execution=False)
    if run['top_k']!=top_k or run['batch_size']!=batch_size:raise ValueError('K/batch changed; choose new OUTPUT')
    selected=tasks or run['tasks']
    if mode=='report':return 'report'
    return 'report' if mode=='auto' and set(selected)<=set(run['tasks']) and all(task_complete(root,run,t) for t in selected) else 'resume'


def prepare_run(output,*,adapter_repo='',adapter_revision='',merged_model_input='',projected_cache_input='',base_input='',prepared_input='',top_k=64,batch_size=8,tasks=None,mode='auto',source_identity=None):
    from .artifacts import prepare_run_impl
    return prepare_run_impl(output,adapter_repo=adapter_repo,adapter_revision=adapter_revision,merged_model_input=merged_model_input,projected_cache_input=projected_cache_input,base_input=base_input,prepared_input=prepared_input,top_k=top_k,batch_size=batch_size,tasks=tasks,mode=mode,source_identity=source_identity)


def _schedule(root):return read_json(root/'workers'/'active.json')


def _states(root):
    schedule=_schedule(root);states=[]
    for rank in schedule['participants']:
        record=read_json(root/'workers'/f'worker{rank}.json')
        state=read_json(root/'workers'/f'status{rank}.json')
        try:validate_status(state,record)
        except RuntimeError as error:raise RuntimeError(f'GPU {rank}: {error}; log: {record["log"]}') from error
        states.append(state)
    return states


def register_worker(record):
    """Register in both new runtime and existing source guards, including idle workers."""
    paths=(Path(tempfile.gettempdir())/'internvl-compact-processes'/f"{record['pid']}.json",
           Path(tempfile.gettempdir())/'internvl-analysis-processes'/f"worker-{record['pid']}.json")
    for path in paths:atomic_json(path,dict(record,stage='compact'))
    return paths


def start_workers(path):
    from .state import read_run
    root=root_path(path);run=read_run(root,check_execution=True)
    folder=root/'workers';folder.mkdir(parents=True,exist_ok=True)
    with FileLock(str(root/'launch.lock')):
        if (folder/'active.json').exists():
            schedule=_schedule(root)
            alive=[r for r in schedule['participants'] if (folder/f'worker{r}.json').exists() and pid_alive(read_json(folder/f'worker{r}.json')['pid'])]
            if alive:
                if len(alive)!=len(schedule['participants']):raise RuntimeError('Partial worker group alive; stop workers before relaunch')
                _states(root);return path
        from scripts.kaggle_source_setup import ensure_no_workers
        ensure_no_workers([root])
        attempt=uuid.uuid4().hex
        participants=sorted({int(b['rank']) for b in run['batches']})
        if not participants:raise ValueError('No scheduled GPU batches')
        atomic_json(folder/'active.json',dict(attempt=attempt,participants=participants))
        registry=Path(tempfile.gettempdir())/'internvl-compact-processes';registry.mkdir(exist_ok=True)
        source=Path(__file__).resolve().parents[1]
        try:
            for rank in participants:
                log=folder/f'worker{rank}.log'
                atomic_json(folder/f'status{rank}.json',dict(attempt=attempt,state='starting',heartbeat=time.time(),rank=rank))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),PYTHONPATH=str(source)+os.pathsep+os.environ.get('PYTHONPATH',''))
                with log.open('a',encoding='utf-8') as stream:
                    proc=subprocess.Popen([sys.executable,'-u','-m','internvl_compact_checks.worker','--output',str(root),'--rank',str(rank),'--attempt',attempt],cwd=source,env=env,stdout=stream,stderr=subprocess.STDOUT)
                _PROCESSES[proc.pid]=proc
                record=dict(pid=proc.pid,attempt=attempt,rank=rank,log=str(log),output=str(root),module='internvl_compact_checks.worker')
                atomic_json(folder/f'worker{rank}.json',record);register_worker(record)
        except BaseException as error:
            message=f'GPU {rank} launch failed: {type(error).__name__}: {error}; log: {log}'
            atomic_json(folder/'stop.json',dict(attempt=attempt,requested=time.time(),error=message))
            atomic_json(folder/f'status{rank}.json',dict(attempt=attempt,state='failed',heartbeat=time.time(),rank=rank,error=message))
            raise RuntimeError(message) from error
    return path


def wait_ready(path,poll_interval=1):
    root=root_path(path)
    while True:
        states=_states(root)
        if all(s['state'] in ('idle','running') for s in states):return states
        time.sleep(poll_interval)


def run_task(path,task):
    from .state import read_run,task_complete,ready_for
    root=root_path(path);run=read_run(root,check_execution=True)
    if task!='shared' and task not in run['tasks']:raise ValueError('Task is not in RUN_TASKS')
    if task_complete(root,run,task):return dict(task=task,complete=True)
    if task!='shared' and not ready_for(root,run,task):raise ValueError('Run shared preparation cell first')
    states=_states(root)
    if any(s['state']=='starting' for s in states):raise ValueError('Wait for worker preflight first')
    active=root/'commands'/'active.json'
    if active.exists():
        previous=read_json(active)
        if all(s.get('completed_command')==previous['id'] for s in states):
            atomic_json(root/'commands'/f"{previous['id']}.complete.json",dict(id=previous['id'],task=previous['task']))
    return publish_command(root,_schedule(root)['attempt'],task)


def wait_task(path,task,poll_interval=1):
    from tqdm.auto import tqdm
    from .state import read_run,task_complete
    root=root_path(path);run=read_run(root,check_execution=False)
    active=root/'commands'/'active.json'
    complete=task_complete(root,run,task)
    if complete and not active.exists():return
    command=read_json(active)
    if complete and (command['task']!=task or (root/'commands'/f"{command['id']}.complete.json").exists()):return
    if command['task']!=task:raise ValueError('Requested task has not been launched')
    ranks=_schedule(root)['participants'];bars={r:tqdm(total=None,desc=f'GPU {r} {task}',unit='commits') for r in ranks}
    total_bar=tqdm(total=None,desc=f'Total {task}',unit='commits')
    try:
        while True:
            states=_states(root)
            for state in states:
                bar=bars[state['rank']];count=state.get('processed',0)
                if state.get('command')!=command['id']:continue
                bar.total=state.get('total');bar.n=count;bar.initial=state.get('initial_processed',0)
                if state.get('started') and bar.total is not None and not state.get('stage','').startswith('task_preflight'):bar.start_t=state['started']
                bar.set_postfix(stage=state.get('stage',''),condition=state.get('condition',''),batch=run['batch_size'],heartbeat_s=round(time.time()-state.get('heartbeat',time.time()),1),detail=state.get('detail',''));bar.refresh()
            relevant=[s for s in states if s.get('command')==command['id']]
            total_bar.n=sum(s.get('processed',0) for s in relevant)
            total_bar.initial=sum(s.get('initial_processed',0) for s in relevant)
            totals=[s.get('total') for s in relevant]
            total_bar.total=sum(totals) if totals and all(t is not None for t in totals) else None
            starts=[s['started'] for s in relevant if s.get('started') and s.get('total') is not None]
            if starts and len(starts)==len(relevant):total_bar.start_t=min(starts)
            total_bar.refresh()
            if all(s.get('completed_command')==command['id'] for s in states):
                if not task_complete(root,run,task):raise ValueError('Workers finished without complete committed coverage')
                atomic_json(root/'commands'/f"{command['id']}.complete.json",dict(id=command['id'],task=task))
                return
            time.sleep(poll_interval)
    finally:
        for bar in bars.values():bar.close()
        total_bar.close()


def stop_workers(path,timeout=180):
    root=root_path(path)
    if not (root/'workers'/'active.json').exists():return
    schedule=_schedule(root)
    atomic_json(root/'workers'/'stop.json',dict(attempt=schedule['attempt'],requested=time.time()))
    deadline=time.monotonic()+timeout
    while True:
        alive=[read_json(root/'workers'/f'worker{r}.json')['pid'] for r in schedule['participants'] if (root/'workers'/f'worker{r}.json').exists() and pid_alive(read_json(root/'workers'/f'worker{r}.json')['pid'])]
        if not alive:return
        if time.monotonic()>deadline:raise TimeoutError('Workers still running; stop requested at batch boundary; rerun stop_workers')
        time.sleep(.25)
