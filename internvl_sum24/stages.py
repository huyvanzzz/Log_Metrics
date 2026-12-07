"""Independent v2 stages in the single Sum24 notebook; legacy runs stay unchanged."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid
from filelock import FileLock
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl, digest, identity
from internvl_topk_benchmark.runtime import pid_alive, _PROCESSES
from .state import root_path, config_complete

SCHEMA='internvl-sum24-stages-v2'
FILTERED_IDENTITY='563561514fb257360a40a3eb9ba7846b6e8829411ae8e42b68a2e723cd7a9156'
TASKS=('benchmark','causal','localization')


def requested_tasks(tasks=None, *, probing=False):
    chosen=tuple(tasks if tasks is not None else (('causal','localization') if probing else TASKS))
    allowed=TASKS[1:] if probing else TASKS
    if not chosen or len(set(chosen))!=len(chosen) or any(t not in allowed for t in chosen):raise ValueError('Select valid unique tasks')
    return tuple(t for t in allowed if t in chosen)


def execution_identity():
    root=Path(__file__).resolve().parents[1]
    shared=['internvl_sum24/'+n+'.py' for n in ('config','data','state','stages','stage_worker')]
    shared+=['internvl_benchmark/'+n+'.py' for n in ('adapter','inputs','cache','artifacts')]
    shared+=['internvl_analysis/'+n+'.py' for n in ('inputs','cache','checkpoint','merge_worker','parity')]
    shared+=['internvl_topk_benchmark/'+n+'.py' for n in ('config','data','runtime')]
    versions={n:importlib.metadata.version(n) for n in ('torch','transformers','tokenizers','numpy','peft','safetensors')}
    benchmark=shared+['internvl_sum24/benchmark.py','internvl_sum24/preflight.py','internvl_sum24/runtime.py','internvl_benchmark/preflight.py']
    probing=shared+['internvl_sum24/'+n+'.py' for n in ('stage_probing','stage_preflight','probing')]
    probing+=['internvl_analysis/'+n+'.py' for n in ('collector','measurement','localization','storage','preflight')]
    return {stage:dict(sources={n:digest(root/n) for n in names},versions=versions) for stage,names in (('benchmark',benchmark),('probing',probing))}


def read_run(path, *, check_execution=False, stage=None):
    root=root_path(path);run=read_json(root/'run.json')
    if run.get('schema')!=SCHEMA:raise ValueError('Use a new OUTPUT for Sum24 stages v2; legacy output is unchanged')
    if identity({k:v for k,v in run.items() if k!='fingerprint'})!=run.get('fingerprint'):raise ValueError('Run identity mismatch')
    for name,checksum in run.get('files',{}).items():
        file=(root/name).resolve()
        if not file.is_relative_to(root) or digest(file)!=checksum:raise ValueError('Input mapping checksum mismatch')
    if check_execution:
        current=execution_identity()
        for name in ((stage,) if stage else ('benchmark','probing')):
            if run['execution'][name]!=current[name]:raise ValueError(f'{name} inference code/libraries changed; choose new OUTPUT')
    return run


def ensure_idle(root):
    root=root_path(root)
    for path in root.glob('stages/*/worker[01].json'):
        if pid_alive(read_json(path)['pid']):raise RuntimeError('Workers still running; reconnect with wait_stage')
    from scripts.kaggle_source_setup import ensure_no_workers
    ensure_no_workers([root])


def select_probe_rows(rows,tasks):
    tasks=requested_tasks(tasks,probing=True)
    return list(rows) if 'causal' in tasks else [r for r in rows if any(r.get('localization_targets',{}).values())]


def probe_rows(root):
    root=root_path(root);plan=read_json(root/'probing_v2/plan.json')
    if plan['filtered_identity']!=FILTERED_IDENTITY or digest(root/'probing_v2/inputs.jsonl')!=plan['inputs_sha256']:
        raise ValueError('Filtered probing inputs changed')
    return read_jsonl(root/'probing_v2/inputs.jsonl')


def stage_complete(root,run,stage,tasks=None):
    from .stage_reporting import verify_stage
    if stage not in ('benchmark','probing'):raise ValueError('Unknown GPU stage')
    if stage=='benchmark':
        return verify_stage(root,'benchmark') or all(config_complete(root,run,n) for n in ('top_k','base'))
    tasks=requested_tasks(tasks,probing=True)
    if all(verify_stage(root,t) for t in tasks):return True
    if not (root_path(root)/'probing_v2/plan.json').exists():return False
    from .stage_probing import task_complete
    rows=probe_rows(root)
    return all(verify_stage(root,t) or task_complete(root,run,select_probe_rows(rows,(t,)),t) for t in tasks)


def validate_run_options(run,*,top_k=None,batch_size=None,causal_top_k=None):
    from .config import validate_options,validate_causal_k
    if top_k is not None:validate_options(top_k,batch_size if batch_size is not None else 8)
    if batch_size is not None:validate_options(top_k if top_k is not None else 64,batch_size)
    if causal_top_k is not None:validate_causal_k(causal_top_k)
    for name,value in (('k',top_k),('batch_size',batch_size),('causal_top_k',causal_top_k)):
        stored=run['policy'].get(name,32 if name=='causal_top_k' else None)
        if value is not None and stored!=value:raise ValueError('K/batch changed; choose new OUTPUT')


def resolve_mode(output,mode='auto',tasks=None,*,top_k=None,batch_size=None,causal_top_k=None):
    chosen=requested_tasks(tasks)
    if mode not in ('auto','measure','resume','report'):raise ValueError('Unknown RUN_MODE')
    root=root_path(output)
    if not (root/'run.json').exists():
        if mode in ('resume','report'):raise FileNotFoundError('No v2 run exists')
        return 'measure'
    run=read_run(root)
    validate_run_options(run,top_k=top_k,batch_size=batch_size,causal_top_k=causal_top_k)
    if mode=='measure':raise FileExistsError('Run already exists; use auto/resume or new OUTPUT')
    complete=all(stage_complete(root,run,'benchmark' if t=='benchmark' else 'probing',None if t=='benchmark' else (t,)) for t in chosen)
    if mode=='report' and not complete:raise ValueError('Requested tasks are incomplete')
    return 'report' if complete else 'resume'


def _signatures(execution):
    cache=Path(execution['cache_receipt']['path']);model=Path(execution['model_dir'])
    model_files=read_json(model/'manifest.json')['files']
    names=[cache/n for n in ('manifest.json','index.json','projected.npy')]+[model/'manifest.json']+[model/n for n in model_files]
    return {str(p.resolve()):[p.stat().st_size,p.stat().st_mtime_ns] for p in names}


def _prepare_core(root,top_k,batch_size,paths,source_identity,causal_top_k=64):
    """Validate payload once and reuse its receipt between the two GPU stages."""
    from .data import SumReader
    old=read_run(root) if (root/'run.json').exists() else None
    if old:validate_run_options(old,top_k=top_k,batch_size=batch_size,causal_top_k=causal_top_k)
    reader=SumReader(root/'prompt')
    if old and reader.manifest['fingerprint']!=old['identities']['prompt']:raise ValueError('Prompt reduction identity changed; choose new OUTPUT')
    existing=root/'execution.json'
    if old and existing.exists():
        execution=read_json(existing)
        try:
            if execution.get('requests')==paths and execution.get('signatures')==_signatures(execution):return old
        except (OSError,KeyError):pass
    from internvl_analysis.runtime import find_cache
    from internvl_analysis.cache import validate_analysis_cache,cache_identity
    from internvl_topk_benchmark.runtime import _model_for_export
    from internvl_topk_benchmark.data import align_rows
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_topk_benchmark.config import GENERATION
    measurement=reader.metadata['measurement']
    cache=validate_analysis_cache(find_cache(paths['projected_cache_input']),model_identity=measurement['model']['base'])
    if cache_identity(cache)!=measurement['cache']:raise ValueError('Cache differs from prompt attention producer')
    artifact,artifacts=_model_for_export(reader,root,paths['merged_model_input'],paths['base_input'],paths['prepared_input'])
    rows=prepare_test_inputs(artifacts,cache);align_rows(rows,reader.samples)
    execution_ids=execution_identity();mapping=identity(rows)
    shared=dict(source=measurement,batch_size=batch_size,mapping=mapping)
    generation=identity(dict(shared,execution=execution_ids['probing'],policy='natural64-content-sum24-v2'))
    run=dict(schema=SCHEMA,policy=dict(k=top_k,causal_top_k=causal_top_k,batch_size=batch_size,test_count=len(rows)),source=measurement,
        execution=execution_ids,identities=dict(prompt=reader.manifest['fingerprint'],
            top_k=identity(dict(shared,execution=execution_ids['benchmark'],generation=GENERATION,k=top_k,prompt=reader.manifest['fingerprint'],selection='stable_global_then_source_v1')),
            base=identity(dict(shared,execution=execution_ids['benchmark'],generation=GENERATION)),
            generation=generation,causal=identity(dict(generation=generation,data=FILTERED_IDENTITY,causal_top_k=causal_top_k,policy='causal-flexk-10conditions-v3')),
            localization=identity(dict(generation=generation,data=FILTERED_IDENTITY,policy='literal-globalpeak16-sum24-v2'))))
    encoded=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n' for r in rows).encode('utf-8')
    run['files']={'inputs.jsonl':hashlib.sha256(encoded).hexdigest()};run['fingerprint']=identity(run)
    with FileLock(str(root/'prepare.lock')):
        if old and old!=run:raise ValueError('Run semantic identity mismatch; choose new OUTPUT')
        if not old:
            if (root/'inputs.jsonl').exists() and digest(root/'inputs.jsonl')!=run['files']['inputs.jsonl']:raise ValueError('Orphan mapping differs')
            atomic_jsonl(root/'inputs.jsonl',rows);atomic_json(root/'run.json',run)
    execution=dict(model_dir=artifact['path'],cache_receipt=cache,requests=paths)
    execution['signatures']=_signatures(execution);atomic_json(existing,execution)
    atomic_json(root/'provenance.json',dict(source=source_identity or {},prompt_manifest=reader.manifest,measurement=measurement))
    return run


def prepare_stage(stage,output,*,top_k=64,causal_top_k=64,batch_size=8,projected_cache_input='',merged_model_input='',base_input='',prepared_input='',mode='auto',source_identity=None,tasks=None):
    from .config import validate_options,validate_causal_k
    validate_options(top_k,batch_size)
    causal_top_k=validate_causal_k(causal_top_k)
    if stage not in ('benchmark','probing'):raise ValueError('Unknown GPU stage')
    if mode not in ('auto','measure','resume','report'):raise ValueError('Unknown RUN_MODE')
    selected=requested_tasks(tasks,probing=True) if stage=='probing' else ()
    root=root_path(output);root.mkdir(parents=True,exist_ok=True);ensure_idle(root)
    if (root/'run.json').exists():
        run=read_run(root)
        validate_run_options(run,top_k=top_k,batch_size=batch_size,causal_top_k=causal_top_k)
        if stage_complete(root,run,stage,selected):return root/'run.json'
        if mode!='report':read_run(root,check_execution=True,stage=stage)
    elif mode in ('resume','report'):raise FileNotFoundError('No v2 run exists')
    if mode=='report':raise ValueError('Requested stage incomplete')
    paths=dict(projected_cache_input=str(projected_cache_input),merged_model_input=str(merged_model_input),base_input=str(base_input),prepared_input=str(prepared_input))
    run=_prepare_core(root,top_k,batch_size,paths,source_identity,causal_top_k=causal_top_k)
    if stage=='benchmark':
        from .runtime import _save_selection
        from .data import SumReader
        from internvl_benchmark.scoring import metric_preflight
        selection=_save_selection(root,SumReader(root/'prompt'),top_k)
        atomic_json(root/'benchmark/top_k/selection.json',dict(fingerprint=run['identities']['top_k'],sha256=selection))
        atomic_json(root/'stages/benchmark/scorer_preflight.json',metric_preflight())
    else:
        from internvl_analysis.inputs import filtered_data
        rows,filtered=filtered_data(Path(__file__).resolve().parents[1]/'data/drivelm_attention_v1',read_jsonl(root/'inputs.jsonl'))
        if filtered!=FILTERED_IDENTITY:raise ValueError('Filtered data policy changed')
        if len(rows)!=2581 or len(select_probe_rows(rows,('localization',)))!=959:raise ValueError('Filtered subset counts changed')
        folder=root/'probing_v2';target=folder/'inputs.jsonl'
        if target.exists() and read_jsonl(target)!=rows:raise ValueError('Probing mapping changed')
        atomic_jsonl(target,rows);atomic_json(folder/'plan.json',dict(filtered_identity=filtered,inputs_sha256=digest(target)))
    return root/'run.json'


def launch_stage(path,stage,tasks=None):
    root=root_path(path);run=read_run(root)
    if stage not in ('benchmark','probing'):raise ValueError('Unknown GPU stage')
    selected=requested_tasks(tasks,probing=True) if stage=='probing' else ()
    folder=root/'stages'/stage
    with FileLock(str(root/'launch.lock'),timeout=0):
        if (folder/'active.json').exists():
            old=read_json(folder/'active.json')
            live=[read_json(folder/f'worker{r}.json') for r in old['participants'] if (folder/f'worker{r}.json').exists()]
            if any(r.get('attempt')==old['id'] and pid_alive(r['pid']) for r in live):
                if old['fingerprint']!=run['fingerprint'] or old.get('tasks',[])!=list(selected):raise RuntimeError('Live schedule differs; wait before changing tasks')
                return old
        ensure_idle(root)
        if stage_complete(root,run,stage,selected):return dict(id=None,participants=[])
        read_run(root,check_execution=True,stage=stage)
        if not (root/'execution.json').exists():raise ValueError('Prepare stage artifacts first')
        if stage=='benchmark':
            validate_selection(root,run)
            participants=[r for r,n in enumerate(('top_k','base')) if not config_complete(root,run,n)]
        else:
            from .stage_probing import pending_rows
            from internvl_analysis.storage import shard_indices
            rows=select_probe_rows(probe_rows(root),selected)
            participants=[r for r in (0,1) if pending_rows(root,run,[rows[i] for i in shard_indices(len(rows),r)],selected)]
        schedule=dict(id=uuid.uuid4().hex,stage=stage,tasks=list(selected),participants=participants,assignments=['top_k','base'],fingerprint=run['fingerprint'])
        attempt=folder/'attempts'/schedule['id'];atomic_json(attempt/'schedule.json',schedule);atomic_json(folder/'active.json',schedule)
        registry=Path(tempfile.gettempdir())/'internvl-sum24-processes';registry.mkdir(parents=True,exist_ok=True)
        launched=[]
        try:
            for rank in participants:
                source=Path(__file__).resolve().parents[1];env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank),PYTHONUNBUFFERED='1')
                env['PYTHONPATH']=str(source)+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
                log=attempt/f'worker{rank}.log';atomic_json(folder/f'status{rank}.json',dict(attempt=schedule['id'],state='launched',stage='loading',processed=0,heartbeat=time.time()))
                options=dict(cwd=str(source),env=env,stderr=subprocess.STDOUT)
                if os.name=='nt':options['creationflags']=subprocess.CREATE_NO_WINDOW
                with log.open('ab') as stream:
                    process=subprocess.Popen([sys.executable,'-m','internvl_sum24.stage_worker','--output',str(root),'--stage',stage,'--rank',str(rank),'--attempt',schedule['id']],stdout=stream,**options)
                _PROCESSES[process.pid]=process;launched.append(process)
                record=dict(pid=process.pid,rank=rank,attempt=schedule['id'],log=str(log),output=str(folder))
                atomic_json(folder/f'worker{rank}.json',record);atomic_json(registry/f'worker-{process.pid}.json',record)
        except BaseException:
            for process in launched:
                if process.poll() is None:
                    process.terminate()
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
            raise
        return schedule


def validate_selection(root,run):
    root=root_path(root);receipt=read_json(root/'benchmark/top_k/selection.json')
    if receipt.get('fingerprint')!=run['identities']['top_k'] or digest(root/'benchmark/top_k/selection.npy')!=receipt.get('sha256'):
        raise ValueError('Top-K selection checksum/identity mismatch')


def progress_view(state,total,*,now=None):
    now=time.time() if now is None else now
    processed=min(total,state.get('processed',0));started=state.get('production_started')
    elapsed=max(0.,state.get('production_ended',now)-started) if started is not None else None
    fresh=state.get('new_committed',processed-state.get('initial_processed',0))
    eta=max(0,total-processed)*elapsed/fresh if elapsed is not None and fresh>0 else None
    return dict(processed=processed,elapsed=elapsed,eta=eta)


def wait_stage(path,stage):
    root=root_path(path);run=read_run(root);folder=root/'stages'/stage
    if not (folder/'active.json').exists():return
    schedule=read_json(folder/'active.json');participants=schedule['participants']
    if schedule['fingerprint']!=run['fingerprint']:raise RuntimeError('Schedule identity differs')
    count=run['policy']['test_count'] if stage=='benchmark' else len(select_probe_rows(probe_rows(root),schedule['tasks']))
    sizes={r:count if stage=='benchmark' else ((count+1)//2 if r==0 else count//2) for r in participants}
    bars={r:tqdm(total=sizes[r],desc=f'GPU{r} '+(('Top-K','Base')[r] if stage=='benchmark' else 'Causal/localization'),unit='question',position=i,
        bar_format='{desc}: {n_fmt}/{total_fmt} |{bar}| {postfix}') for i,r in enumerate(participants)}
    for rank in participants:tqdm.write(f'GPU{rank} {stage} log: '+read_json(folder/f'worker{rank}.json')['log'])
    done_at=None
    try:
        while True:
            states=[]
            for rank in participants:
                state=read_json(folder/f'status{rank}.json');record=read_json(folder/f'worker{rank}.json');states.append(state)
                if state.get('attempt')!=schedule['id'] or record.get('attempt')!=schedule['id']:raise RuntimeError('Stale worker status')
                if state['state']=='failed':raise RuntimeError(f'GPU{rank}: {state.get("error")}; log: {record["log"]}')
                if state['state']!='done':
                    if not pid_alive(record['pid']):raise RuntimeError(f'GPU{rank} exited; log: {record["log"]}')
                    if time.time()-state['heartbeat']>180:raise RuntimeError(f'GPU{rank} heartbeat stale; log: {record["log"]}')
                view=progress_view(state,sizes[rank]);bar=bars[rank];bar.update(max(0,view['processed']-bar.n))
                bar.set_postfix(stage=state.get('stage'),condition=state.get('condition') if str(state.get('stage','')).startswith('causal') else None,production_s=None if view['elapsed'] is None else round(view['elapsed']),
                    ETA_s=None if view['eta'] is None else round(view['eta']),batch=run['policy']['batch_size'],heartbeat_s=round(time.time()-state['heartbeat']),batch_age=round(time.time()-state['batch_start']) if state.get('batch_start') else None)
            if all(s['state']=='done' for s in states):
                if not stage_complete(root,run,stage,schedule['tasks']):raise RuntimeError('Done status has incomplete task receipts')
                if all(not pid_alive(read_json(folder/f'worker{r}.json')['pid']) for r in participants):return
                if done_at is None:done_at=time.time()
                if time.time()-done_at>30:raise RuntimeError('Done workers did not exit')
            time.sleep(1)
    except Exception as exc:
        atomic_json(folder/'attempts'/schedule['id']/'abort.json',dict(error=str(exc)));raise
    finally:
        for bar in bars.values():bar.close()


def finalize_stage(path,stage,tasks=None):
    from .stage_reporting import finalize_stage as finalize
    return finalize(path,stage,tasks=tasks)
