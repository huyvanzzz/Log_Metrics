"""Resolve pinned projected inputs without depending on prompt attention exports."""
from pathlib import Path
from filelock import FileLock
from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,identity,read_json
from .config import SCHEMA,validate_options
from .state import read_run,publish_run,new_schedule,execution_identity,task_complete


def _idle(root):
    from .runtime import pid_alive
    states=[]
    for file in Path(root).glob('workers/worker*.json'):
        if pid_alive(read_json(file)['pid']):
            rank=read_json(file)['rank'];status=Path(root)/'workers'/f'status{rank}.json'
            if not status.exists() or read_json(status).get('state')!='idle':raise RuntimeError('Workers must be idle before changing tasks')
            state=read_json(status)
            if state.get('attempt')!=read_json(file).get('attempt'):raise RuntimeError('Stale worker attempt')
            states.append(state)
    command=Path(root)/'commands/active.json'
    if states and command.exists():
        active=read_json(command)
        if any(s.get('completed_command')!=active['id'] for s in states):raise RuntimeError('GPU command is pending; wait before changing tasks')


def require_artifact_files(artifact):
    names=set(artifact.get('files',{}))
    required={'config.json','tokenizer_config.json','modeling_internlm2.py','configuration_internlm2.py'}
    if not required<=names or not any(n.endswith('.safetensors') for n in names) or not names.intersection({'tokenizer.model','tokenizer.json','tokenizer.tiktoken','internlm2.tiktoken'}):raise ValueError('Merged artifact lacks weights/config/native code/tokenizer payload')
    if artifact.get('merge_modules')!=120:raise ValueError('Merged artifact must record120 verified adapted modules')
    return artifact


def _prepared(path):
    from internvl_benchmark.artifacts import PREPARED_ID,PREPARED_REVISION,PREPARED_SHA256
    if path:
        p=Path(path)
        if p.is_dir():
            found=list(p.rglob('test.jsonl'))
            if len(found)!=1:raise ValueError('Set PREPARED_INPUT to one test.jsonl')
            p=found[0]
    else:
        from huggingface_hub import hf_hub_download
        p=Path(hf_hub_download(PREPARED_ID,'test.jsonl',repo_type='dataset',revision=PREPARED_REVISION))
    if digest(p)!=PREPARED_SHA256:raise ValueError('Prepared test checksum differs')
    return p


def _resolve_inputs(root,*,adapter_repo='',adapter_revision='',merged_model_input='',projected_cache_input='',base_input='',prepared_input='',**kwargs):
    from internvl_analysis.checkpoint import verify_artifact,resolve_adapter,prepare_model,MODEL_ID,REVISION
    from internvl_analysis.runtime import find_cache
    from internvl_analysis.cache import validate_analysis_cache,cache_identity
    from internvl_analysis.inputs import prepare_test_inputs,filtered_data
    # Existing location receipts are hints only. Every external artifact is revalidated.
    old=read_json(root/'execution.json') if (root/'execution.json').exists() else {}
    merged_model_input=merged_model_input or old.get('merged_model_dir','')
    projected_cache_input=projected_cache_input or old.get('cache_dir','')
    prepared_input=prepared_input or old.get('prepared_file','')
    if merged_model_input:
        artifact=require_artifact_files(verify_artifact(merged_model_input));model=artifact['identity']
        if model.get('base',{}).get('model_id')!=MODEL_ID or model['base'].get('revision')!=REVISION or model.get('merge')!='fp32-cpu-to-fp16-v1':raise ValueError('Merged artifact is not pinned InternVL LoRA')
        adapter=model.get('adapter',{})
        if not adapter.get('repo') or len(adapter.get('revision',''))!=40 or set(adapter.get('hashes',{}))!={'adapter_config.json','adapter_model.safetensors'}:raise ValueError('Merged adapter provenance missing')
        if adapter_repo or adapter_revision:
            if not adapter_repo or not adapter_revision:raise ValueError('Set both adapter repo and revision, or use merged artifact provenance')
            requested=resolve_adapter(adapter_repo,adapter_revision)
            actual={k:v for k,v in requested.items() if k not in ('path','config')}
            if actual!=adapter:raise ValueError('Merged artifact and requested adapter differ')
        prepared=_prepared(prepared_input)
        artifacts=dict(model_dir=artifact['path'],model_identity=model['base'],prepared_file=str(prepared.resolve()),test_sha256=digest(prepared))
    else:
        if not adapter_repo or not adapter_revision:raise ValueError('Set ADAPTER_REPO/ADAPTER_REVISION or MERGED_MODEL_INPUT')
        from internvl_benchmark.artifacts import resolve_artifacts
        artifacts=resolve_artifacts(root/'sources',checkpoint=base_input,prepared_input=prepared_input)
        adapter=resolve_adapter(adapter_repo,adapter_revision)
        destination=root.parent/'shared_models'/identity(dict(base=artifacts['model_identity'],adapter=adapter['hashes'],commit=adapter['revision']))
        if (destination/'manifest.json').exists():
            artifact=require_artifact_files(verify_artifact(destination))
            expected=dict(base=artifacts['model_identity'],adapter={k:v for k,v in adapter.items() if k not in ('path','config')},merge='fp32-cpu-to-fp16-v1')
            if any(artifact['identity'].get(k)!=v for k,v in expected.items()):raise ValueError('Existing merged artifact identity differs')
        else:artifact=require_artifact_files(prepare_model(artifacts['model_dir'],adapter_repo,adapter['revision'],destination,adapter_input=adapter['path']))
    cache=validate_analysis_cache(find_cache(projected_cache_input),model_identity=artifacts['model_identity'])
    prepared_rows=prepare_test_inputs(artifacts,cache)
    rows,filtered=filtered_data(Path(__file__).resolve().parents[1]/'data/drivelm_attention_v1',prepared_rows)
    if len(rows)!=2581:raise ValueError('Expected2581 filtered causal questions')
    location=[r for r in rows if any(r['localization_targets'].values())]
    if len(location)!=959:raise ValueError('Expected959 localization questions')
    source=dict(model=artifact['identity'],merged_files=artifact['files'],cache=cache_identity(cache),prepared=artifacts['test_sha256'],filtered=filtered,mapping=identity(rows))
    execution=dict(merged_model_dir=artifact['path'],cache_dir=cache['path'],cache_receipt=cache,prepared_file=artifacts['prepared_file'])
    return rows,source,execution


def prepare_run_impl(output,*,adapter_repo='',adapter_revision='',merged_model_input='',projected_cache_input='',base_input='',prepared_input='',top_k=64,batch_size=8,tasks=None,mode='auto',source_identity=None):
    top_k,batch_size,tasks=validate_options(top_k,batch_size,tasks)
    if mode not in ('auto','measure','resume','report'):raise ValueError('Unknown RUN_MODE')
    root=Path(output).resolve()
    old=read_run(root) if (root/'run.json').exists() else None
    if old and (old['top_k']!=top_k or old['batch_size']!=batch_size):raise ValueError('K/batch changed; choose new OUTPUT')
    if old and mode=='measure':raise FileExistsError('Run exists; choose new OUTPUT or resume')
    if not old and mode in ('resume','report'):raise FileNotFoundError('No compact run exists')
    if mode=='report':
        if any(t not in old['tasks'] or not task_complete(root,old,t) for t in tasks):raise ValueError('Requested task is incomplete')
        # Reporting request is independent of the immutable measurement run.
        atomic_json(root/'requested.json',dict(tasks=tasks,mode='report'))
        return root/'run.json'
    _idle(root)
    if old and old['execution']!=execution_identity():raise ValueError('Measurement code/library identity mismatch; choose new OUTPUT')
    root.mkdir(parents=True,exist_ok=True)
    with FileLock(str(root/'prepare.lock'),timeout=0):
        rows,source,execution=_resolve_inputs(root,adapter_repo=adapter_repo,adapter_revision=adapter_revision,merged_model_input=merged_model_input,projected_cache_input=projected_cache_input,base_input=base_input,prepared_input=prepared_input)
        ids=[r['sample_id'] for r in rows if any(t.startswith('causal_') for t in tasks) or any(r.get('localization_targets',{}).values())]
        if old:
            if old['source']!=source:raise ValueError('Model/cache/data identity differs; choose new OUTPUT')
            previous=set(old['work_ids']);ids=[r['sample_id'] for r in rows if r['sample_id'] in previous or r['sample_id'] in set(ids)]
        execution_code=execution_identity()
        generation=identity(dict(source=source,execution=execution_code,batch_size=batch_size,policy='full1536-greedy-naturalEOS64-originalIDs-v1'))
        identities=dict(generation=generation,shared=identity(dict(generation=generation,attention='heads-content-or-literal-phrase-sum24-or-singleton-v1')),causal=identity(dict(generation=generation,k=top_k,policy='physical_compact_before0_original_positions_fixed_answer_v1')))
        run=dict(schema=SCHEMA,top_k=top_k,batch_size=batch_size,tasks=tasks,work_ids=ids,batches=new_schedule(rows,ids,batch_size,previous=old['batches'] if old else None),identities=identities,source=source,execution=execution_code)
        if old and old['inputs_sha256']!=digest(root/'inputs.jsonl'):raise ValueError('Input mapping corrupt')
        if old:
            from internvl_benchmark.store import read_jsonl
            if read_jsonl(root/'inputs.jsonl')!=rows:raise ValueError('Input mapping differs')
        else:atomic_jsonl(root/'inputs.jsonl',rows)
        run['inputs_sha256']=digest(root/'inputs.jsonl')
        publish_run(root,run)
        atomic_json(root/'execution.json',execution)
        atomic_json(root/'requested.json',dict(tasks=tasks,mode='resume' if old else 'measure'))
        atomic_json(root/'provenance.json',dict(source_identity=source_identity or {},protocol='compact_keep_remove',base=source.get('model')))
    return root/'run.json'
