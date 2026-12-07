"""Parent-only verified artifacts and native question token mapping."""
from pathlib import Path
from internvl_benchmark.store import digest,identity,read_json
from internvl_compact_checks.artifacts import _prepared,require_artifact_files

def signature(path):
    stat=Path(path).stat();return [stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]

def assert_signatures(execution):
    for path,record in execution['verified_files'].items():
        if signature(path)!=record['signature']:raise ValueError('Artifact changed after parent verification: '+path)

def assert_execution_receipt(root,run):
    """Bind every worker-opened path to parent-verified immutable run content."""
    root=Path(root).resolve();path=root/'execution.json'
    if not run.get('execution_sha256') or digest(path)!=run['execution_sha256']:raise ValueError('Execution receipt checksum mismatch')
    execution=read_json(path);source=run['experiment']['source']
    if execution.get('source_identity')!=identity(source):raise ValueError('Execution receipt source identity mismatch')
    verified=execution.get('verified_files',{})
    def require(path,expected=None):
        key=str(Path(path).resolve());record=verified.get(key)
        if record is None:raise ValueError('Referenced artifact path was not parent verified: '+key)
        if expected is not None and record.get('sha256')!=expected:raise ValueError('Referenced artifact hash identity mismatch: '+key)
    model=Path(execution['model_dir']).resolve()
    require(model/'manifest.json')
    model_manifest=read_json(model/'manifest.json')
    if model_manifest.get('identity')!=source['model'] or model_manifest.get('files')!=source['merged_files']:raise ValueError('Model manifest differs from immutable source identity')
    for name,h in source['merged_files'].items():
        candidate=(model/name).resolve()
        if not candidate.is_relative_to(model):raise ValueError('Unsafe merged file path')
        require(candidate,h)
    cache=execution['cache_receipt'];cache_root=Path(cache['path']).resolve()
    if cache_root!=Path(execution['cache_dir']).resolve():raise ValueError('Cache receipt path differs from verified location')
    manifest=cache['manifest'];cache_source=source['cache']
    if isinstance(cache_source,str):
        if manifest.get('fingerprint')!=cache_source:raise ValueError('Cache receipt identity mismatch')
    elif (manifest.get('payload_sha256')!=cache_source['payload_sha256'] or manifest.get('index_sha256')!=cache_source['index_sha256']):raise ValueError('Cache receipt payload identity mismatch')
    require(cache_root/'manifest.json',cache_source.get('manifest_sha256') if isinstance(cache_source,dict) else None)
    require(cache_root/'projected.npy',manifest['payload_sha256'])
    require(cache_root/'index.json',manifest['index_sha256'])
    if read_json(cache_root/'manifest.json')!=manifest:raise ValueError('Cache receipt manifest differs from verified manifest')
    if read_json(cache_root/'index.json')!=cache['index']:raise ValueError('Cache receipt index differs from verified index')
    for name,sig in cache['signatures'].items():
        require(cache_root/name)
        if verified[str((cache_root/name).resolve())]['signature'][:2]!=list(sig):raise ValueError('Cache signature receipt mismatch')
    require(execution['prepared_file'],source['prepared'])
    require(root/'inputs.jsonl',run['inputs_sha256'])
    assert_signatures(execution)
    return execution


def add_question_positions(rows,model_dir,*,fast=None,render=None):
    if fast is None:
        from internvl_lora.inputs import _fast
        fast=_fast(model_dir)
    if render is None:
        from internvl_benchmark.inputs import render_prompt,conversation_factory
        factory=conversation_factory(model_dir);render=lambda q:render_prompt(q,factory)
    result=[]
    sentinel='ONLINE_QUESTION_BOUNDARY_7d290a'
    template=render(sentinel)
    if template.count(sentinel)!=1:raise ValueError('Native question sentinel is ambiguous')
    prefix,suffix=template.split(sentinel)
    from tqdm.auto import tqdm
    for row in tqdm(rows,desc='Question token offsets',unit='question'):
        text=render(row['question'])
        if text!=prefix+row['question']+suffix:raise ValueError('Native question render boundary mismatch')
        encoded=fast(text,add_special_tokens=True,truncation=False,return_offsets_mapping=True)
        if list(encoded['input_ids'])!=row['input_ids']:raise ValueError('Native/fast ID parity failed')
        begin,end=len(prefix),len(prefix)+len(row['question'])
        positions=[]
        images=set(row.get('image_positions',[]))
        for i,(a,b) in enumerate(encoded['offset_mapping']):
            if a<end and b>begin and b>a and i not in images:positions.append(i)
        if not positions:raise ValueError('Question has no native tokens')
        result.append(dict(row,question_positions=positions))
    return result

def resolve_inputs(root,*,adapter_repo='',adapter_revision='',merged_model_input='',projected_cache_input='',base_input='',prepared_input='',**kwargs):
    from internvl_analysis.checkpoint import verify_artifact,resolve_adapter,prepare_model,MODEL_ID,REVISION
    from internvl_analysis.runtime import find_cache
    from internvl_analysis.cache import validate_analysis_cache,cache_identity
    from internvl_analysis.inputs import prepare_test_inputs
    # Existing location receipts are hints only. Every external artifact is revalidated.
    old=read_json(root/'execution.json') if (root/'execution.json').exists() else {}
    merged_model_input=merged_model_input or old.get('model_dir','')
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
    rows=add_question_positions(prepared_rows,artifacts['model_dir'])
    if len(rows)!=16817:raise ValueError('Full16817 prepared test questions required')
    source=dict(model=artifact['identity'],merged_files=artifact['files'],cache=cache_identity(cache),prepared=artifacts['test_sha256'],mapping=identity(rows))
    execution=dict(source_identity=identity(source),model_dir=artifact['path'],cache_dir=cache['path'],cache_receipt=cache,prepared_file=artifacts['prepared_file'])
    paths=[Path(artifact['path'])/name for name in artifact['files']] + [Path(artifact['path'])/'manifest.json']
    paths += [Path(cache['path'])/name for name in ('manifest.json','projected.npy','index.json') if (Path(cache['path'])/name).exists()]
    paths += [Path(artifacts['prepared_file'])]
    known={str((Path(artifact['path'])/name).resolve()):h for name,h in artifact['files'].items()}
    for name,key in (('projected.npy','payload_sha256'),('index.json','index_sha256')):
        if cache['manifest'].get(key):known[str((Path(cache['path'])/name).resolve())]=cache['manifest'][key]
    execution['verified_files']={str(path.resolve()):dict(sha256=known.get(str(path.resolve())) or digest(path),signature=signature(path)) for path in paths}
    return rows,source,execution
