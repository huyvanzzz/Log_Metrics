"""Parent validation once; workers only check bound receipts and signatures."""
from pathlib import Path
from internvl_benchmark.store import read_json,digest,identity
from .data import find_export,open_export,align_rows,prepare_selections


def signature(path):
    stat=Path(path).stat();return [stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns]


def assert_signatures(execution):
    for path,record in execution['verified_files'].items():
        if signature(path)!=record['signature']:raise ValueError('Artifact changed after parent verification: '+path)


def assert_execution_receipt(root,run):
    root=Path(root).resolve();path=root/'execution.json'
    if not run.get('execution_sha256') or digest(path)!=run['execution_sha256']:raise ValueError('Execution receipt checksum mismatch')
    execution=read_json(path);source=run['experiment']['source']
    if execution.get('source_identity')!=identity(source):raise ValueError('Execution receipt source identity mismatch')
    verified=execution.get('verified_files',{})
    def require(path,expected=None):
        key=str(Path(path).resolve());record=verified.get(key)
        if record is None:raise ValueError('Referenced artifact path was not parent verified: '+key)
        if expected is not None and record.get('sha256')!=expected:raise ValueError('Referenced artifact hash identity mismatch: '+key)
    model=Path(execution['model_dir']).resolve();require(model/'manifest.json')
    model_manifest=read_json(model/'manifest.json')
    # Merge implementation is provenance; identical verified weight/config/tokenizer
    # bytes remain usable when only the CPU merge controller changed.
    semantic=lambda value:{k:v for k,v in value.items() if k!='merge_code'}
    if semantic(model_manifest.get('identity',{}))!=semantic(source['model']) or model_manifest.get('files')!=source['merged_files']:raise ValueError('Model manifest differs from immutable source identity')
    for name,h in source['merged_files'].items():
        candidate=(model/name).resolve()
        if not candidate.is_relative_to(model):raise ValueError('Unsafe merged file path')
        require(candidate,h)
    cache=execution['cache_receipt'];cache_root=Path(cache['path']).resolve()
    if cache_root!=Path(execution['cache_dir']).resolve():raise ValueError('Cache receipt path differs')
    manifest=cache['manifest'];cache_source=source['cache']
    if isinstance(cache_source,str):
        if manifest.get('fingerprint')!=cache_source:raise ValueError('Cache receipt identity mismatch')
    elif manifest.get('payload_sha256')!=cache_source['payload_sha256'] or manifest.get('index_sha256')!=cache_source['index_sha256']:raise ValueError('Cache receipt payload identity mismatch')
    require(cache_root/'manifest.json',cache_source.get('manifest_sha256') if isinstance(cache_source,dict) else None)
    require(cache_root/'projected.npy',manifest['payload_sha256']);require(cache_root/'index.json',manifest['index_sha256'])
    if read_json(cache_root/'manifest.json')!=manifest or read_json(cache_root/'index.json')!=cache['index']:raise ValueError('Cache receipt metadata differs from verified files')
    for name,sig in cache['signatures'].items():
        require(cache_root/name)
        if verified[str((cache_root/name).resolve())]['signature'][:2]!=list(sig):raise ValueError('Cache signature receipt mismatch')
    require(execution['prepared_file'],source['prepared']);require(root/'inputs.jsonl',run['inputs_sha256'])
    assert_signatures(execution)
    return execution


def resolve_inputs(root,*,layer_ids,top_k_values,attention_input='',projected_cache_input='',merged_model_input='',base_input='',prepared_input=''):
    root=Path(root).resolve()
    reader=open_export(find_export(attention_input));measurement=reader.metadata['measurement']
    from internvl_analysis.runtime import find_cache
    from internvl_analysis.cache import validate_analysis_cache,cache_identity
    cache=validate_analysis_cache(find_cache(projected_cache_input),model_identity=measurement['model']['base'])
    if cache_identity(cache)!=measurement['cache']:raise ValueError('Cache identity differs from attention producer')
    from internvl_topk_benchmark.runtime import _model_for_export
    artifact,artifacts=_model_for_export(reader,root,merged_model_input,base_input,prepared_input)
    from internvl_analysis.inputs import prepare_test_inputs
    rows=prepare_test_inputs(artifacts,cache);align_rows(rows,reader.samples)
    source=dict(model=measurement['model'],merged_files=measurement['merged_files'],cache=cache_identity(cache),
                prepared=measurement['prepared'],export_manifest=reader.manifest,export_measurement=measurement,mapping=identity(rows))
    if (root/'run.json').exists():
        from .state import read_run
        old=read_run(root)
        if old['experiment']['source']!=source or old['experiment']['mapping']!=identity(rows):raise ValueError('Resume source identity mismatch; choose a new OUTPUT')
    from internvl_benchmark.scoring import metric_preflight
    metric_preflight()
    prepare_selections(root,reader,layer_ids,top_k_values)
    model_root=Path(artifact['path']).resolve();cache_root=Path(cache['path']).resolve()
    known={str((model_root/name).resolve()):h for name,h in artifact['files'].items()}
    known.update({str(cache_root/'projected.npy'):cache['manifest']['payload_sha256'],str(cache_root/'index.json'):cache['manifest']['index_sha256']})
    paths=[model_root/name for name in artifact['files']]+[model_root/'manifest.json',cache_root/'projected.npy',cache_root/'index.json',cache_root/'manifest.json',Path(artifacts['prepared_file']).resolve()]
    execution=dict(source_identity=identity(source),model_dir=str(model_root),cache_dir=str(cache_root),cache_receipt=cache,prepared_file=str(Path(artifacts['prepared_file']).resolve()))
    execution['verified_files']={str(p.resolve()):dict(sha256=known.get(str(p.resolve())) or digest(p),signature=signature(p)) for p in paths}
    return rows,source,execution
