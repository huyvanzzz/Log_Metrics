import pytest
from internvl_benchmark.store import atomic_json,digest


def test_receipt_bound_to_verified_paths_and_no_payload_rehash(tmp_path,monkeypatch):
    from test_online_runtime import execution_fixture
    import internvl_topk_sweep.artifacts as a
    run,execution=execution_fixture(tmp_path)
    old=a.digest;hashed=[]
    def logged(p):hashed.append(str(p));return old(p)
    monkeypatch.setattr(a,'digest',logged)
    assert a.assert_execution_receipt(tmp_path,run)==execution
    assert not any(p.endswith(('.npy','.safetensors')) for p in hashed)
    execution['model_dir']=str(tmp_path/'other');atomic_json(tmp_path/'execution.json',execution)
    run['execution_sha256']=digest(tmp_path/'execution.json')
    with pytest.raises(ValueError,match='verified'):a.assert_execution_receipt(tmp_path,run)


def test_resolve_rejects_changed_source_before_selections(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import internvl_topk_sweep.artifacts as a
    import internvl_topk_benchmark.runtime as old_runtime
    import internvl_analysis.cache as cachemod
    import internvl_analysis.runtime as analysis_runtime
    import internvl_analysis.inputs as inputmod
    import internvl_benchmark.scoring as scoring
    from internvl_topk_sweep.state import initialize
    from internvl_topk_sweep.config import configs
    from internvl_benchmark.store import identity
    rows=[dict(sample_id='one')]
    initialize(tmp_path,dict(count=1,mapping=identity(rows),layer_ids=[16],top_k_values=[32],configs=configs([16],[32]),batch_size=8,source={'old':True}),rows,'measure')
    measure=dict(model={'base':{}},merged_files={},prepared='p',cache='c')
    monkeypatch.setattr(a,'find_export',lambda p:'export')
    monkeypatch.setattr(a,'open_export',lambda p:SimpleNamespace(metadata={'measurement':measure},manifest={'files':{}},samples=rows))
    monkeypatch.setattr(old_runtime,'_model_for_export',lambda *args:({'path':'model','files':{}},{'prepared_file':'prepared'}))
    monkeypatch.setattr(analysis_runtime,'find_cache',lambda *args:'cache')
    monkeypatch.setattr(cachemod,'validate_analysis_cache',lambda *args,**kw:{'path':'cache','manifest':{}})
    monkeypatch.setattr(cachemod,'cache_identity',lambda *args:'c')
    monkeypatch.setattr(inputmod,'prepare_test_inputs',lambda *args:rows)
    monkeypatch.setattr(a,'align_rows',lambda *args:None)
    monkeypatch.setattr(a,'prepare_selections',lambda *args:pytest.fail('selection changed on incompatible resume'))
    monkeypatch.setattr(scoring,'metric_preflight',lambda:None)
    with pytest.raises(ValueError,match='source'):a.resolve_inputs(tmp_path,layer_ids=[16],top_k_values=[32])


def test_worker_accepts_identical_payload_with_different_merge_controller(tmp_path):
    from test_online_runtime import execution_fixture
    from internvl_topk_sweep.artifacts import assert_execution_receipt,signature
    from internvl_benchmark.store import read_json,identity
    run,execution=execution_fixture(tmp_path)
    run['experiment']['source']['model']['merge_code']={'version':'producer'}
    target=tmp_path/'model/manifest.json';manifest=read_json(target)
    manifest['identity']['merge_code']={'version':'current-controller'};atomic_json(target,manifest)
    execution['verified_files'][str(target.resolve())]=dict(sha256=digest(target),signature=signature(target))
    execution['source_identity']=identity(run['experiment']['source'])
    atomic_json(tmp_path/'execution.json',execution);run['execution_sha256']=digest(tmp_path/'execution.json')
    assert assert_execution_receipt(tmp_path,run)==execution
