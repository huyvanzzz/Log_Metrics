import zipfile
from internvl_benchmark.store import read_json
from test_online_runtime import fixture_run,prediction
from internvl_online_pruning.state import BatchStore
from internvl_online_pruning.reporting import finalize_results,score_results,bundle_results

def test_complete_both_before_scoring_and_portable_bundle(tmp_path):
    run,rows=fixture_run(tmp_path)
    for name in ('mvpruner','v2drop'):
        store=BatchStore(tmp_path,run,name)
        for start in (0,2):store.commit(start,[prediction(r,name) for r in rows[start:start+2]],dict(attempt='a',seconds=1))
    finalize_results(tmp_path/'run.json')
    info=score_results(tmp_path/'run.json',scorer=lambda rows,expected_count:dict(metrics={'test':len(rows)}))
    assert len(info['results'])==2
    path=bundle_results(tmp_path/'run.json')
    with zipfile.ZipFile(path) as z:
        assert all(i.compress_type==zipfile.ZIP_STORED for i in z.infolist())
        assert not any('/batches/' in n for n in z.namelist())
    assert read_json(tmp_path/'configs/mvpruner/complete.json')['count']==3

def test_scoring_requires_both_methods(tmp_path):
    import pytest
    run,rows=fixture_run(tmp_path)
    store=BatchStore(tmp_path,run,'mvpruner')
    for start in (0,2):store.commit(start,[prediction(r) for r in rows[start:start+2]],dict(attempt='a',seconds=1))
    with pytest.raises(ValueError,match='Incomplete'):score_results(tmp_path/'run.json',scorer=lambda *a,**k:None)

def test_completed_bundle_reports_after_relocation(tmp_path):
    import shutil
    run,rows=fixture_run(tmp_path/'source')
    for name in ('mvpruner','v2drop'):
        store=BatchStore(tmp_path/'source',run,name)
        for start in (0,2):store.commit(start,[prediction(r,name) for r in rows[start:start+2]],dict(attempt='a',seconds=1))
    score_results(tmp_path/'source/run.json',scorer=lambda rows,expected_count:dict(metrics={'test':len(rows)}))
    archive=bundle_results(tmp_path/'source/run.json')
    with zipfile.ZipFile(archive) as z:z.extractall(tmp_path/'portable')
    shutil.rmtree(tmp_path/'source')
    info=score_results(tmp_path/'portable/run.json',scorer=lambda rows,expected_count:dict(metrics={'test':len(rows)}))
    assert len(info['results'])==2

def completed_run(root):
    run,rows=fixture_run(root)
    for name in ('mvpruner','v2drop'):
        store=BatchStore(root,run,name)
        for start in (0,2):store.commit(start,[prediction(r,name) for r in rows[start:start+2]],dict(attempt='a',seconds=1))
    score_results(root/'run.json',scorer=lambda rows,expected_count:dict(metrics={'test':len(rows)}))
    return run


def test_valid_json_metric_corruption_rejected_before_recompute(tmp_path):
    import pytest
    from internvl_benchmark.store import atomic_json
    completed_run(tmp_path)
    target=tmp_path/'configs/mvpruner/metrics.json'
    value=read_json(target);value['result']['metrics']['test']=999
    atomic_json(target,value)
    with pytest.raises(ValueError,match='checksum'):
        score_results(tmp_path/'run.json',scorer=lambda *a,**k:pytest.fail('must not repair corrupt metrics'))
    with pytest.raises(ValueError,match='checksum'):bundle_results(tmp_path/'run.json')


def test_statistics_corruption_rejected_even_with_batch_journals(tmp_path):
    import pytest
    from internvl_benchmark.store import atomic_json
    completed_run(tmp_path)
    target=tmp_path/'configs/mvpruner/inference.json'
    value=read_json(target);value['statistics']['questions_per_second']=999
    atomic_json(target,value)
    with pytest.raises(ValueError,match='checksum'):
        score_results(tmp_path/'run.json',scorer=lambda rows,expected_count:dict(metrics={'test':len(rows)}))
    with pytest.raises(ValueError,match='checksum'):bundle_results(tmp_path/'run.json')


def test_nonfinite_or_malformed_metric_results_rejected(tmp_path):
    import pytest
    run,rows=fixture_run(tmp_path)
    for name in ('mvpruner','v2drop'):
        store=BatchStore(tmp_path,run,name)
        for start in (0,2):store.commit(start,[prediction(r,name) for r in rows[start:start+2]],dict(attempt='a',seconds=1))
    for metrics in ({'test':float('nan')},{'test':'invalid'},{}, {'test':True}):
        with pytest.raises(ValueError,match='metric'):
            score_results(tmp_path/'run.json',scorer=lambda rows,expected_count:dict(metrics=metrics))

def test_valid_scorer_identity_change_recomputes_metrics(tmp_path):
    from internvl_benchmark.store import atomic_json,identity
    completed_run(tmp_path)
    target=tmp_path/'configs/mvpruner/metrics.json'
    cached=read_json(target);cached['policy']['scorer']['version']='previous'
    cached['sha256']=identity({k:v for k,v in cached.items() if k!='sha256'})
    atomic_json(target,cached)
    calls=[]
    def scorer(rows,expected_count):
        calls.append(expected_count)
        return dict(metrics={'test':4})
    result=score_results(tmp_path/'run.json',scorer=scorer)
    assert calls==[3]
    assert result['results'][0]['test']==4
    assert read_json(target)['policy']['scorer']=={'fixture_scorer':True}


def test_inference_schema_rejects_invalid_statistics_with_valid_checksum(tmp_path):
    import pytest
    from internvl_benchmark.store import atomic_json,identity
    completed_run(tmp_path)
    target=tmp_path/'configs/mvpruner/inference.json'
    saved=read_json(target);saved['statistics']['generated_tokens']='twelve'
    saved['sha256']=identity({k:v for k,v in saved.items() if k!='sha256'})
    atomic_json(target,saved)
    with pytest.raises(ValueError,match='statistics'):
        score_results(tmp_path/'run.json',scorer=lambda *a,**k:None)


def test_metric_schema_rejects_invalid_values_with_valid_checksum(tmp_path):
    import pytest
    from internvl_benchmark.store import atomic_json,identity
    completed_run(tmp_path)
    target=tmp_path/'configs/mvpruner/metrics.json'
    saved=read_json(target);saved['result']['metrics']['test']='three'
    saved['sha256']=identity({k:v for k,v in saved.items() if k!='sha256'})
    atomic_json(target,saved)
    with pytest.raises(ValueError,match='metric'):
        score_results(tmp_path/'run.json',scorer=lambda *a,**k:None)
