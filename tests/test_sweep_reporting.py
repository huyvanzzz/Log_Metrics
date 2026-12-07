import zipfile
import pytest
from internvl_benchmark.store import atomic_json, identity, digest, read_json

def fixture_run(root):
    import numpy as np
    from internvl_topk_sweep.config import configs
    from internvl_topk_sweep.state import initialize, BatchStore
    rows=[dict(sample_id=str(i),eval_id=i,question='q',answer='a') for i in range(3)]
    chosen=configs([16,17],[32,128,256])
    exp=dict(count=3,batch_size=2,mapping=identity(rows),layer_ids=[16,17],top_k_values=[32,128,256],configs=chosen)
    run=initialize(root,exp,rows,'measure')
    for config in chosen:
        folder=root/'configs'/config['name'];folder.mkdir(parents=True,exist_ok=True)
        np.save(folder/'selection.npy',np.tile(np.arange(config['k'],dtype=np.uint16),(3,1)))
        atomic_json(folder/'selection.json',dict(policy=dict(layer=config['layer'],k=config['k']),shape=[3,config['k']],dtype='uint16',sha256=digest(folder/'selection.npy')))
        store=BatchStore(root,run,config)
        for start in (0,2):
            predictions=[dict(sample_id=r['sample_id'],eval_id=r['eval_id'],question='q',reference='a',prediction='x',generated_ids=[7,92542],generated_length=2,stop_reason='eos') for r in rows[start:start+2]]
            store.commit(start,predictions,dict(attempt='a',seconds=1))
        atomic_json(root/'attempts/a'/f"timing_{config['name']}.json",dict(name=config['name'],layer=config['layer'],k=config['k'],seconds=3,resumed=False,peak_vram_bytes=12))
    return run

def scorer(rows,expected_count):
    assert len(rows)==expected_count==3
    return dict(metrics={'fixture':3})

def test_six_reports_portable_allowlist_and_checksum(tmp_path):
    from internvl_topk_sweep.reporting import score_results,bundle_results
    fixture_run(tmp_path/'source')
    info=score_results(tmp_path/'source/run.json',scorer=scorer)
    assert len(info['results'])==6
    assert {r['k'] for r in info['results']}=={32,128,256}
    assert all(r['inference_wall_seconds']==3 for r in info['results'])
    archive=bundle_results(tmp_path/'source/run.json')
    with zipfile.ZipFile(archive) as z:
        assert all(v.compress_type==zipfile.ZIP_STORED for v in z.infolist())
        assert not any('/batches/' in n or n.endswith('.safetensors') for n in z.namelist())
        z.extractall(tmp_path/'portable')
    import shutil
    shutil.rmtree(tmp_path/'source')
    assert len(score_results(tmp_path/'portable/run.json',scorer=scorer)['results'])==6
    target=next((tmp_path/'portable/configs').glob('*/metrics.json'))
    value=read_json(target);value['result']['metrics']['fixture']=999;atomic_json(target,value)
    with pytest.raises(ValueError,match='checksum'):bundle_results(tmp_path/'portable/run.json')

def test_resumed_wall_time_unknown(tmp_path):
    from internvl_topk_sweep.reporting import score_results
    run=fixture_run(tmp_path)
    path=tmp_path/'attempts/a'/f"timing_{run['experiment']['configs'][0]['name']}.json"
    value=read_json(path);value['resumed']=True;atomic_json(path,value)
    item=score_results(tmp_path/'run.json',scorer=scorer)['results'][0]
    assert item['inference_wall_seconds'] is None and item['questions_per_second'] is None

def test_scoring_waits_for_every_configuration(tmp_path):
    from internvl_topk_sweep.reporting import score_results
    run=fixture_run(tmp_path)
    missing=tmp_path/'configs'/run['experiment']['configs'][-1]['name']/'batches/000002.json'
    missing.unlink()
    with pytest.raises(ValueError,match='Incomplete'):
        score_results(tmp_path/'run.json',scorer=lambda *a,**kw:pytest.fail('scoring must wait'))

def test_timing_receipt_corruption_rejected(tmp_path):
    from internvl_topk_sweep.reporting import score_results,bundle_results
    fixture_run(tmp_path)
    score_results(tmp_path/'run.json',scorer=scorer)
    target=next((tmp_path/'configs').glob('*/inference.json'))
    value=read_json(target);value['statistics']['questions_per_second']=999;atomic_json(target,value)
    with pytest.raises(ValueError,match='checksum'):bundle_results(tmp_path/'run.json')

def test_bundle_rejects_subset_latest_request(tmp_path):
    from internvl_topk_sweep.reporting import score_results,bundle_results
    fixture_run(tmp_path);score_results(tmp_path/'run.json',scorer=scorer)
    latest=read_json(tmp_path/'latest_report.json');latest['configs']=[];latest['layers']=[]
    atomic_json(tmp_path/'latest_report.json',latest)
    with pytest.raises(ValueError,match='config'):bundle_results(tmp_path/'run.json')

def test_summary_contains_stop_reason_counts(tmp_path):
    from internvl_topk_sweep.reporting import score_results
    fixture_run(tmp_path)
    item=score_results(tmp_path/'run.json',scorer=scorer)['results'][0]
    assert item['stop_reason_counts']=={'eos':3}

def test_portable_results_require_saved_timing(tmp_path):
    from internvl_topk_sweep.reporting import score_results,bundle_results
    fixture_run(tmp_path/'source');score_results(tmp_path/'source/run.json',scorer=scorer)
    with zipfile.ZipFile(bundle_results(tmp_path/'source/run.json')) as z:z.extractall(tmp_path/'portable')
    next((tmp_path/'portable/configs').glob('*/inference.json')).unlink()
    with pytest.raises(ValueError,match='timing'):score_results(tmp_path/'portable/run.json',scorer=scorer)
def test_finalization_only_resume_timing_is_not_dropped(tmp_path):
    from internvl_topk_sweep.reporting import score_results
    from internvl_benchmark.store import atomic_json,read_json
    fixture_run(tmp_path)
    name='layer_16_top_0032'
    for p in (tmp_path/'attempts').glob(f'*/timing_{name}.json'):p.unlink()
    atomic_json(tmp_path/'attempts/finalize'/f'timing_{name}.json',dict(name=name,layer=16,k=32,seconds=1.,resumed=True,peak_vram_bytes=1234,new_processed=0))
    summary=score_results(tmp_path/'run.json',scorer=lambda *a,**k:{'metrics':{'test':1.}})
    item=next(r for r in summary['results'] if r['name']==name)
    assert 'finalize' in item['attempts'] and not item['continuous_attempt']
    assert item['peak_vram_bytes'] is None and item['known_peak_vram_bytes']==1234
    assert item['missing_timing_attempts']


def test_real_scorer_identity_includes_implementation_hashes():
    from internvl_topk_sweep.reporting import _scorer_identity
    from internvl_benchmark.store import digest
    from pathlib import Path
    value=_scorer_identity();root=Path(__file__).resolve().parents[1]
    for name in ('internvl_benchmark/report.py','internvl_benchmark/scoring.py'):
        assert value['implementation'][name]==digest(root/name)


def test_report_code_change_rescores_without_regeneration(tmp_path):
    from internvl_topk_sweep.reporting import score_results,_write_receipt
    fixture_run(tmp_path);score_results(tmp_path/'run.json',scorer=scorer)
    target=tmp_path/'configs/layer_16_top_0032/metrics.json'
    old=read_json(target);old['policy']['report_code']='older-code';old.pop('sha256')
    _write_receipt(target,old)
    assert len(score_results(tmp_path/'run.json',scorer=scorer)['results'])==6

