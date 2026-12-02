import json
import zipfile
import numpy as np
import pytest
from test_topk_state import samples,predictions
from smolvlm_topk_benchmark.config import validate_settings,run_configs,worker_configs
from smolvlm_topk_benchmark.state import initialize_run,read_run,write_selection,save_batch,input_rows,atomic_json
import smolvlm_topk_benchmark.runtime as runtime


def fixture(root,k=16,layers=None,count=3):
    settings=validate_settings(dict(top_k=k,layer_indices=layers or [9,10,11,15,16,17,21,22,23,27]))
    path=initialize_run(root,dict(batch_size=64,k=k,settings=settings),samples(count),{})
    return read_run(path),settings


def fill(run):
    rows=input_rows(run);k=run['identity']['k']
    for name in run_configs(run):
        write_selection(run,name,np.tile(np.arange(k,dtype=np.uint16),(len(rows),1)),np.tile(np.arange(k,dtype=np.int32),(len(rows),1)))
        for start in range(0,len(rows),64):save_batch(run,name,start,predictions(rows[start:start+64]))


def test_mismatch_rejected_before_score_or_prepare_shortcut(tmp_path):
    run,settings=fixture(tmp_path);fill(run)
    assert runtime.resolve_run_mode(tmp_path,'custom',settings=settings)=='score'
    before={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    for changed in (dict(top_k=32,layer_indices=settings['layer_indices']),dict(top_k=16,layer_indices=[10,9])):
        for call in (lambda:runtime.resolve_run_mode(tmp_path,'custom','score',settings=changed),
                     lambda:runtime.prepare_run(tmp_path,config_set='custom',settings=changed),
                     lambda:runtime.score_results(run['config_path'],'custom',settings=changed),
                     lambda:runtime.bundle_results(run['config_path'],settings=changed)):
            with pytest.raises(ValueError,match='differs'):call()
    assert before=={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}


@pytest.mark.parametrize('layers',[[9],[9,10,11],[9,10,11,15,16,17,21,22,23,27]])
def test_active_launch_no_missing_or_empty_configs(tmp_path,monkeypatch,layers):
    import torch
    run,settings=fixture(tmp_path,layers=layers)
    monkeypatch.setattr(runtime,'assert_compatible',lambda run:None)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:2)
    monkeypatch.setattr(runtime,'_pid_alive',lambda path:False)
    monkeypatch.setattr(runtime,'_PROCESSES',{})
    spawned=[]
    class Process:
        def __init__(self,command,**kwargs):self.pid=123+len(spawned);spawned.append(command)
        def poll(self):return None
    monkeypatch.setattr(runtime.subprocess,'Popen',Process)
    runtime.launch_workers(run['config_path'],'custom')
    assert len(spawned)==min(2,len(layers))
    assigned=[]
    for command in spawned:
        rank=int(command[-1]);names=worker_configs('custom',rank,run=run)
        status=json.loads((tmp_path/'logs'/f'bench_custom_{rank}.status.json').read_text())
        assert list(status['counts'])==list(names) and status['total']==3*len(names)
        assigned+=list(names)
    assert assigned==list(run_configs(run))


def test_custom_score_resume_and_bundle_without_base(tmp_path,monkeypatch):
    from smolvlm_topk_benchmark.scoring import METRICS
    run,settings=fixture(tmp_path,count=67)
    # Fixed batching retains the final three samples, and a repeated commit is safe.
    fill(run);fill(run)
    calls=[]
    def scorer(output,*,input_path=None,expected_count=None):
        if input_path is None:
            atomic_json(output,{'preflight':True});return {'preflight':True}
        calls.append(input_path)
        value=dict(metrics=dict.fromkeys(METRICS,.5),diagnostics={'empty_prediction_count':0},scoring_identity={})
        atomic_json(output,value);return value
    monkeypatch.setattr(runtime,'_scorer_command',scorer)
    monkeypatch.setattr(runtime,'_scoring_fingerprint',lambda identity:'fixture')
    summary=runtime.score_results(run['config_path'],'custom',settings=settings)
    assert len(summary['results'])==10 and not summary['baseline_available']
    assert all(r['k']==16 and r['count']==67 and r['delta_vs_base'] is None for r in summary['results'])
    runtime.score_results(run['config_path'],'custom',settings=settings)
    assert len(calls)==10
    assert runtime.resolve_run_mode(tmp_path,'custom','auto',settings=settings)=='score'
    target=runtime.bundle_results(run['config_path'],settings=settings)
    with zipfile.ZipFile(target) as archive:
        assert 'Top-16' in archive.read('README.md').decode()
        assert len([n for n in archive.namelist() if n.endswith('predictions.jsonl')])==10
    with pytest.raises(ValueError,match='do not merge'):
        runtime.score_results(run['config_path'],'custom',previous_results=tmp_path)


def test_bundle_rejects_wrong_summary_budget(tmp_path,monkeypatch):
    run,settings=fixture(tmp_path,layers=[9]);fill(run)
    atomic_json(tmp_path/'summary.json',dict(experiment_fingerprint=run['fingerprint'],baseline_available=False,
        results=[dict(config='layer_09',k=32,count=3,delta_vs_base=None)]))
    with pytest.raises(ValueError,match='Summary K'):
        runtime.bundle_results(run['config_path'],settings=settings)
