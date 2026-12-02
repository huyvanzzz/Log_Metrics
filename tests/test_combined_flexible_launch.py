"""Controller launches exactly the saved dynamic layer schedule, without CUDA work."""
import json
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('layers,expected',[
    ([22],{'0':['layer_22'],'1':[]}),
    ([22,9,11],{'0':['layer_22','layer_09'],'1':['layer_11']}),
    ([9,10,11,15,16,17,21,22,23,27],{
        '0':['layer_09','layer_10','layer_11','layer_15','layer_16'],
        '1':['layer_17','layer_21','layer_22','layer_23','layer_27']}),
])
def test_launch_only_active_saved_workers_with_exact_totals(tmp_path,monkeypatch,layers,expected):
    import torch
    from smolvlm_combined_topk import runtime,benchmark
    from smolvlm_combined_topk.config import validate_settings
    import smolvlm_topk_benchmark.state as state
    settings=validate_settings({'top_k':16,'layer_indices':layers})
    assert settings['worker_assignment']==expected
    logs=tmp_path/'logs'
    path=(tmp_path/'benchmark'/'benchmark_run.json').resolve()
    run={'identity':{'settings':settings,'k':16,'layer_ids':layers},
        'count':65,'fingerprint':'fixture','operational':{'logs_root':str(logs)}}
    monkeypatch.setattr(state,'read_run',lambda value:run)
    monkeypatch.setattr(state,'load_batches',lambda value,name:{})
    monkeypatch.setattr(benchmark,'assert_generation_compatible',lambda value:None)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:2)
    monkeypatch.setattr(runtime,'_PROCESSES',{})
    monkeypatch.setattr(runtime,'_alive',lambda value:False)
    spawned=[]
    def popen(command,**kwargs):
        process=SimpleNamespace(pid=90000+len(spawned),poll=lambda:None)
        spawned.append((command,kwargs,process))
        return process
    monkeypatch.setattr(runtime.subprocess,'Popen',popen)
    assert runtime.launch_benchmark(path)==path
    active=[rank for rank in (0,1) if expected[str(rank)]]
    assert len(spawned)==len(active)
    for rank,(command,kwargs,process) in zip(active,spawned):
        assert command[-2:]==['--worker',str(rank)]
        assert kwargs['env']['CUDA_VISIBLE_DEVICES']==str(rank)
        assert kwargs['env']['OMP_NUM_THREADS']=='1'
        status=json.loads((logs/f'benchmark_{rank}.status.json').read_text())
        assert status['counts']==dict.fromkeys(expected[str(rank)],0)
        assert status['total']==65*len(expected[str(rank)])
        assert status['processed']==0
        assert status['fingerprint']=='fixture'
        assert runtime._PROCESSES[(str(path),rank)] is process
    if len(active)==1:
        assert not (logs/'benchmark_1.pid.json').exists()
        assert not (logs/'benchmark_1.status.json').exists()
    # Re-running launch reconnects to both live Popen handles rather than duplicating models.
    runtime.launch_benchmark(path)
    assert len(spawned)==len(active)


def test_wait_dynamic_worker_failure_stops_peer_and_preserves_commits(tmp_path,monkeypatch):
    from smolvlm_combined_topk import runtime
    from smolvlm_combined_topk.config import validate_settings
    import smolvlm_topk_benchmark.state as state
    settings=validate_settings({'top_k':16,'layer_indices':[9,11,22]})
    logs=tmp_path/'logs';logs.mkdir()
    path=(tmp_path/'benchmark'/'benchmark_run.json').resolve()
    run={'identity':{'settings':settings,'k':16,'layer_ids':[9,11,22]},
        'count':65,'fingerprint':'fixture','operational':{'logs_root':str(logs)}}
    monkeypatch.setattr(state,'read_run',lambda value:run)
    monkeypatch.setattr(runtime,'_PROCESSES',{})
    monkeypatch.setattr(runtime,'_alive',lambda value:True)
    (logs/'benchmark_0.status.json').write_text(json.dumps(dict(fingerprint='fixture',status='failed',
        stage='failed',error='fixture OOM',processed=64,counts={'layer_09':64,'layer_11':0})))
    (logs/'benchmark_1.status.json').write_text(json.dumps(dict(fingerprint='fixture',status='running',
        stage='committed',processed=64,counts={'layer_22':64})))
    committed=tmp_path/'committed_batch.json';committed.write_bytes(b'committed immutable batch')
    stopped=[]
    monkeypatch.setattr(runtime,'_stop_peers',lambda *args:stopped.append(args))
    with pytest.raises(RuntimeError,match='fixture OOM'):
        runtime.wait_workers(path,phase='benchmark',poll_seconds=0)
    assert stopped==[(path,logs,'benchmark')]
    assert committed.read_bytes()==b'committed immutable batch'
