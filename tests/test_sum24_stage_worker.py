import pytest
from internvl_benchmark.store import atomic_json


def test_resume_gap_progress_counts_new_rows_not_batch_offsets():
    from internvl_sum24.stage_worker import BenchmarkProgress
    from internvl_sum24.stages import progress_view
    states=[];status=dict(production_started=100,initial_processed=8)
    def emit(**values):status.update(values);states.append(dict(status))
    progress=BenchmarkProgress(emit,8,16)
    progress(stage='benchmark',processed=0,batch_start=110,batch_offset=0)
    progress(stage='benchmark',processed=8,batch_start=None)
    progress(stage='benchmark',processed=16,resumed=True)
    assert [s['processed'] for s in states]==[8,16,16]
    assert states[-1]['new_committed']==8
    assert progress_view(states[-1],16,now=120)['eta']==0


def test_readiness_barrier_waits_only_active_peers(tmp_path,monkeypatch):
    from internvl_sum24 import stage_worker
    calls=[]
    def wait(seconds):
        calls.append(seconds)
        atomic_json(tmp_path/'stages/benchmark/attempts/a/ready1.json',dict(fingerprint='fp'))
    monkeypatch.setattr(stage_worker.time,'sleep',wait)
    stage_worker.ready_barrier(tmp_path,'benchmark',0,'a',dict(fingerprint='fp'),dict(participants=[0,1]),lambda:None)
    assert calls==[1]
    stage_worker.ready_barrier(tmp_path,'benchmark',0,'b',dict(fingerprint='fp'),dict(participants=[0]),lambda:None)
    assert calls==[1]


def test_attempt_guard_detects_failure_and_ignores_done_old_heartbeat(tmp_path,monkeypatch):
    from internvl_sum24 import stage_worker,stages
    folder=tmp_path/'stages/benchmark'
    atomic_json(folder/'active.json',dict(id='a',participants=[0,1]))
    atomic_json(folder/'status1.json',dict(attempt='a',state='done',heartbeat=0))
    monkeypatch.setattr(stages,'pid_alive',lambda pid:False)
    stage_worker.check_attempt(tmp_path,'benchmark',0,'a')
    atomic_json(folder/'status1.json',dict(attempt='a',state='failed',heartbeat=0,error='OOM'))
    with pytest.raises(RuntimeError,match='OOM'):stage_worker.check_attempt(tmp_path,'benchmark',0,'a')


def test_worker_executes_only_assigned_benchmark_with_shared_model(tmp_path,monkeypatch):
    import numpy as np
    import torch
    from internvl_sum24 import stage_worker,stages
    from internvl_sum24.state import benchmark_store
    from internvl_benchmark.store import atomic_jsonl,digest
    rows=[dict(sample_id='s0',eval_id=0,answer='red')]
    atomic_jsonl(tmp_path/'inputs.jsonl',rows)
    (tmp_path/'benchmark/top_k').mkdir(parents=True)
    np.save(tmp_path/'benchmark/top_k/selection.npy',np.array([[0]],dtype=np.uint16))
    run=dict(fingerprint='fp',policy=dict(test_count=1,batch_size=1,k=1),identities=dict(top_k='t',base='b'))
    atomic_json(tmp_path/'benchmark/top_k/selection.json',dict(fingerprint='t',sha256=digest(tmp_path/'benchmark/top_k/selection.npy')))
    model=type('Model',(),{'get_input_embeddings':lambda self:type('E',(),{'weight':torch.ones(1)})()})()
    seen=[]
    def preflight(m,*a,**kw):assert m is model;seen.append(('preflight',kw['name'],kw['stage']));return {}
    def bench(root,r,name,batch,m,*a,**kw):
        assert m is model;seen.append(('benchmark',name))
        store=benchmark_store(root,r,name)
        kw['progress'](stage='benchmark',processed=0,batch_start=1)
        store.commit(0,[dict(sample_id='s0',eval_id=0,reference='red',prediction='red')],{})
        atomic_json(store.folder/'timing.json',dict(attempt='a',seconds=1))
        kw['progress'](stage='benchmark',processed=1,batch_start=None)
    monkeypatch.setattr(stage_worker,'ready_barrier',lambda *a:None)
    monkeypatch.setattr(stages,'probe_rows',lambda *a:pytest.fail('benchmark accessed probe data'))
    status={}
    stage_worker.execute_loaded(tmp_path,run,dict(stage='benchmark',tasks=[]),0,'a',model,None,None,lambda **v:status.update(v),lambda:None,
        preflight_fn=preflight,benchmark_fn=bench,probing_fn=lambda *a,**kw:pytest.fail('benchmark ran probing'))
    assert seen==[('preflight','top_k','benchmark'),('benchmark','top_k')]
    assert status['state']=='done' and status['processed']==1 and status['new_committed']==1
