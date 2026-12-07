from pathlib import Path
import pytest
from internvl_benchmark.store import atomic_json,read_json
from internvl_compact_checks.runtime import pid_alive,validate_status,publish_command


def test_pid_zero_never_signals(monkeypatch):
    monkeypatch.setattr('os.kill',lambda *a:pytest.fail('must not signal process group'))
    assert not pid_alive(0)
    assert not pid_alive(-1)


def test_idle_heartbeat_is_valid():
    validate_status(dict(attempt='a',state='idle',heartbeat=100),dict(attempt='a',pid=2),now=101,is_alive=lambda p:True)


def test_done_exit_race():
    validate_status(dict(attempt='a',state='done',heartbeat=1),dict(attempt='a',pid=2),now=999,is_alive=lambda p:False)


def test_worker_death_and_failure():
    with pytest.raises(RuntimeError,match='exited'):
        validate_status(dict(attempt='a',state='running',heartbeat=100),dict(attempt='a',pid=2),now=101,is_alive=lambda p:False)
    with pytest.raises(RuntimeError,match='OOM'):
        validate_status(dict(attempt='a',state='failed',heartbeat=100,error='OOM'),dict(attempt='a',pid=2),now=101,is_alive=lambda p:False)


def test_command_reconnect_and_no_overlap(tmp_path):
    first=publish_command(tmp_path,'a','shared')
    assert publish_command(tmp_path,'a','shared')['id']==first['id']
    with pytest.raises(RuntimeError,match='already running'):
        publish_command(tmp_path,'a','causal_16')
    atomic_json(tmp_path/'commands'/f"{first['id']}.complete.json",dict(id=first['id']))
    assert publish_command(tmp_path,'a','causal_16')['id']!=first['id']


def test_stale_attempt_rejected():
    with pytest.raises(RuntimeError,match='attempt'):
        validate_status(dict(attempt='b',state='idle',heartbeat=100),dict(attempt='a',pid=2),now=101,is_alive=lambda p:True)


def test_resolve_report_never_reads_artifacts(tmp_path,monkeypatch):
    from internvl_compact_checks.runtime import resolve_mode
    atomic_json(tmp_path/'run.json',{})
    monkeypatch.setattr('internvl_compact_checks.state.read_run',lambda *a,**k:dict(top_k=64,batch_size=8,tasks=['causal_16']))
    assert resolve_mode(tmp_path,'report',top_k=64,batch_size=8)=='report'
    with pytest.raises(ValueError):resolve_mode(tmp_path,'report',top_k=True)


def test_idle_stale_heartbeat_rejected():
    with pytest.raises(RuntimeError,match='heartbeat'):
        validate_status(dict(attempt='a',state='idle',heartbeat=100),dict(attempt='a',pid=2),now=400,is_alive=lambda p:True)


def test_execute_commands_share_model_and_dispatch(tmp_path):
    from internvl_compact_checks.worker import execute_command
    model=object();calls=[]
    def shared(root,run,rank,m,t,c,**kwargs):calls.append(('shared',m))
    def causal(root,run,rank,task,m,t,c,**kwargs):calls.append((task,m))
    for task in ('shared','causal_16','causal_17'):
        execute_command(tmp_path,{},0,dict(task=task),model,None,None,lambda **kw:None,lambda:None,shared_fn=shared,causal_fn=causal)
    assert [t for t,m in calls]==['shared','causal_16','causal_17']
    assert all(m is model for t,m in calls)


def test_stop_done_worker_no_kill(tmp_path,monkeypatch):
    from internvl_compact_checks.runtime import stop_workers
    folder=tmp_path/'workers';folder.mkdir()
    atomic_json(folder/'active.json',dict(attempt='a',participants=[0]))
    atomic_json(folder/'worker0.json',dict(pid=123,attempt='a'))
    monkeypatch.setattr('internvl_compact_checks.runtime.pid_alive',lambda pid:False)
    stop_workers(tmp_path,timeout=.1)
    assert read_json(folder/'stop.json')['attempt']=='a'


def test_group_failure_stops_sibling_at_check(tmp_path):
    from internvl_compact_checks.worker import check_group
    folder=tmp_path/'workers';folder.mkdir()
    atomic_json(folder/'active.json',dict(attempt='a',participants=[0,1]))
    atomic_json(folder/'status1.json',dict(attempt='a',state='failed',error='OOM',heartbeat=100))
    with pytest.raises(RuntimeError,match='Sibling failed: OOM'):check_group(tmp_path,0,'a')


def test_safe_stop_raises_boundary_signal(tmp_path):
    from internvl_compact_checks.worker import check_group
    folder=tmp_path/'workers';folder.mkdir()
    atomic_json(folder/'active.json',dict(attempt='a',participants=[0]))
    atomic_json(folder/'stop.json',dict(attempt='a'))
    with pytest.raises(InterruptedError):check_group(tmp_path,0,'a')


def test_wait_committed_data_waits_for_idle_ack(tmp_path,monkeypatch):
    from internvl_compact_checks import runtime
    atomic_json(tmp_path/'commands'/'active.json',dict(id='c',task='shared',attempt='a'))
    atomic_json(tmp_path/'workers'/'active.json',dict(attempt='a',participants=[0]))
    monkeypatch.setattr('internvl_compact_checks.state.read_run',lambda *a,**k:dict(batch_size=8))
    monkeypatch.setattr('internvl_compact_checks.state.task_complete',lambda *a,**k:True)
    states=iter([[dict(rank=0,state='running',command='c',processed=1,total=1)],
                 [dict(rank=0,state='idle',command='c',processed=1,total=1,completed_command='c')]])
    monkeypatch.setattr(runtime,'_states',lambda root:next(states))
    monkeypatch.setattr(runtime.time,'sleep',lambda x:None)
    runtime.wait_task(tmp_path,'shared')
    assert read_json(tmp_path/'commands'/'c.complete.json')['id']=='c'


def test_persistent_registration_blocks_legacy_source_pull(tmp_path,monkeypatch):
    from internvl_compact_checks.runtime import register_worker
    from scripts.kaggle_source_setup import ensure_no_workers
    monkeypatch.setattr('tempfile.gettempdir',lambda:str(tmp_path))
    register_worker(dict(pid=314159,stage='compact',output=str(tmp_path/'out')))
    assert (tmp_path/'internvl-analysis-processes'/'worker-314159.json').exists()
    monkeypatch.setattr('os.kill',lambda pid,signal:None)
    with pytest.raises(RuntimeError,match='314159'):ensure_no_workers([])


def test_worker_plan_extension_requires_shared_preflight():
    from internvl_compact_checks.worker import requires_preflight,worker_rows
    first=dict(tasks=['localization_16'],work_ids=['a'],batches=[dict(rank=0,sample_ids=['a'])])
    grown=dict(tasks=['localization_16','causal_16'],work_ids=['a','b'],batches=first['batches']+[dict(rank=1,sample_ids=['b'])])
    assert requires_preflight(first,grown)
    assert not requires_preflight(grown,dict(grown,tasks=list(reversed(grown['tasks']))))
    rows=[dict(sample_id='a'),dict(sample_id='b')]
    assert worker_rows(grown,rows,1)==({'b'},[dict(sample_id='b')])


def cache_execution(tmp_path):
    import numpy as np
    from internvl_benchmark.cache import _signature
    cache=tmp_path/'cache';cache.mkdir()
    np.save(cache/'projected.npy',np.empty((0,6,256,2048),dtype=np.float16))
    manifest=dict(schema='internvl-lora-all-splits-v1',fingerprint='cache-identity',shape=[0,6,256,2048],complete=True)
    atomic_json(cache/'manifest.json',manifest);atomic_json(cache/'index.json',{})
    receipt=dict(path=str(cache),manifest=manifest,index={},signatures={n:_signature(cache/n) for n in ('manifest.json','index.json','projected.npy')})
    return dict(cache_dir=str(cache),cache_receipt=receipt),dict(source=dict(cache='cache-identity'))


def test_projected_receipt_quick_validation(tmp_path):
    from internvl_compact_checks.worker import open_projected
    execution,run=cache_execution(tmp_path)
    assert open_projected(execution,run).dtype.name=='float16'
    wrong=dict(execution,cache_dir=str(tmp_path/'other'))
    with pytest.raises(ValueError,match='path'):open_projected(wrong,run)
    with pytest.raises(ValueError,match='identity'):open_projected(execution,dict(source=dict(cache='other')))
    (tmp_path/'cache'/'index.json').write_text('{"changed":1}')
    with pytest.raises(ValueError,match='changed'):open_projected(execution,run)


def test_merged_manifest_must_match_run(tmp_path):
    from internvl_compact_checks.worker import check_model_manifest
    root=tmp_path/'model';root.mkdir()
    manifest=dict(schema='internvl-analysis-merged-v1',status='complete',dtype='float16',identity=dict(base='a'),files=dict(weights='x'))
    atomic_json(root/'manifest.json',manifest)
    run=dict(source=dict(model=manifest['identity'],merged_files=manifest['files']))
    assert check_model_manifest(dict(merged_model_dir=str(root)),run)==root
    with pytest.raises(ValueError,match='identity'):
        check_model_manifest(dict(merged_model_dir=str(root)),dict(source=dict(model=dict(base='b'),merged_files=manifest['files'])))


def test_projected_sample_mismatch_rejected(tmp_path):
    from internvl_compact_checks.worker import open_projected
    execution,run=cache_execution(tmp_path)
    execution['cache_receipt']['payload_sample']='wrong-edge-sample'
    with pytest.raises(ValueError,match='sample changed'):open_projected(execution,run)


def test_other_pipeline_guard_runs_before_spawning(tmp_path,monkeypatch):
    from internvl_compact_checks.runtime import start_workers
    monkeypatch.setattr('internvl_compact_checks.state.read_run',lambda *a,**kw:dict(batches=[dict(rank=0)]))
    def blocked(roots):raise RuntimeError('other worker alive')
    monkeypatch.setattr('scripts.kaggle_source_setup.ensure_no_workers',blocked)
    monkeypatch.setattr('subprocess.Popen',lambda *a,**k:pytest.fail('guard must run before spawn'))
    with pytest.raises(RuntimeError,match='other worker alive'):start_workers(tmp_path)


def test_partial_spawn_failure_requests_sibling_stop(tmp_path,monkeypatch):
    from internvl_compact_checks import runtime
    monkeypatch.setattr('internvl_compact_checks.state.read_run',lambda *a,**kw:dict(batches=[dict(rank=0),dict(rank=1)]))
    monkeypatch.setattr('scripts.kaggle_source_setup.ensure_no_workers',lambda *a:None)
    monkeypatch.setattr('tempfile.gettempdir',lambda:str(tmp_path))
    calls=[]
    class Process:
        pid=12345
        def poll(self):return None
    def spawn(*a,**kw):
        calls.append(a)
        if len(calls)==2:raise OSError('spawn denied')
        return Process()
    monkeypatch.setattr(runtime.subprocess,'Popen',spawn)
    try:
        with pytest.raises(RuntimeError,match='worker1.log'):runtime.start_workers(tmp_path)
        assert len(calls)==2
        assert read_json(tmp_path/'workers'/'stop.json')['attempt']==read_json(tmp_path/'workers'/'active.json')['attempt']
        assert read_json(tmp_path/'workers'/'status1.json')['state']=='failed'
        assert read_json(tmp_path/'workers'/'worker0.json')['pid']==12345
    finally:runtime._PROCESSES.pop(12345,None)
