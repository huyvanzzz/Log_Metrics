import json
import pytest
from internvl_benchmark import runtime
from internvl_benchmark.worker import execute_config


def test_shards_cover_every_sample_once():
    assert runtime.shard_ranges(16817) == [(0, 8409), (8409, 16817)]
    assert runtime.shard_ranges(3) == [(0, 2), (2, 3)]


def test_execution_commits_once_and_resume_checks_corruption(tmp_path):
    rows = [dict(row_index=i, sample_id=str(i), quota=i+1) for i in range(5)]
    config = dict(output=str(tmp_path), fingerprint='abc', count=5, batch_size=2)
    calls = []
    def generate(batch):
        calls.append([r['row_index'] for r in batch])
        return [dict(prediction='ok', generated_ids=[7], quota=r['quota']) for r in batch]
    execute_config(config, 0, 'base', rows, generate, lambda: None)
    assert calls == [[0, 1], [2]]
    execute_config(config, 0, 'base', rows, generate, lambda: None)
    assert len(calls) == 2
    batches = runtime.committed_batches(config, 0, 'base', rows)
    assert sum(len(b['predictions']) for b in batches) == 3
    assert sum(b['workload'] for b in batches) == 5
    path = next((tmp_path/'batches'/'base'/'gpu0').glob('*.json'))
    path.write_text('{}')
    with pytest.raises(ValueError, match='batch'):
        runtime.committed_batches(config, 0, 'base', rows)


def test_barrier_requires_both_and_propagates_failure(tmp_path):
    config = dict(output=str(tmp_path), fingerprint='abc')
    runtime.write_status(config, 0, dict(state='ready', config='base'))
    assert runtime.advance_barrier(config, 'base') is False
    runtime.write_status(config, 1, dict(state='ready', config='base'))
    assert runtime.advance_barrier(config, 'base') is True
    assert runtime.read_json(tmp_path/'commands'/'base.json')['action'] == 'start'
    runtime.write_status(config, 1, dict(state='failed', error='OOM'))
    with pytest.raises(RuntimeError, match='OOM'):
        runtime.advance_barrier(config, 'top_k')

def test_barrier_replaces_stale_gate_for_new_worker_attempt(tmp_path):
    config = dict(output=str(tmp_path), fingerprint='abc')
    for rank in range(2):
        runtime.write_status(config, rank, dict(state='ready', config='base', attempt='old'))
    runtime.advance_barrier(config, 'base')
    for rank in range(2):
        runtime.write_status(config, rank, dict(state='ready', config='base', attempt='new'))
    runtime.advance_barrier(config, 'base')
    assert runtime.read_json(tmp_path/'commands'/'base.json')['workers'] == ['new', 'new']

def test_dictionary_generation_and_final_progress(tmp_path):
    config = dict(output=str(tmp_path), fingerprint='abc', count=2, batch_size=16)
    rows = [dict(row_index=i, sample_id=str(i), quota=2) for i in range(2)]
    updates = []
    execute_config(config, 0, 'base', rows,
        lambda batch: [dict(prediction='yes', generated_ids=[9], quota=2) for r in batch],
        lambda: None, updates.append)
    assert updates[-1]['committed_samples'] == 1
    assert updates[-1]['committed_workload'] == 2

def test_run_identity_ignores_provenance_but_rejects_changed_inputs(tmp_path, monkeypatch):
    from internvl_benchmark import config
    monkeypatch.setattr(config, 'COUNT', 2)
    inputs = tmp_path/'inputs.jsonl'
    inputs.write_text('\n'.join(json.dumps(dict(sample_id=str(i))) for i in range(2)))
    artifacts = dict(inputs_file=str(inputs), model_identity={'revision':'fixed'}, model_dir='first')
    receipt = dict(manifest={'payload_sha256':'x'}, path='cache', signatures={'x':[1,2]})
    path = runtime.prepare_run(tmp_path/'run', artifacts, receipt, source_commit='first')
    fingerprint = runtime.read_json(path)['fingerprint']
    artifacts['model_dir'] = 'relocated'
    receipt['signatures'] = {'x':[1,9]}
    runtime.prepare_run(tmp_path/'run', artifacts, receipt, source_commit='second')
    assert runtime.read_json(path)['fingerprint'] == fingerprint
    inputs.write_text(inputs.read_text()+'\n')
    with pytest.raises(ValueError, match='identity'):
        runtime.prepare_run(tmp_path/'run', artifacts, receipt)


def test_launch_skips_fully_validated_complete_run(tmp_path, monkeypatch):
    from internvl_benchmark import config
    monkeypatch.setattr(config, 'COUNT', 2)
    rows = [dict(row_index=i,sample_id=str(i),quota=2) for i in range(2)]
    inputs=tmp_path/'inputs.jsonl'
    inputs.write_text('\n'.join(json.dumps(row) for row in rows))
    path=runtime.prepare_run(tmp_path/'run',dict(inputs_file=str(inputs),model_identity='fixed'),dict(manifest={}))
    run=runtime.read_json(path)
    for rank in range(2):
        for name in run['configs']:
            execute_config(run,rank,name,rows,lambda batch:[dict(prediction='ok',generated_ids=[1],quota=2) for r in batch],lambda:None)
    monkeypatch.setattr(runtime.subprocess,'Popen',lambda *a,**kw:pytest.fail('Launched complete run'))
    assert runtime.launch_workers(path) == []

def test_failed_attempt_is_persisted_and_resume_not_clean(tmp_path):
    config = dict(output=str(tmp_path),fingerprint='abc',count=2,batch_size=16)
    rows = [dict(row_index=i,sample_id=str(i),quota=2) for i in range(2)]
    def fail(batch):
        raise RuntimeError('OOM')
    with pytest.raises(RuntimeError,match='OOM'):
        execute_config(config,0,'base',rows,fail,lambda:None)
    attempts = list((tmp_path/'attempts'/'base'/'gpu0').glob('*.json'))
    assert len(attempts) == 1
    assert runtime.read_json(attempts[0])['finished_at'] is None
    resumed = execute_config(config,0,'base',rows,lambda batch:[dict(prediction='x',generated_ids=[],quota=2) for row in batch],lambda:None)
    assert resumed['clean'] is False

def test_base_completion_barrier_does_not_accept_ready_base():
    from internvl_benchmark.worker import base_finished
    assert not base_finished([dict(state='finished',config='base'),dict(state='ready',config='base')])
    assert base_finished([dict(state='ready',config='top_k'),dict(state='finished',config='base')])

def test_resume_rejects_rechecksummed_wrong_row_identity(tmp_path):
    config=dict(output=str(tmp_path),fingerprint='abc',count=2,batch_size=16)
    rows=[dict(row_index=i,sample_id=str(i),quota=2) for i in range(2)]
    execute_config(config,0,'base',rows,lambda batch:[dict(prediction='x',generated_ids=[],quota=2) for row in batch],lambda:None)
    path=next((tmp_path/'batches'/'base'/'gpu0').glob('*.json'))
    record=runtime.read_json(path)
    record.pop('sha256')
    record['predictions'][0]['row_index']=1
    record['sha256']=runtime.identity(record)
    runtime.atomic_json(path,record)
    with pytest.raises(ValueError,match='batch'):
        runtime.committed_batches(config,0,'base',rows)

def test_measurement_sources_cover_execution_but_exclude_progress():
    sources=runtime.measurement_sources()
    for key in ('worker:generate_for_config','worker:execute_config','runtime:batch_plan','runtime:shard_ranges','runtime:committed_batches','cache:_project_native','cache:frame_key'):
        assert key in sources
    assert not any('wait_workers' in key for key in sources)


def test_generation_helper_uses_indices_and_config(monkeypatch):
    import sys
    import types
    from internvl_benchmark.worker import generate_for_config
    observed=[]
    module=types.ModuleType('internvl_benchmark.adapter')
    def generate(adapter,tokenizer,rows,projected,*,topk):
        observed.append((projected,topk))
        return ['result']
    module.generate_batch=generate
    monkeypatch.setitem(sys.modules,'internvl_benchmark.adapter',module)
    assert generate_for_config(None,None,[dict(feature_index=1)],['a','b'],'top_k') == ['result']
    assert observed == [(['b'],True)]

def test_worker_receipt_paths_and_batch_start_time(tmp_path):
    from internvl_benchmark.worker import write_receipt
    config=dict(output=str(tmp_path),fingerprint='abc',count=2,batch_size=16)
    write_receipt(config,'preflight',0,dict(passed=True,cpu_threads=1))
    write_receipt(config,'warmup',0,dict(elapsed_seconds=2),name='base')
    assert runtime.read_json(tmp_path/'preflight'/'gpu0.json')['cpu_threads'] == 1
    assert runtime.read_json(tmp_path/'warmup'/'base'/'gpu0.json')['elapsed_seconds'] == 2
    rows=[dict(row_index=i,sample_id=str(i),quota=2) for i in range(2)]
    updates=[]
    execute_config(config,0,'base',rows,lambda batch:[dict(prediction='x',generated_ids=[],quota=2) for r in batch],lambda:None,updates.append)
    assert updates[0]['batch_started_at'] > 0
    assert updates[-1]['committed_batches'] == 1

def test_progress_snapshot_uses_verified_completed_work_over_stale_status():
    batches=[dict(workload=7,predictions=[{},{}])]
    value=runtime.progress_snapshot(batches,dict(progress={'base':dict(workload=0,samples=0,batches=0)}))
    assert value == dict(workload=7,samples=2,batches=1)

def test_wait_complete_reconnect_initializes_full_bars_without_new_generation(tmp_path,monkeypatch):
    import tqdm.auto
    config=dict(output=str(tmp_path),fingerprint='abc',count=2,batch_size=16,configs=['base','top_k'])
    rows=[dict(row_index=i,sample_id=str(i),quota=2) for i in range(2)]
    inputs=tmp_path/'inputs.jsonl'
    inputs.write_text('\n'.join(json.dumps(row) for row in rows))
    config['artifacts']=dict(inputs_file=str(inputs))
    runtime.atomic_json(tmp_path/'run.json',config)
    for rank in range(2):
        for name in config['configs']:
            execute_config(config,rank,name,rows,lambda batch:[dict(prediction='x',generated_ids=[],quota=2) for row in batch],lambda:None)
        runtime.write_status(config,rank,dict(state='done',progress={'base':dict(workload=0,samples=0,batches=0)}))
    observed=[]
    class Bar:
        def __init__(self,*,total,initial,desc):
            self.n=initial
            observed.append((total,initial))
        def update(self,n):self.n+=n
        def set_description(self,*a,**kw):pass
        def set_postfix(self,*a,**kw):pass
        def close(self):pass
    monkeypatch.setattr(tqdm.auto,'tqdm',Bar)
    runtime.wait_workers(tmp_path/'run.json',poll_interval=0)
    assert observed == [(4,4),(4,4),(8,8)]

def test_wait_shows_preparation_stage_before_generation(tmp_path,monkeypatch):
    import tqdm.auto
    config=dict(output=str(tmp_path),fingerprint='abc',count=2,batch_size=16,configs=['base'])
    rows=[dict(row_index=i,sample_id=str(i),quota=2) for i in range(2)]
    inputs=tmp_path/'inputs.jsonl'
    inputs.write_text('\n'.join(json.dumps(row) for row in rows))
    config['artifacts']=dict(inputs_file=str(inputs))
    runtime.atomic_json(tmp_path/'run.json',config)
    for rank in range(2):
        execute_config(config,rank,'base',rows,lambda batch:[dict(prediction='x',generated_ids=[],quota=2) for row in batch],lambda:None)
        runtime.write_status(config,rank,dict(state='loading',stage='numerical_preflight'))
    observed=[]
    class Bar:
        def __init__(self,*,total,initial=0,desc,**kwargs):
            self.n=initial;self.desc=desc;observed.append(self)
        def update(self,n):self.n+=n
        def set_description(self,*a,**kw):pass
        def set_postfix(self,*a,**kw):pass
        def close(self):pass
    monkeypatch.setattr(tqdm.auto,'tqdm',Bar)
    def finish(_):
        assert observed and observed[0].desc == 'Preparing GPUs'
        for rank in range(2):runtime.write_status(config,rank,dict(state='done'))
    monkeypatch.setattr(runtime.time,'sleep',finish)
    runtime.wait_workers(tmp_path/'run.json',poll_interval=0)

def test_execution_checks_peer_before_each_batch_and_stops(tmp_path):
    config=dict(output=str(tmp_path),fingerprint='abc',count=6,batch_size=1)
    rows=[dict(row_index=i,sample_id=str(i),quota=2) for i in range(6)]
    checks=[]
    def check():
        checks.append(True)
        if len(checks)==2:raise RuntimeError('Peer failed')
    with pytest.raises(RuntimeError,match='Peer failed'):
        execute_config(config,0,'base',rows,lambda batch:[dict(prediction='x',generated_ids=[],quota=2) for row in batch],lambda:None,check_peer=check)
    assert len(runtime.committed_batches(config,0,'base',rows)) == 1


def test_generation_phase_requires_current_gate_attempt(tmp_path):
    config=dict(output=str(tmp_path),configs=['base','top_k'],fingerprint='abc')
    states=[dict(state='ready',config='base',attempt='new') for _ in range(2)]
    runtime.atomic_json(tmp_path/'commands'/'base.json',dict(workers=['old','old'],started_at=3))
    assert runtime.active_generation_phase(config,states) is None
    runtime.atomic_json(tmp_path/'commands'/'base.json',dict(workers=['new','new'],started_at=4))
    assert runtime.active_generation_phase(config,states) == ('base',4)
    for state in states:state.update(config='top_k',stage='warmup',state='finished')
    assert runtime.active_generation_phase(config,states) is None
    runtime.atomic_json(tmp_path/'commands'/'top_k.json',dict(workers=['new','new'],started_at=8))
    for state in states:state['state']='ready'
    assert runtime.active_generation_phase(config,states) == ('top_k',8)


def test_execute_persists_immutable_controller_gate(tmp_path):
    config=dict(output=str(tmp_path),fingerprint='abc',count=2,batch_size=16)
    rows=[dict(row_index=i,sample_id=str(i),quota=2) for i in range(2)]
    result=execute_config(config,0,'base',rows,
        lambda batch:[dict(prediction='x',generated_ids=[],quota=2) for row in batch],lambda:None,
        gate={'started_at':10,'workers':['a','b']})
    assert result['controller_started_at']==10


def test_launch_rejects_mixed_live_cohort_before_spawning(tmp_path,monkeypatch):
    config=dict(output=str(tmp_path),fingerprint='abc',count=2,batch_size=16,configs=['base','top_k'])
    rows=[dict(row_index=i,sample_id=str(i),quota=2) for i in range(2)]
    inputs=tmp_path/'inputs.jsonl';inputs.write_text('\n'.join(json.dumps(r) for r in rows))
    config['artifacts']={'inputs_file':str(inputs)}
    runtime.atomic_json(tmp_path/'run.json',config)
    runtime.atomic_json(tmp_path/'worker0.json',dict(pid=100,rank=0,fingerprint='abc'))
    runtime.atomic_json(tmp_path/'worker1.json',dict(pid=101,rank=1,fingerprint='abc'))
    monkeypatch.setattr(runtime,'validate_run',lambda r:r)
    monkeypatch.setattr(runtime,'pid_alive',lambda p:p==100)
    monkeypatch.setattr(runtime.subprocess,'Popen',lambda *a,**kw:pytest.fail('must not launch mixed cohort'))
    with pytest.raises(RuntimeError,match='one worker|cohort'):
        runtime.launch_workers(tmp_path/'run.json')


def test_completed_child_is_reaped_before_returning_wait(tmp_path,monkeypatch):
    observed=[]
    class Process:
        def wait(self,timeout):observed.append(timeout);return 0
    runtime._PROCESSES[456789]=Process()
    runtime.atomic_json(tmp_path/'worker0.json',{'pid':456789})
    runtime.atomic_json(tmp_path/'worker1.json',{'pid':456790})
    try:
        runtime.reap_completed_workers({'output':str(tmp_path)})
        assert observed
    finally:
        runtime._PROCESSES.pop(456789,None)


def test_run_records_editable_selection_policy_and_rejects_resume_change(tmp_path, monkeypatch):
    from internvl_benchmark import config
    monkeypatch.setattr(config, 'COUNT', 2)
    inputs = tmp_path/'inputs.jsonl'
    inputs.write_text('\n'.join(json.dumps(dict(sample_id=str(i),selection=list(range(32)))) for i in range(2)))
    artifacts = dict(inputs_file=str(inputs), model_identity='fixed')
    path = runtime.prepare_run(tmp_path/'run', artifacts, dict(manifest={}), top_k=32)
    run = runtime.read_json(path)
    assert run['configs'] == ['base', 'top_k']
    assert run['measurement']['top_k'] == run['top_k'] == 32
    with pytest.raises(ValueError, match='identity|selection'):
        runtime.prepare_run(tmp_path/'run', artifacts, dict(manifest={}), top_k=64)
