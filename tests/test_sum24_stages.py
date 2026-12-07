import pytest
from internvl_benchmark.store import atomic_json, identity


def test_stage_progress_excludes_setup_and_other_work():
    from internvl_sum24.stages import progress_view
    assert progress_view(dict(stage='preflight',processed=0),100,now=100)['elapsed'] is None
    state=dict(stage='benchmark',processed=20,initial_processed=0,production_started=100,work=900)
    view=progress_view(state,100,now=120)
    assert view==dict(processed=20,elapsed=20,eta=80)
    state.update(processed=80,initial_processed=60)
    assert progress_view(state,100,now=120)['eta']==20


def test_select_probe_rows_exact_localization_subset():
    from internvl_sum24.stages import select_probe_rows
    rows=[dict(sample_id=str(i),localization_targets={'with_coordinates':([{}] if i<2 else []),'without_coordinates':([{}] if i==2 else [])}) for i in range(5)]
    assert len(select_probe_rows(rows,('localization',)))==3
    assert select_probe_rows(rows,('causal',))==rows
    assert select_probe_rows(rows,('causal','localization'))==rows
    with pytest.raises(ValueError): select_probe_rows(rows,('benchmark',))


def test_frozen_dataset_selection_counts_and_order():
    from pathlib import Path
    from internvl_benchmark.store import read_jsonl
    from internvl_sum24.stages import select_probe_rows
    folder=Path(__file__).resolve().parents[1]/'data/drivelm_attention_v1'
    rows=read_jsonl(folder/'causal.jsonl');lookup={r['sample_id']:r for r in rows}
    for row in rows:row['localization_targets']={}
    for partition,count,targets in (('with_coordinates',749,749),('without_coordinates',210,652)):
        records=read_jsonl(folder/f'localization_{partition}.jsonl')
        assert len(records)==count and sum(len(r['targets']) for r in records)==targets
        for record in records:lookup[record['sample_id']]['localization_targets'][partition]=record['targets']
    assert len(select_probe_rows(rows,('causal',)))==2581
    local=select_probe_rows(rows,('localization',))
    assert len(local)==959 and len({r['sample_id'] for r in local})==959
    assert [r['eval_id'] for r in local]==sorted(r['eval_id'] for r in local)


def test_launch_stage_benchmark_never_reads_probing(tmp_path,monkeypatch):
    from internvl_sum24 import stages
    run=dict(fingerprint='fp',policy=dict(test_count=3,batch_size=2))
    monkeypatch.setattr(stages,'read_run',lambda *a,**kw:run)
    monkeypatch.setattr(stages,'ensure_idle',lambda *a:None)
    monkeypatch.setattr(stages,'stage_complete',lambda *a,**kw:False)
    monkeypatch.setattr(stages,'config_complete',lambda *a:False)
    monkeypatch.setattr(stages,'validate_selection',lambda *a:None)
    monkeypatch.setattr(stages,'probe_rows',lambda *a:pytest.fail('benchmark read filtered data'))
    monkeypatch.setattr(stages.tempfile,'gettempdir',lambda:str(tmp_path/'registry'))
    atomic_json(tmp_path/'execution.json',{})
    calls=[]
    class Process:
        def __init__(self,pid):self.pid=pid
        def poll(self):return None
    def spawn(command,**kw):calls.append((command,kw));return Process(40000+len(calls))
    monkeypatch.setattr(stages.subprocess,'Popen',spawn)
    try:
        schedule=stages.launch_stage(tmp_path,'benchmark')
        assert schedule['participants']==[0,1] and schedule['assignments']==['top_k','base']
        assert [c[1]['env']['CUDA_VISIBLE_DEVICES'] for c in calls]==['0','1']
    finally:
        for pid in (40001,40002): stages._PROCESSES.pop(pid,None)


def test_v2_rejects_legacy_root_and_corrupt_run(tmp_path):
    from internvl_sum24.stages import read_run,SCHEMA
    atomic_json(tmp_path/'run.json',dict(schema='internvl-sum24-workflow-v1'))
    with pytest.raises(ValueError,match='v2'):read_run(tmp_path)
    core=dict(schema=SCHEMA,files={},policy={});core['fingerprint']=identity(core)
    atomic_json(tmp_path/'run.json',core)
    assert read_run(tmp_path)==core
    core['policy']={'k':64};atomic_json(tmp_path/'run.json',core)
    with pytest.raises(ValueError,match='identity'):read_run(tmp_path)


def test_stage_report_mode_never_resolves_artifacts(tmp_path,monkeypatch):
    from internvl_sum24 import stages
    monkeypatch.setattr(stages,'read_run',lambda *a,**kw:dict(policy=dict(k=64,batch_size=8,causal_top_k=64)))
    monkeypatch.setattr(stages,'ensure_idle',lambda *a:None)
    monkeypatch.setattr(stages,'stage_complete',lambda *a,**kw:True)
    atomic_json(tmp_path/'run.json',{})
    monkeypatch.setattr(stages,'_prepare_core',lambda *a,**kw:pytest.fail('report resolved model/cache'))
    assert stages.prepare_stage('benchmark',tmp_path,mode='report')==tmp_path/'run.json'
