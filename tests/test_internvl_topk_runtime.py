import ast
import json
from pathlib import Path
import pytest
from internvl_benchmark.store import atomic_json


def test_invalid_settings_fail_before_artifact_work(tmp_path):
    from internvl_topk_benchmark.runtime import prepare_run
    with pytest.raises(ValueError,match='LAYER_IDS'):prepare_run(tmp_path,layer_ids=[])
    assert not (tmp_path/'run.json').exists()


def test_launch_assigns_ceil_configs_keeps_one_model_process_per_gpu(tmp_path,monkeypatch):
    from internvl_topk_benchmark import runtime
    from internvl_topk_benchmark.state import initialize
    run=initialize(tmp_path,dict(k=64,batch_size=8,count=1),[dict(sample_id='a',eval_id=0)],[10,15,21],'measure')
    atomic_json(tmp_path/'requested.json',dict(layers=[10,15,21]))
    atomic_json(tmp_path/'execution.json',{})
    monkeypatch.setattr(runtime,'assert_execution',lambda r:None)
    monkeypatch.setattr(runtime,'ensure_idle',lambda p:None)
    monkeypatch.setattr(runtime.tempfile,'gettempdir',lambda:str(tmp_path/'registry'))
    calls=[]
    class Process:
        def __init__(self,pid):self.pid=pid
        def poll(self):return None
    def launch(command,**kwargs):
        calls.append((command,kwargs));return Process(11000+len(calls))
    monkeypatch.setattr(runtime.subprocess,'Popen',launch)
    schedule=runtime.launch_workers(tmp_path/'run.json')
    assert schedule['assignments']==[[10,15],[21]]
    assert len(calls)==2
    assert [k['env']['CUDA_VISIBLE_DEVICES'] for c,k in calls]==['0','1']
    assert all('internvl_topk_benchmark.worker' in c for c,k in calls)
    assert all(Path(k['cwd'])==Path(runtime.__file__).resolve().parents[1] for c,k in calls)
    assert runtime.launch_workers(tmp_path/'run.json')==schedule
    assert len(calls)==2
    atomic_json(tmp_path/'requested.json',dict(layers=[9]))
    with pytest.raises(RuntimeError,match='live schedule'):runtime.launch_workers(tmp_path/'run.json')
    for pid in (11001,11002):runtime._PROCESSES.pop(pid,None)


@pytest.mark.parametrize('state,alive',[('done',False),('failed',False)])
def test_wait_complete_exit_race_and_failure_log(tmp_path,monkeypatch,state,alive):
    from internvl_topk_benchmark import runtime
    from internvl_topk_benchmark.state import initialize
    initialize(tmp_path,dict(k=64,batch_size=8,count=1),[dict(sample_id='a',eval_id=0)],[3],'measure')
    atomic_json(tmp_path/'active.json',dict(id='a',assignments=[[3]]))
    atomic_json(tmp_path/'status0.json',dict(attempt='a',state=state,completed_layers=[3],error='OOM',heartbeat=__import__('time').time()))
    atomic_json(tmp_path/'worker0.json',dict(pid=123,log='worker.log'))
    monkeypatch.setattr(runtime,'pid_alive',lambda pid:alive)
    if state=='failed':
        with pytest.raises(RuntimeError,match='OOM.*worker.log'):runtime.wait_workers(tmp_path/'run.json')
    else:runtime.wait_workers(tmp_path/'run.json')


def test_notebook_matches_builder_and_exposes_configuration():
    from scripts.build_internvl_topk_notebook import make_notebook
    notebook=make_notebook()
    assert notebook==json.loads(Path('notebooks/kaggle_internvl_attention_topk_benchmark.ipynb').read_text(encoding='utf-8'))
    code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    assert 'LAYER_IDS = []' in code and 'TOP_K = 64' in code and 'BATCH_SIZE = 8' in code
    assert 'internvl_topk_benchmark' in code and 'wait_workers' in code
    for cell in notebook['cells']:
        if cell['cell_type']=='code':
            ast.parse(''.join(cell['source']));assert cell['outputs']==[] and cell['execution_count'] is None


def test_done_gpu_may_have_old_heartbeat_while_sibling_finishes(tmp_path,monkeypatch):
    from internvl_topk_benchmark import runtime
    from internvl_topk_benchmark.state import initialize
    import time
    initialize(tmp_path,dict(k=64,batch_size=8,count=1),[dict(sample_id='a',eval_id=0)],[3,9],'measure')
    atomic_json(tmp_path/'active.json',dict(id='a',assignments=[[3],[9]]))
    atomic_json(tmp_path/'status0.json',dict(attempt='a',state='done',completed_layers=[3],heartbeat=time.time()-1000))
    atomic_json(tmp_path/'status1.json',dict(attempt='a',state='running',completed_layers=[],heartbeat=time.time()))
    for r in (0,1):atomic_json(tmp_path/f'worker{r}.json',dict(pid=123+r,log=f'worker{r}.log'))
    monkeypatch.setattr(runtime,'pid_alive',lambda pid:pid==124 and __import__('internvl_benchmark.store',fromlist=['read_json']).read_json(tmp_path/'status1.json')['state']!='done')
    monkeypatch.setattr(runtime.time,'sleep',lambda seconds:atomic_json(tmp_path/'status1.json',dict(attempt='a',state='done',completed_layers=[9],heartbeat=time.time())))
    runtime.wait_workers(tmp_path/'run.json')


def test_source_guard_detects_topk_process_without_importing_runtime(tmp_path,monkeypatch):
    from scripts import kaggle_source_setup as setup
    registry=tmp_path/'internvl-topk-processes';registry.mkdir()
    atomic_json(registry/'worker-1.json',dict(pid=18000))
    monkeypatch.setattr(setup.tempfile,'gettempdir',lambda:str(tmp_path))
    monkeypatch.setattr(setup.os,'kill',lambda *a:None)
    with pytest.raises(RuntimeError,match='worker'):setup.ensure_no_workers([])


def test_abrupt_peer_exit_stops_boundary_but_done_peer_is_valid(tmp_path,monkeypatch):
    from internvl_topk_benchmark.worker import check_attempt
    from internvl_topk_benchmark import runtime
    atomic_json(tmp_path/'status1.json',dict(attempt='a',state='running'))
    atomic_json(tmp_path/'worker1.json',dict(attempt='a',pid=123))
    monkeypatch.setattr(runtime,'pid_alive',lambda pid:False)
    with pytest.raises(RuntimeError,match='exited'):check_attempt(tmp_path,0,'a')
    atomic_json(tmp_path/'status1.json',dict(attempt='a',state='done'))
    check_attempt(tmp_path,0,'a')
    atomic_json(tmp_path/'attempts/a/abort.json',dict(error='GPU disappeared'))
    with pytest.raises(RuntimeError,match='GPU disappeared'):check_attempt(tmp_path,0,'a')
