from pathlib import Path
import pytest

def test_runtime_exposes_fixed_rank_assignment():
    from internvl_topk_sweep.runtime import _pending_assignments
    configs=[dict(layer=16,k=32,name='a',rank=0),dict(layer=17,k=32,name='b',rank=1)]
    assert _pending_assignments(configs,{'b'})=={'1':[configs[1]]}

def test_worker_prefetch_cpu_and_empty():
    from internvl_topk_sweep.worker import prefetch_batches
    assert list(prefetch_batches([],{},[],8))==[]

def test_execution_tracks_imported_generation():
    from internvl_topk_sweep.runtime import execution_identity
    sources=execution_identity()['sources']
    assert 'internvl_topk_benchmark/generation.py' in sources
    assert 'internvl_topk_benchmark/data.py' in sources

def test_worker_receipt_counts_only_new_rows_and_times_finalization(tmp_path,monkeypatch):
    import numpy as np
    from internvl_topk_sweep import worker
    from internvl_topk_sweep.config import configs
    from internvl_topk_sweep.state import initialize,BatchStore
    from internvl_benchmark.store import identity,read_json
    rows=[dict(sample_id=str(i),eval_id=i,question='q',answer='a',feature_index=i) for i in range(3)]
    options=configs([16],[32]);cfg=options[0]
    exp=dict(count=3,batch_size=2,layer_ids=[16],top_k_values=[32],configs=options,mapping=identity(rows))
    run=initialize(tmp_path,exp,rows,'measure')
    folder=tmp_path/'configs'/cfg['name'];folder.mkdir(parents=True)
    ticks=[0.0]
    monkeypatch.setattr(worker.time,'monotonic',lambda:ticks[0])
    def selection(*a):
        ticks[0]+=7
        return np.zeros((3,32),dtype=np.uint16)
    monkeypatch.setattr(worker,'read_selection',selection)
    monkeypatch.setattr(worker,'prefetch_batches',lambda rows,cache,starts,batch:((i,[]) for i in starts))
    def generate(model,tokenizer,batch,features):
        ticks[0]+=3
        return [dict(prediction='x',generated_ids=[92542],generated_length=1,stop_reason='eos') for r in batch]
    events=[]
    worker.execute_config(tmp_path,run,cfg,rows,None,None,None,'first',generate_fn=generate,progress=lambda **kw:events.append(kw))
    receipt=read_json(tmp_path/'attempts/first'/f"timing_{cfg['name']}.json")
    assert receipt['seconds']==13
    assert receipt['new_processed']==3 and receipt['resumed'] is False
    assert receipt['layer']==16 and receipt['k']==32
    assert events[-1]['stage']=='config_done'
    worker.execute_config(tmp_path,run,cfg,rows,None,None,None,'second',generate_fn=lambda *a:pytest.fail('regenerated committed rows'))
    resumed=read_json(tmp_path/'attempts/second'/f"timing_{cfg['name']}.json")
    assert resumed['new_processed']==0 and resumed['resumed'] is True
    assert len(BatchStore(tmp_path,run,cfg).finalized_rows())==3

def test_resolve_mode_locks_order_even_for_report(tmp_path):
    from internvl_topk_sweep.runtime import resolve_mode
    from internvl_topk_sweep.config import configs
    from internvl_topk_sweep.state import initialize
    from internvl_benchmark.store import identity
    rows=[]
    exp=dict(count=0,batch_size=8,layer_ids=[16,17],top_k_values=[32,128],configs=configs([16,17],[32,128]),mapping=identity(rows))
    initialize(tmp_path,exp,rows,'measure')
    with pytest.raises(ValueError,match='new OUTPUT'):
        resolve_mode(tmp_path,'report',[17,16],[32,128],8)
    with pytest.raises(ValueError,match='new OUTPUT'):
        resolve_mode(tmp_path,'resume',[16,17],[128,32],8)

def test_peer_done_exit_race_is_accepted(tmp_path,monkeypatch):
    from internvl_topk_sweep import worker,runtime
    from internvl_benchmark.store import atomic_json
    atomic_json(tmp_path/'status1.json',dict(attempt='a',state='running'))
    atomic_json(tmp_path/'worker1.json',dict(attempt='a',pid=123))
    def exited(pid):
        atomic_json(tmp_path/'status1.json',dict(attempt='a',state='done'))
        return False
    monkeypatch.setattr(runtime,'pid_alive',exited)
    worker.check_attempt(tmp_path,0,'a')

def test_abort_and_failed_peer_stop_next_batch(tmp_path):
    from internvl_topk_sweep.worker import check_attempt
    from internvl_benchmark.store import atomic_json
    atomic_json(tmp_path/'status1.json',dict(attempt='a',state='failed',error='oom'))
    with pytest.raises(RuntimeError,match='oom'):check_attempt(tmp_path,0,'a')
    atomic_json(tmp_path/'attempts/a/abort.json',dict(error='controller'))
    with pytest.raises(RuntimeError,match='controller'):check_attempt(tmp_path,0,'a')

def test_timing_failure_does_not_publish_completion(tmp_path,monkeypatch):
    import numpy as np
    from internvl_topk_sweep import worker
    from internvl_topk_sweep.config import configs
    from internvl_topk_sweep.state import initialize
    from internvl_benchmark.store import identity
    rows=[dict(sample_id='x',eval_id=0,question='q',answer='a',feature_index=0)]
    cfg=configs([16],[32])[0]
    exp=dict(count=1,batch_size=8,layer_ids=[16],top_k_values=[32],configs=[cfg],mapping=identity(rows))
    run=initialize(tmp_path,exp,rows,'measure')
    folder=tmp_path/'configs'/cfg['name'];folder.mkdir(parents=True)
    monkeypatch.setattr(worker,'read_selection',lambda *a:np.zeros((1,32),dtype=np.uint16))
    monkeypatch.setattr(worker,'prefetch_batches',lambda rows,cache,starts,batch:((i,[]) for i in starts))
    real=worker.atomic_json
    def write(path,value):
        if Path(path).name.startswith('timing_'):raise OSError('disk full')
        return real(path,value)
    monkeypatch.setattr(worker,'atomic_json',write)
    generate=lambda *a:[dict(prediction='x',generated_ids=[92542],generated_length=1,stop_reason='eos')]
    with pytest.raises(OSError,match='disk full'):
        worker.execute_config(tmp_path,run,cfg,rows,None,None,None,'failed',generate_fn=generate)
    assert not (folder/'complete.json').exists()
    monkeypatch.setattr(worker,'atomic_json',real)
    worker.execute_config(tmp_path,run,cfg,rows,None,None,None,'retry',generate_fn=lambda *a:pytest.fail('regenerated'))
    assert (folder/'complete.json').exists()


@pytest.mark.parametrize('fail',[False,True])
def test_worker_loads_once_and_finishes_configs_sequentially(tmp_path,monkeypatch,fail):
    import time
    import torch
    import transformers
    import internvl_benchmark.adapter as adapter
    import internvl_benchmark.cache as cache
    from internvl_topk_sweep import worker,runtime,artifacts,preflight
    from internvl_topk_sweep.config import configs
    from internvl_topk_sweep.state import initialize
    from internvl_benchmark.store import atomic_json,identity,read_json
    rows=[dict(sample_id='x',eval_id=0)]
    cs=configs([16],[32,128,256]);exp=dict(count=1,batch_size=8,layer_ids=[16],top_k_values=[32,128,256],configs=cs,mapping=identity(rows))
    initialize(tmp_path,exp,rows,'measure')
    atomic_json(tmp_path/'attempts/a/schedule.json',dict(assignments={'0':cs},created_at=time.time()))
    calls=[]
    class Model:
        def eval(self):return self
        def requires_grad_(self,x):return self
        def gradient_checkpointing_disable(self):calls.append('checkpointing_off')
    model=Model()
    monkeypatch.setattr(runtime,'assert_execution',lambda *a:None)
    monkeypatch.setattr(artifacts,'assert_execution_receipt',lambda *a:dict(model_dir='model',cache_receipt={}))
    monkeypatch.setattr(adapter,'load_llm',lambda *a:calls.append('load') or model)
    monkeypatch.setattr(adapter,'build_adapter',lambda m:calls.append('adapter') or m)
    monkeypatch.setattr(cache,'CacheReader',lambda *a:None)
    monkeypatch.setattr(transformers.AutoTokenizer,'from_pretrained',lambda *a,**k:None)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'set_device',lambda *a:None)
    monkeypatch.setattr(torch.cuda,'get_device_name',lambda:'fixture')
    def probe(m,t,rows,cache,assigned,loader,batch,progress):
        assert m is model and assigned==cs
        calls.append('preflight');atomic_json(tmp_path/'attempts/a/go.json',{})
        return {'passed':True}
    monkeypatch.setattr(preflight,'numerical_preflight',probe)
    def execute(root,run,config,rows,m,*args,**kwargs):
        assert m is model
        position=cs.index(config)
        assert read_json(tmp_path/'status0.json')['completed_configs']==[c['name'] for c in cs[:position]]
        calls.append(config['name'])
        if fail:raise torch.OutOfMemoryError('fixture OOM')
    monkeypatch.setattr(worker,'execute_config',execute)
    if fail:
        with pytest.raises(torch.OutOfMemoryError):worker.run_worker(tmp_path,0,'a')
    else:worker.run_worker(tmp_path,0,'a')
    assert calls[:4]==['load','checkpointing_off','adapter','preflight']
    assert calls[4:]==[c['name'] for c in (cs[:1] if fail else cs)]
    assert read_json(tmp_path/'status0.json')['state']==('failed' if fail else 'done')


def test_controller_rank1_only_resume_and_reconnect(tmp_path,monkeypatch):
    from internvl_topk_sweep import runtime,artifacts
    from internvl_topk_sweep.config import configs
    from internvl_topk_sweep.state import initialize
    from internvl_benchmark.store import identity
    cs=configs([16,17],[32,128,256]);rows=[]
    initialize(tmp_path,dict(count=0,batch_size=8,layer_ids=[16,17],top_k_values=[32,128,256],configs=cs,mapping=identity(rows)),rows,'measure')
    (tmp_path/'execution.json').write_text('{}')
    monkeypatch.setattr(runtime,'assert_execution',lambda *a:None)
    monkeypatch.setattr(runtime,'ensure_idle',lambda *a:None)
    monkeypatch.setattr(runtime,'_complete',lambda root,run,c:c['rank']==0)
    monkeypatch.setattr(artifacts,'assert_execution_receipt',lambda *a:None)
    launched=[]
    class Process:
        pid=123456789
        def poll(self):return None
    def start(*args,**kwargs):launched.append(kwargs['env']['CUDA_VISIBLE_DEVICES']);return Process()
    monkeypatch.setattr(runtime.subprocess,'Popen',start)
    monkeypatch.setattr(runtime,'pid_alive',lambda pid:True)
    monkeypatch.setattr(runtime.tempfile,'gettempdir',lambda:str(tmp_path/'registry'))
    first=runtime.launch_workers(tmp_path/'run.json')
    assert first['assignments']=={'1':cs[3:]} and launched==['1']
    assert runtime.launch_workers(tmp_path/'run.json')==first and launched==['1']
    runtime._PROCESSES.pop(Process.pid,None)


def test_progress_does_not_reuse_previous_config_clock():
    from internvl_topk_sweep.runtime import production_progress_key
    old=dict(stage='config_prepare',config='second',remaining=100,production_started_at=10.)
    assert production_progress_key(old) is None
    fresh=dict(old,stage='generation',remaining=20,production_started_at=50.)
    assert production_progress_key(fresh)==('second',50.)
    assert production_progress_key(dict(fresh,remaining=None)) is None
