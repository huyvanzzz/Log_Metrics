from pathlib import Path
import pytest
from internvl_benchmark.store import identity, read_json, atomic_json
from internvl_online_pruning.config import METHODS, GENERATION
from internvl_online_pruning.state import initialize, BatchStore

def fixture_run(root):
    rows=[dict(sample_id=str(i),eval_id=i,question='q',answer='a') for i in range(3)]
    exp=dict(count=3,batch_size=2,mapping=identity(rows),methods=list(METHODS))
    return initialize(root,exp,rows,'measure'),rows

def prediction(row,method="mvpruner"):
    return dict(sample_id=row['sample_id'],eval_id=row['eval_id'],question='q',reference='a',prediction='x',generated_ids=[7,92542],generated_length=2,stop_reason='eos',stages=[dict(stage,indices=list(range(stage['keep'])),camera_counts=[min(stage['keep'],256),max(0,stage['keep']-256),0,0,0,0]) for stage in next(m for m in METHODS if m['name']==method)['stages']])

def test_fixed_policy():
    assert [m['name'] for m in METHODS]==['mvpruner','v2drop']
    assert METHODS[0]['stages']==[dict(before=0,keep=256),dict(before=15,keep=64)]
    assert GENERATION['max_new_tokens']==512

def test_transactions_and_corruption(tmp_path):
    run,rows=fixture_run(tmp_path);store=BatchStore(tmp_path,run,'mvpruner')
    store.commit(0,[prediction(r) for r in rows[:2]],dict(attempt='a',seconds=1))
    assert len(store.load(0)['rows'])==2
    with pytest.raises(ValueError):store.commit(0,[prediction(r) for r in rows[:2]],{})
    p=store.folder/'batches/000000.json';value=read_json(p);value['payload']['rows'][0]['prediction']='changed';atomic_json(p,value)
    with pytest.raises(ValueError):store.load(0)

def test_question_mapping_strict_parity():
    from internvl_online_pruning.artifacts import add_question_positions
    render=lambda q:'P'+q+'S'
    class Fast:
        def __call__(self,text,**kwargs):return dict(input_ids=list(map(ord,text)),offset_mapping=[(i,i+1) for i in range(len(text))])
    rows=[dict(question='hi',input_ids=list(map(ord,'PhiS')))]
    assert add_question_positions(rows,'',fast=Fast(),render=render)[0]['question_positions']==[1,2]
    rows[0]['input_ids']=[1]
    with pytest.raises(ValueError,match='parity'):add_question_positions(rows,'',fast=Fast(),render=render)

def test_signatures_detect_mutation(tmp_path):
    from internvl_online_pruning.artifacts import signature,assert_signatures
    file=tmp_path/'model';file.write_text('a')
    receipt=dict(verified_files={str(file):dict(signature=signature(file),sha256='verified')})
    assert_signatures(receipt);file.write_text('longer')
    with pytest.raises(ValueError):assert_signatures(receipt)

def test_rank1_only_schedule_and_report_without_artifacts(tmp_path,monkeypatch):
    import internvl_online_pruning.runtime as runtime
    run,rows=fixture_run(tmp_path)
    store=BatchStore(tmp_path,run,'mvpruner')
    for start in (0,2):store.commit(start,[prediction(r) for r in rows[start:start+2]],dict(attempt='a',seconds=1))
    from internvl_benchmark.store import atomic_jsonl,digest
    atomic_jsonl(store.folder/'predictions.jsonl',store.complete_rows())
    atomic_json(store.folder/'complete.json',dict(fingerprint=store.fingerprint,count=3,predictions_sha256=digest(store.folder/'predictions.jsonl')))
    atomic_json(tmp_path/'execution.json',{})
    monkeypatch.setattr(runtime,'assert_execution',lambda run:None)
    import internvl_online_pruning.artifacts as artifacts
    monkeypatch.setattr(artifacts,'assert_execution_receipt',lambda *args:None)
    monkeypatch.setattr(runtime,'ensure_idle',lambda root:None)
    class Process:
        pid=992344
        def poll(self):return 0
    captured=[]
    monkeypatch.setattr(runtime.subprocess,'Popen',lambda args,**kw:(captured.append(kw['env']['CUDA_VISIBLE_DEVICES']) or Process()))
    monkeypatch.setattr(runtime.tempfile,'gettempdir',lambda:str(tmp_path/'registry'))
    schedule=runtime.launch_workers(tmp_path/'run.json')
    assert schedule['assignments']=={'1':['v2drop']}
    assert captured==['1']

def test_stage_selections_are_checked(tmp_path):
    run,rows=fixture_run(tmp_path);store=BatchStore(tmp_path,run,'mvpruner')
    records=[prediction(r) for r in rows[:2]];records[0]['stages'][0]['indices']=[3,1]
    with pytest.raises(ValueError,match='Stage'):store.commit(0,records,{})

def test_prefetch_reads_only_one_future_batch():
    from internvl_online_pruning.worker import prefetch_batches
    import numpy as np
    rows=[dict(feature_index=i) for i in range(3)]
    cache=[np.zeros((6,256,2048),dtype=np.float16) for _ in rows]
    batches=list(prefetch_batches(rows,cache,[0,2],2))
    assert [b[0] for b in batches]==[0,2]
    assert [len(b[1]) for b in batches]==[2,1]

def execution_fixture(root):
    from internvl_online_pruning.artifacts import signature
    from internvl_benchmark.store import digest
    model=root/'model';cache=root/'cache';model.mkdir();cache.mkdir()
    for path in (model/'weights.safetensors',model/'manifest.json',cache/'manifest.json',cache/'projected.npy',cache/'index.json',root/'test.jsonl',root/'inputs.jsonl'):path.write_text('fixture')
    base=dict(model_id='pinned',revision='a'*40)
    manifest=dict(complete=True,shape=[189,6,256,2048],payload_sha256=digest(cache/'projected.npy'),index_sha256=digest(cache/'index.json'))
    atomic_json(cache/'manifest.json',manifest)
    atomic_json(cache/'index.json',{'frame':0})
    manifest['index_sha256']=digest(cache/'index.json');atomic_json(cache/'manifest.json',manifest)
    atomic_json(model/'manifest.json',dict(identity=dict(base=base),files={'weights.safetensors':digest(model/'weights.safetensors')}))
    hashes={str(path.resolve()):dict(sha256=digest(path),signature=signature(path)) for path in root.rglob('*') if path.is_file()}
    source=dict(model=dict(base=base),merged_files={'weights.safetensors':digest(model/'weights.safetensors')},cache=dict(format='internvl-test-projected-v1',manifest_sha256=digest(cache/'manifest.json'),payload_sha256=manifest['payload_sha256'],index_sha256=manifest['index_sha256']),prepared=digest(root/'test.jsonl'))
    execution=dict(model_dir=str(model),cache_dir=str(cache),cache_receipt=dict(path=str(cache),manifest=manifest,index={'frame':0},signatures={name:[(cache/name).stat().st_size,(cache/name).stat().st_mtime_ns] for name in ('manifest.json','projected.npy','index.json')}),prepared_file=str(root/'test.jsonl'),verified_files=hashes,source_identity=identity(source))
    run=dict(experiment=dict(source=source),inputs_sha256=digest(root/'inputs.jsonl'))
    atomic_json(root/'execution.json',execution);run['execution_sha256']=digest(root/'execution.json')
    return run,execution


def test_execution_receipt_is_bound_to_run_and_referenced_paths(tmp_path):
    from internvl_online_pruning.artifacts import assert_execution_receipt
    from internvl_benchmark.store import digest
    run,execution=execution_fixture(tmp_path)
    assert_execution_receipt(tmp_path,run)
    execution['model_dir']=str(tmp_path/'other_model');atomic_json(tmp_path/'execution.json',execution)
    with pytest.raises(ValueError,match='receipt'):assert_execution_receipt(tmp_path,run)
    run['execution_sha256']=digest(tmp_path/'execution.json')
    with pytest.raises(ValueError,match='verified'):assert_execution_receipt(tmp_path,run)


def test_cache_receipt_payload_identity_cannot_be_retargeted(tmp_path):
    from internvl_online_pruning.artifacts import assert_execution_receipt
    from internvl_benchmark.store import digest
    run,execution=execution_fixture(tmp_path)
    execution['cache_receipt']['manifest']['payload_sha256']='wrong'
    atomic_json(tmp_path/'execution.json',execution);run['execution_sha256']=digest(tmp_path/'execution.json')
    with pytest.raises(ValueError,match='Cache'):assert_execution_receipt(tmp_path,run)

def test_question_span_accepts_exact_offset_overlap_without_changing_ids():
    from internvl_online_pruning.artifacts import add_question_positions
    class Fast:
        def __call__(self,text,**kwargs):return dict(input_ids=[10,20],offset_mapping=[(0,2),(2,4)])
    row=dict(question='hi',input_ids=[10,20],image_positions=[])
    result=add_question_positions([row],'',fast=Fast(),render=lambda q:'P'+q+'S')[0]
    assert result['question_positions']==[0,1]
    assert result['input_ids']==[10,20]


def test_execution_cache_index_cannot_diverge_from_verified_index(tmp_path):
    from internvl_online_pruning.artifacts import assert_execution_receipt
    from internvl_benchmark.store import digest
    run,execution=execution_fixture(tmp_path)
    execution['cache_receipt']['index']={'wrongframe':0}
    atomic_json(tmp_path/'execution.json',execution);run['execution_sha256']=digest(tmp_path/'execution.json')
    with pytest.raises(ValueError,match='Cache'):assert_execution_receipt(tmp_path,run)
