import numpy as np
import pytest
from internvl_benchmark.store import atomic_jsonl,identity,digest


def setup_run(tmp_path,monkeypatch):
    from internvl_prompt_mean import runtime
    rows=[dict(sample_id=str(i),eval_id=i,row_index=i,feature_index=0,input_ids=[1,5,8],image_positions=[1]) for i in range(3)]
    measurement=dict(model={'base':{}},merged_files={},prepared='p',cache='c',mapping=identity(rows),policy={'query':'mean_all_valid_nonvisual_native_prompt'})
    monkeypatch.setattr(runtime,'resolve_inputs',lambda *a,**k:(rows,measurement,dict(model_dir='m',cache_receipt=dict(path='c'),prepared_file='p')))
    monkeypatch.setattr(runtime,'sources',lambda:{})
    monkeypatch.setattr(runtime,'_signatures',lambda e:{})
    monkeypatch.setattr(runtime,'_locations_unchanged',lambda e:True)
    return runtime,rows


def test_commit_resume_and_export_sumreader(tmp_path,monkeypatch):
    runtime,rows=setup_run(tmp_path,monkeypatch)
    path=runtime.prepare_prompt(tmp_path,batch_size=2)
    run=runtime.read_run(path)
    assert [len(runtime.assigned(run,r)) for r in (0,1)]==[2,1]
    for rank in (0,1):
        own=runtime.assigned(run,rank)
        runtime.commit(path,rank,0,own,np.full((len(own),1536),.005,dtype='f4'),[2]*len(own))
    folder=runtime.finalize_prompt(path)
    from internvl_sum24.data import SumReader
    reader=SumReader(folder)
    assert reader.array.shape==(3,1536)
    assert reader.metadata['measurement']['policy']['query']=='mean_all_valid_nonvisual_native_prompt'
    assert runtime.finalize_prompt(path)==folder
    assert runtime.prepare_prompt(tmp_path,batch_size=2)==path
    with pytest.raises(ValueError,match='batch'):
        runtime.prepare_prompt(tmp_path,batch_size=1)


def test_corrupt_batch_is_rejected(tmp_path,monkeypatch):
    runtime,rows=setup_run(tmp_path,monkeypatch)
    path=runtime.prepare_prompt(tmp_path,batch_size=2)
    run=runtime.read_run(path);own=runtime.assigned(run,0)
    runtime.commit(path,0,0,own,np.zeros((len(own),1536),dtype='f4'),[2]*len(own))
    target=next((path.parent/'shards').rglob('*.npz'));target.write_bytes(b'bad')
    with pytest.raises(ValueError,match='checksum'):runtime.load_batch(path,0,0)


def test_wrong_shape_or_renormalized_export_not_silently_reused(tmp_path,monkeypatch):
    runtime,rows=setup_run(tmp_path,monkeypatch)
    path=runtime.prepare_prompt(tmp_path,batch_size=2)
    with pytest.raises(ValueError):runtime.commit(path,0,0,[0,1],np.ones((2,1536),dtype='f4'),[2,2])



def test_completed_measurement_skips_gpu_and_paths_not_semantic(tmp_path,monkeypatch):
    runtime,rows=setup_run(tmp_path,monkeypatch)
    path=runtime.prepare_prompt(tmp_path,batch_size=2)
    run=runtime.read_run(path)
    for rank in (0,1):
        own=runtime.assigned(run,rank);runtime.commit(path,rank,0,own,np.zeros((len(own),1536),dtype='f4'),[2]*len(own))
    monkeypatch.setattr(runtime.subprocess,'Popen',lambda *a,**k:pytest.fail('Completed measurement launched GPU'))
    runtime.launch_workers(path);runtime.wait_workers(path)
    changed=runtime.prepare_prompt(tmp_path,batch_size=2,merged_model_input='new_location')
    assert runtime.read_run(changed)['fingerprint']==run['fingerprint']


def test_batch_operations_reuse_validated_run(tmp_path,monkeypatch):
    runtime,rows=setup_run(tmp_path,monkeypatch)
    path=runtime.prepare_prompt(tmp_path,batch_size=2);run=runtime.read_run(path)
    monkeypatch.setattr(runtime,'read_run',lambda *a,**k:pytest.fail('Perbatch reread/hash mapping'))
    own=runtime.assigned(run,0)
    runtime.commit(path,0,0,own,np.zeros((2,1536),dtype='f4'),[2,2],run=run)
    assert runtime.load_batch(path,0,0,run=run) is not None

def test_reconnect_accepts_one_done_worker(monkeypatch,tmp_path):
    from internvl_compact_checks import runtime as shared
    runtime,rows=setup_run(tmp_path,monkeypatch)
    path=runtime.prepare_prompt(tmp_path,batch_size=2)
    root=path.parent
    runtime.atomic_json(root/'attempt.json',dict(id='a'))
    for rank,pid in ((0,10),(1,11)):
        runtime.atomic_json(root/f'worker{rank}.json',dict(rank=rank,pid=pid,attempt='a'))
        runtime.atomic_json(root/f'status{rank}.json',dict(attempt='a',state='done' if rank==0 else 'running'))
    monkeypatch.setattr(shared,'pid_alive',lambda pid:pid==11)
    monkeypatch.setattr(runtime.subprocess,'Popen',lambda *a,**k:pytest.fail('must reconnect'))
    runtime.launch_workers(path)

