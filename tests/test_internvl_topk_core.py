import shutil
import numpy as np
import pytest


def test_options_and_schedule():
    from internvl_topk_benchmark.config import validate_options, assignments
    assert validate_options([21,3,7],64,8)==([21,3,7],64,8)
    assert assignments([21,3,7])==[[21,3],[7]]
    assert assignments([9])==[[9]]
    for layers,k,batch in [([],64,8),([1,1],64,8),([24],64,8),([True],64,8),([1],True,8),([1],1537,8),([1],2,0)]:
        with pytest.raises(ValueError):validate_options(layers,k,batch)


def test_global_topk_and_ties():
    from internvl_topk_benchmark.data import topk_indices
    a=np.zeros((2,1536),dtype='f4');a[:,1000]=.3;a[:,300]=.2
    assert topk_indices(a,3).tolist()==[[0,300,1000]]*2
    assert topk_indices(a,1).tolist()==[[1000]]*2
    assert topk_indices(a,1536).tolist()==[list(range(1536))]*2
    a[0,1]=float('nan')
    with pytest.raises(ValueError):topk_indices(a,2)


def test_batches_are_durable_relocatable_and_detect_corruption(tmp_path):
    from internvl_topk_benchmark.state import initialize, read_run, BatchStore
    from internvl_benchmark.store import identity
    rows=[dict(sample_id=str(i),eval_id=i) for i in range(5)]
    run=initialize(tmp_path/'run',dict(batch_size=2,k=64,count=5),rows,[7,3],'measure')
    store=BatchStore(tmp_path/'run',run,7)
    with pytest.raises(ValueError):store.commit(0,[rows[1],rows[0]],{})
    store.commit(0,rows[:2],dict(seconds=1))
    assert store.load(0)['rows']==rows[:2]
    with pytest.raises(ValueError):store.commit(0,rows[:2],{})
    run2=initialize(tmp_path/'run',run['experiment'],rows,[9,7],'auto')
    assert run2['fingerprint']==run['fingerprint']
    with pytest.raises(ValueError):initialize(tmp_path/'run',dict(run['experiment'],k=32),rows,[7],'auto')
    shutil.copytree(tmp_path/'run',tmp_path/'moved')
    moved=read_run(tmp_path/'moved')
    assert BatchStore(tmp_path/'moved',moved,7).load(0)['rows']==rows[:2]
    file=tmp_path/'moved'/'configs'/'layer_07_top_0064'/'batches'/'000000.json'
    file.write_text('{}')
    with pytest.raises(ValueError):BatchStore(tmp_path/'moved',moved,7).load(0)
