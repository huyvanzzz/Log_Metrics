import numpy as np
import pytest
from smolvlm_topk_benchmark.config import validate_settings, worker_configs, active_workers, config_layer
from smolvlm_topk_benchmark.data import topk_indices
from smolvlm_topk_benchmark.state import initialize_run,read_run,write_selection,load_selection,save_batch,finalize_config,validate_result
from test_topk_state import samples,predictions

@pytest.mark.parametrize('bad',[True,0,385,1.5])
def test_invalid_k(bad):
    with pytest.raises(ValueError): validate_settings({'top_k':bad,'layer_indices':[0]})


def test_duplicate_identity_budget_must_match_settings(tmp_path):
    settings=validate_settings({'top_k':16,'layer_indices':[9]})
    with pytest.raises(ValueError,match='budget'):
        initialize_run(tmp_path,{'batch_size':64,'k':32,'settings':settings},samples(2),{})

def test_custom_registry():
    s=validate_settings({'top_k':16,'layer_indices':[9,10,11,15,16,17,21,22,23,27]})
    assert worker_configs('custom',0,settings=s)==('layer_09','layer_10','layer_11','layer_15','layer_16')
    assert worker_configs('custom',1,settings=s)==('layer_17','layer_21','layer_22','layer_23','layer_27')
    one=validate_settings({'top_k':32,'layer_indices':[29]})
    assert active_workers('custom',settings=one)==(0,)
    assert config_layer('layer_29',{'identity':{'settings':one}})==29

@pytest.mark.parametrize('layers',[[],[1,1],[True],[30],[-1],[1.5]])
def test_invalid_layers(layers):
    with pytest.raises(ValueError): validate_settings({'top_k':16,'layer_indices':layers})

@pytest.mark.parametrize('k',[16,32,384])
def test_dynamic_roundtrip(tmp_path,k):
    settings=validate_settings({'top_k':k,'layer_indices':[29]})
    run=read_run(initialize_run(tmp_path,{'batch_size':64,'settings':settings},samples(2),{}))
    a=np.tile(np.arange(k,dtype=np.uint16),(2,1));p=a.astype(np.int32)
    write_selection(run,'layer_29',a,p)
    assert load_selection(run,'layer_29')[0].shape==(2,k)
    save_batch(run,'layer_29',0,predictions(samples(2)))
    result=finalize_config(run,'layer_29')
    assert validate_result(result)[0]['k']==k
    with pytest.raises(ValueError):
        initialize_run(tmp_path,{'batch_size':64,'settings':validate_settings({'top_k':1,'layer_indices':[29]})},samples(2),{})

@pytest.mark.parametrize('bad',[True,1.5,0,385])
def test_topk_strict_k(bad):
    with pytest.raises(ValueError):topk_indices(np.zeros((2,384),np.float32),bad)

def test_all_native_layers_and_assignment_integrity():
    for i in range(30):
        s=validate_settings({'top_k':1,'layer_indices':[i]})
        assert config_layer(f'layer_{i:02d}',{'identity':{'settings':s}})==i
    s=validate_settings({'top_k':16,'layer_indices':[0,29]})
    s['worker_assignment']['0']=['layer_29']
    with pytest.raises(ValueError,match='assignment'):validate_settings(s)


def test_selection_checksum_and_budget_rejection(tmp_path):
    settings=validate_settings({'top_k':16,'layer_indices':[4]})
    run=read_run(initialize_run(tmp_path,{'batch_size':64,'settings':settings},samples(2),{}))
    a=np.tile(np.arange(16,dtype=np.uint16),(2,1));p=a.astype(np.int32)
    with pytest.raises(ValueError):write_selection(run,'layer_04',a[:,:15],p[:,:15])
    with pytest.raises(ValueError):write_selection(run,'layer_05',a,p)
    write_selection(run,'layer_04',a,p)
    path=tmp_path/'configs/layer_04/selection.npy'
    values=np.load(path,mmap_mode='r+');values[0,0]=1;values.flush();del values
    with pytest.raises(ValueError,match='hash'):load_selection(run,'layer_04')

@pytest.mark.parametrize('k',[1,16,32,384])
def test_stable_topk_reference(k):
    values=np.zeros((2,384),np.float32)
    values[0,17:21]=.1
    actual=topk_indices(values,k)
    expected=np.array([sorted(sorted(range(384),key=lambda j:(-float(row[j]),j))[:k]) for row in values],dtype=np.uint16)
    np.testing.assert_array_equal(actual,expected)
