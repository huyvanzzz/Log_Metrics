import numpy as np
import pytest
from internvl_benchmark.store import read_json,atomic_json
from test_internvl_topk_export import export_fixture


def test_sum_axis_and_new_bound():
    from internvl_sum24.data import sum_layers,topk_indices,validate_sum
    a=np.zeros((2,24,1536),dtype='f4');a[:,:,3]=.75;a[:,:,1000]=.25
    total=sum_layers(a)
    assert total.shape==(2,1536) and total.dtype==np.float32
    assert total[0,3]==18 and total[0,1000]==6
    assert topk_indices(total,2).tolist()==[[3,1000]]*2
    validate_sum(total)
    with pytest.raises(ValueError):validate_sum(total*2)
    with pytest.raises(ValueError):sum_layers(a[:,:23])


def test_prompt_reduction_is_readonly_source_and_portable(tmp_path):
    from internvl_sum24.data import prepare_prompt,SumReader
    source=tmp_path/'source';measurement,rows=export_fixture(source)
    before=(source/'manifest.json').read_bytes()
    target=prepare_prompt(source,tmp_path/'prompt',expected_count=3)
    reader=SumReader(target)
    assert reader.array.shape==(3,1536) and reader.samples==rows
    assert reader.metadata['measurement']==measurement
    assert not reader.array.flags.writeable
    assert (source/'manifest.json').read_bytes()==before
    assert prepare_prompt('',target)==target
    with pytest.raises(FileExistsError):prepare_prompt(source,target,mode='measure',expected_count=3)
    (target/'README.md').write_text('corrupt')
    with pytest.raises(ValueError,match='checksum'):SumReader(target)


def test_sum_selection_not_union_of_layer_selections():
    from internvl_sum24.data import sum_layers,topk_indices
    a=np.zeros((1,24,1536),dtype='f4')
    for layer in range(24):a[0,layer,layer]=.5;a[0,layer,100]=.49
    assert topk_indices(sum_layers(a),1).tolist()==[[100]]
    assert 100 not in np.argmax(a,axis=-1)[0]
