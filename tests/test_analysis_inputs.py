import numpy as np
import pytest


def test_native_inputs_all_split_cache_mapping_and_literal_prompt(tmp_path):
    from internvl_analysis.inputs import tokenize_rows, select_rows
    from internvl_benchmark.cache import frame_key, CAMERAS
    class Tokenizer:
        def __call__(self,text,**kw):
            assert 'ANSWER_SECRET' not in text
            return dict(input_ids=[1]+[92546]*1536+[9,7])
        def decode(self,ids,**kw):return 'suffix'
    rows=[dict(sample_id=f'test-{i}',eval_id=i,question='what?',answer='ANSWER_SECRET',
               camera_paths={c:f'{i}/{c}.jpg' for c in CAMERAS}) for i in range(4)]
    index={frame_key(r['camera_paths']):100+i for i,r in enumerate(rows)}
    prepared=tokenize_rows(rows,Tokenizer(),lambda q:'native '+q,index)
    assert prepared[0]['feature_index']==100 and prepared[0]['query_position']==1538
    assert prepared[0]['input_ids'][-1]==7 and len(prepared[0]['image_positions'])==1536
    chosen=select_rows(prepared,'generated',generated_count=2)
    assert [r['sample_id'] for r in chosen]==[r['sample_id'] for r in select_rows(prepared,'generated',generated_count=2)]
    with pytest.raises(ValueError,match='cache'):tokenize_rows(rows,Tokenizer(),lambda q:q,{})


def test_causal_formula_random_and_condition_count():
    from internvl_analysis.measurement import condition_specs, relative_drop, random_indices, stable_indices
    assert len(condition_specs())==26
    assert relative_drop(-2,-2)==0 and relative_drop(-2,-1)<0
    assert len(random_indices('test-0'))==3
    assert len(set(random_indices('test-0')[0]))==64
    assert random_indices('test-0')==random_indices('test-0')
    assert stable_indices(np.zeros(1536),32)==list(range(32))


def test_missing_adapter_stops_before_any_download(tmp_path,monkeypatch):
    from internvl_analysis.runtime import prepare_run
    monkeypatch.setattr('internvl_benchmark.artifacts.resolve_artifacts',lambda *a,**k:pytest.fail('Downloaded without adapter'))
    with pytest.raises(ValueError,match='ADAPTER_REPO'):
        prepare_run('prompt',tmp_path)


def test_dynamic_selection_counts_and_global_seed():
    from internvl_analysis.measurement import selected_for_condition, random_indices
    import random
    rows=[dict(sample_id='sample')];scores=np.arange(1536)[None,None,:].repeat(5,axis=1)
    for k in (32,64,17):
        for kind in ('top','bottom','random'):
            spec=dict(kind=kind,layer=1,repeat=0)
            result=selected_for_condition(spec,rows,scores,top_k=k)[0]
            assert len(result)==len(set(result))==k
            if kind=='top':assert result==list(range(1535,1535-k,-1))
            if kind=='bottom':assert result==list(range(k))
        expected=random_indices('sample',k=k)
        random.seed(9);np.random.seed(55)
        assert random_indices('sample',k=k)==expected
