import numpy as np
import pytest


@pytest.mark.parametrize('k',[1,32,64,79,1536])
def test_sum24_causal_selection_respects_configured_k(k):
    from internvl_sum24.probing import _selected
    rows=[dict(sample_id='a'),dict(sample_id='b')]
    values=np.zeros((2,1536),dtype='f4');values[:,100]=1
    for kind in ('top','bottom','random'):
        spec=dict(kind=kind,repeat=0)
        selected=_selected(spec,rows,values,k=k)
        assert all(len(s)==k and len(set(s))==k for s in selected)
        assert all(min(s)>=0 and max(s)<1536 for s in selected)


def test_default_sum24_causal_k_is64():
    from internvl_sum24.config import CAUSAL_K
    from internvl_sum24.probing import _selected
    assert CAUSAL_K==64
    assert len(_selected(dict(kind='top'),[dict(sample_id='a')],np.zeros((1,1536),dtype='f4'))[0])==64


def test_causal_k_change_rejected_before_artifacts(tmp_path,monkeypatch):
    from internvl_sum24 import stages
    from internvl_benchmark.store import atomic_json
    atomic_json(tmp_path/'run.json',{})
    monkeypatch.setattr(stages,'read_run',lambda *a,**kw:dict(policy=dict(k=64,batch_size=8,causal_top_k=64)))
    monkeypatch.setattr(stages,'ensure_idle',lambda *a:None)
    monkeypatch.setattr(stages,'_prepare_core',lambda *a,**kw:pytest.fail('resolved artifacts'))
    with pytest.raises(ValueError,match='K/batch'):
        stages.prepare_stage('probing',tmp_path,causal_top_k=32)


@pytest.mark.parametrize('bad',[0,1537,True,3.5,'64'])
def test_causal_k_validated_before_any_download(tmp_path,bad):
    from internvl_sum24.stages import prepare_stage
    with pytest.raises(ValueError,match='CAUSAL_TOP_K'):
        prepare_stage('probing',tmp_path,causal_top_k=bad)


@pytest.mark.parametrize('k',[32,64,77])
def test_sample_journals_use_run_causal_k(tmp_path,k):
    from test_sum24_stage_probing import fixture,Tokenizer
    from internvl_sum24.stage_probing import execute_probing,load_sample
    rows,run,ops,_=fixture();rows=rows[:1];run['policy']['causal_top_k']=k
    selected_calls=[]
    def zero(batch,selected,action):
        selected_calls.append(selected)
        assert all(len(indices)==k for indices in selected)
        return batch
    ops['zero']=zero
    execute_probing(tmp_path,run,0,rows,None,Tokenizer(),[0],tasks=('causal',),operations=ops)
    assert len(selected_calls)==10
    assert len(load_sample(tmp_path,run,'0','condition_random_0_keep')[0]['selected_indices'])==k
