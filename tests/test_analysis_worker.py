import numpy as np
import pytest
from internvl_analysis.storage import Journal

def config(tmp_path,kind):
    return dict(kind=kind,output=str(tmp_path),fingerprint='fixture',count=5,layers=list(range(24)),visual_tokens=1536,shards=2)


def test_custom_batch_worker_and_reporting_agree_and_resume(tmp_path):
    from internvl_analysis.worker import execute_batches
    from internvl_analysis.reporting import _batches
    c=dict(config(tmp_path,'prompt'),batch_size=2)
    rows=[dict(sample_id=str(i),feature_index=i) for i in range(5)]
    sizes=[]
    def collect(model,batch,**kwargs):
        sizes.append(batch['size'])
        return np.zeros((batch['size'],24,1536),np.float32)
    ops=dict(fuse=lambda m,r,p:dict(size=len(r)),prompt=collect)
    execute_batches(c,0,rows,None,None,[0]*5,operations=ops)
    execute_batches(c,0,rows,None,None,[0]*5,operations=ops)
    assert sizes==[2,1]
    assert [len(ids) for ids,key in _batches(c)]==[2,1,2]


@pytest.mark.parametrize('size',[0,-1,True,1.5,'8',None])
def test_invalid_batch_rejected_before_artifacts(tmp_path,size):
    from internvl_analysis.runtime import prepare_run
    with pytest.raises(ValueError,match='positive integer'):
        prepare_run('generated',tmp_path,batch_size=size)


def test_batch_change_rejected_before_artifact_resolution(tmp_path,monkeypatch):
    from internvl_analysis import runtime
    (tmp_path/'run.json').write_text('{"top_k":64}')
    monkeypatch.setattr(runtime,'read_run',lambda p:dict(kind='generated',batch_size=16))
    with pytest.raises(ValueError,match='batch size differs'):
        runtime.prepare_run('generated',tmp_path,batch_size=8,adapter_repo='r',adapter_revision='main')

def test_prompt_commits_resume_without_recollect(tmp_path):
    from internvl_analysis.worker import execute_batches
    c=config(tmp_path,'prompt');rows=[dict(sample_id=str(i),feature_index=i) for i in range(5)];calls=[]
    ops={'fuse':lambda m,r,p:{},'prompt':lambda *a,**k:calls.append(1) or np.zeros((3,24,1536),np.float32)}
    execute_batches(c,0,rows,None,None,[0]*5,operations=ops)
    execute_batches(c,0,rows,None,None,[0]*5,operations=ops)
    assert len(calls)==1

def test_generation_and_conditions_resume_independently(tmp_path):
    from internvl_analysis.worker import execute_batches
    import torch
    c=config(tmp_path,'probing');rows=[dict(sample_id=str(i),feature_index=i) for i in range(5)];counts={'generation':0,'condition':0}
    def gen(*args):
        counts['generation']+=1
        return [dict(sample_id=r['sample_id'],generation_status='valid',generated_ids=[9],response='car') for r in args[2]]
    def prep(*args,**kw):return {'image_positions':torch.arange(1536)[None].expand(3,-1),'inputs_embeds':torch.zeros(3,1536,1),'content_query_positions':[[0]]*3,'prompt_mask':torch.ones(3,1536,dtype=torch.bool)}
    def replay(*a,**kw):return dict(visual=torch.zeros(3,len(kw['layer_ids']),1536),targets={},groups=torch.zeros(3,len(kw['layer_ids']),3),query_count=torch.ones(3,dtype=torch.long))
    def score(*a,**kw):counts['condition']+=1;return torch.full((3,),-1.)
    ops=dict(generate=gen,prepare=prep,replay=replay,score=score,zero=lambda b,s,a:b)
    execute_batches(c,0,rows,None,type('Tok',(),{'all_special_ids':[]})(),[0]*5,operations=ops)
    assert counts=={'generation':1,'condition':27}
    execute_batches(c,0,rows,None,type('Tok',(),{'all_special_ids':[]})(),[0]*5,operations=ops)
    assert counts=={'generation':1,'condition':27}
    journal=Journal(tmp_path/'state','fixture')
    assert journal.load('condition_top_1_remove','batch-000000')[1]['drops'].shape==(3,)

def test_interrupted_condition_resumes_after_committed_condition(tmp_path):
    from internvl_analysis.worker import execute_batches
    import torch
    c=config(tmp_path,'probing');rows=[dict(sample_id=str(i),feature_index=i) for i in range(5)];calls=[]
    records=[dict(sample_id=str(i),generation_status='valid',generated_ids=[9],response='car') for i in range(3)]
    def score(*args):
        calls.append(1)
        if len(calls)==3:raise RuntimeError('interrupted')
        return torch.full((3,),-1.)
    ops=dict(generate=lambda *a:records,prepare=lambda *a,**k:dict(image_positions=torch.arange(1536)[None].expand(3,-1),inputs_embeds=torch.zeros(3,1536,1),content_query_positions=[[0]]*3,prompt_mask=torch.ones(3,1536,dtype=torch.bool)),
        replay=lambda *a,**k:dict(visual=torch.zeros(3,len(k['layer_ids']),1536),groups=torch.zeros(3,len(k['layer_ids']),3),targets={},query_count=torch.ones(3,dtype=torch.long)),score=score,zero=lambda b,s,a:b)
    tok=type('Tok',(),{'all_special_ids':[]})()
    with pytest.raises(RuntimeError,match='interrupted'):execute_batches(c,0,rows,None,tok,[0]*5,operations=ops)
    journal=Journal(tmp_path/'state','fixture')
    assert journal.load('condition_top_1_remove','batch-000000') is not None
    assert journal.load('condition_top_1_keep','batch-000000') is None
    ops['generate']=lambda *a:pytest.fail('generation repeated')
    ops['score']=lambda *a:torch.full((3,),-1.)
    progress=[]
    result=execute_batches(c,0,rows,None,tok,[0]*5,operations=ops,progress=progress.append)
    assert result['work']==result['work_total']==28
    assert progress[-1]['processed']==3

def test_empty_generation_remains_audited_not_replaced(tmp_path):
    from internvl_analysis.worker import execute_batches
    import torch
    c=config(tmp_path,'generated');rows=[dict(sample_id=str(i),feature_index=i) for i in range(5)]
    records=[dict(sample_id=str(i),generation_status='empty',generated_ids=[],response='') for i in range(3)]
    def replay(m,b,queries,**kwargs):
        assert queries==[[],[],[]]
        assert not torch.is_grad_enabled()
        return dict(visual=torch.zeros(3,24,1536),groups=torch.zeros(3,24,3),targets={},query_count=torch.zeros(3,dtype=torch.long))
    ops=dict(generate=lambda *a:records,prepare=lambda *a,**k:dict(content_query_positions=[[],[],[]],prompt_mask=torch.ones(3,3,dtype=torch.bool)),replay=replay)
    execute_batches(c,0,rows,None,type('Tok',(),{'all_special_ids':[]})(),[0]*5,operations=ops)
    meta,arrays=Journal(tmp_path/'state','fixture').load('baseline','batch-000000')
    assert not arrays['valid'].any()
    assert len(meta['audit'])==3
    assert all(r['generation_status']=='empty' for r in meta['audit'])

def test_peer_failure_stops_at_boundary_and_ignores_other_run(tmp_path):
    from internvl_analysis.worker import check_peer_failure
    from internvl_benchmark.store import atomic_json
    atomic_json(tmp_path/'status1.json',dict(state='failed',fingerprint='other',error='old'))
    check_peer_failure(tmp_path,0,'current')
    atomic_json(tmp_path/'status1.json',dict(state='failed',fingerprint='current',error='CUDA out of memory'))
    with pytest.raises(RuntimeError,match='GPU 1 failed: CUDA out of memory'):check_peer_failure(tmp_path,0,'current')

def test_probing_without_localization_captures_only_ranking_layers(tmp_path):
    from internvl_analysis.worker import execute_batches
    from internvl_analysis.config import RANKING_LAYERS
    import torch
    c=config(tmp_path,'probing');rows=[dict(sample_id=str(i),feature_index=i) for i in range(5)];seen=[]
    def replay(m,b,q,**kw):
        seen.append(kw['layer_ids'])
        visual=torch.tensor(kw['layer_ids'],dtype=torch.float32)[None,:,None].expand(3,-1,1536)/100000
        return dict(visual=visual,groups=torch.zeros(3,len(kw['layer_ids']),3),targets={},query_count=torch.ones(3,dtype=torch.long))
    ops=dict(generate=lambda *a:[dict(sample_id=r['sample_id'],generation_status='valid',generated_ids=[9]) for r in a[2]],
        prepare=lambda *a,**kw:dict(image_positions=torch.arange(1536)[None].expand(3,-1),inputs_embeds=torch.zeros(3,1536,1),content_query_positions=[[0]]*3,prompt_mask=torch.ones(3,1536,dtype=torch.bool)),
        replay=replay,score=lambda *a:torch.full((3,),-1.),zero=lambda b,s,a:b)
    execute_batches(c,0,rows,None,type('Tok',(),{'all_special_ids':[]})(),[0]*5,operations=ops)
    assert seen==[list(RANKING_LAYERS)]
    ranking=Journal(tmp_path/'state','fixture').load('baseline','batch-000000')[1]['ranking']
    np.testing.assert_allclose(ranking[0,:,0],np.array(RANKING_LAYERS)/100000)


@pytest.mark.parametrize('k',[0,-1,1537,True,1.5,'64',None])
def test_invalid_top_k_rejected_before_artifacts(tmp_path,k):
    from internvl_analysis.runtime import prepare_run
    with pytest.raises(ValueError,match='top_k'):
        prepare_run('probing',tmp_path,top_k=k)


def test_top_k_change_rejected_without_mutating_run(tmp_path,monkeypatch):
    from internvl_analysis import runtime
    path=tmp_path/'run.json';path.write_text('{}')
    monkeypatch.setattr(runtime,'read_run',lambda p:dict(kind='probing',batch_size=16,top_k=32))
    with pytest.raises(ValueError,match='top_k differs'):
        runtime.prepare_run('probing',tmp_path,top_k=64,adapter_repo='r',adapter_revision='main')
    assert path.read_text()=='{}'


@pytest.mark.parametrize('mode',['auto','plot'])
def test_completed_run_k_mismatch_rejected_before_reuse(tmp_path,mode):
    from internvl_analysis.runtime import resolve_mode,prepare_run
    from internvl_benchmark.store import atomic_json
    atomic_json(tmp_path/'run.json',dict(measurement=dict(policy=dict(k=32))))
    atomic_json(tmp_path/'complete.json',{})
    before=(tmp_path/'run.json').read_bytes()
    with pytest.raises(ValueError,match='top_k differs'):
        resolve_mode(tmp_path,mode,top_k=64)
    with pytest.raises(ValueError,match='top_k differs'):
        prepare_run('probing',tmp_path,mode=mode,top_k=64)
    assert resolve_mode(tmp_path,mode,top_k=32)=='plot'
    assert (tmp_path/'run.json').read_bytes()==before


@pytest.mark.parametrize('k',[True,0,1537,1.5])
def test_resolve_mode_validates_top_k(tmp_path,k):
    from internvl_analysis.runtime import resolve_mode
    with pytest.raises(ValueError,match='top_k'):
        resolve_mode(tmp_path,top_k=k)
