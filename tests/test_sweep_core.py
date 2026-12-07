import json
from types import SimpleNamespace
import numpy as np
import pytest


def test_order_fixed_gpu_and_options():
    from internvl_topk_sweep.config import validate_options, configs, assignments
    assert validate_options([16,17],[32,128,256],8)==([16,17],[32,128,256],8)
    cs=configs([16,17],[32,128,256])
    assert [(c['layer'],c['k'],c['rank']) for c in cs]==[(l,k,r) for r,l in enumerate([16,17]) for k in [32,128,256]]
    assert assignments([16,17],[32,128,256],[cs[-1]['name']])=={'1':[cs[-1]]}
    for layers,ks,b in [([], [32],8),([16,16],[32],8),([1,2,3],[32],8),([True],[32],8),([24],[32],8),([16],[],8),([16],[32,32],8),([16],[True],8),([16],[0],8),([16],[1537],8),([16],[32],False)]:
        with pytest.raises(ValueError):validate_options(layers,ks,b)


def test_sort_once_nested_stable_resume_and_corruption(tmp_path,monkeypatch):
    from internvl_topk_sweep.data import prepare_selections,read_selection
    a=np.zeros((3,24,1536),np.float32);a[:,16,100:105]=.1;a[:,17,800:805]=.1
    reader=SimpleNamespace(array=a,samples=[{'sample_id':str(i)} for i in range(3)],metadata={'layer_ids':list(range(24))},manifest={'fingerprint':'source','files':{'attention.npy':'payload'}})
    calls=[];old=np.argsort
    def counted(*a,**k):calls.append(1);return old(*a,**k)
    monkeypatch.setattr(np,'argsort',counted)
    prepare_selections(tmp_path,reader,[16,17],[32,128,256])
    assert len(calls)==2
    for layer in [16,17]:
        previous=set()
        for k in [32,128,256]:
            x=read_selection(tmp_path/'configs'/f'layer_{layer:02d}_top_{k:04d}',3,k)
            assert previous<=set(x[0]);previous=set(x[0]);assert (np.diff(x.astype(int),axis=1)>0).all()
        expected=set(range(27))|set(range(100,105) if layer==16 else range(800,805))
        assert set(read_selection(tmp_path/'configs'/f'layer_{layer:02d}_top_0032',3,32)[0])==expected
    prepare_selections(tmp_path,reader,[16,17],[32,128,256]);assert len(calls)==2
    path=tmp_path/'configs/layer_16_top_0032/selection.npy'
    with path.open('r+b') as f:f.seek(-1,2);f.write(b'!')
    with pytest.raises(ValueError,match='checksum'):prepare_selections(tmp_path,reader,[16,17],[32,128,256])


def test_pair_store_commit_and_relocatable_final(tmp_path):
    from internvl_topk_sweep.config import configs
    from internvl_topk_sweep.state import initialize,BatchStore,read_run
    from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,identity
    rows=[dict(sample_id=str(i),eval_id=i,question='q',answer='a') for i in range(3)]
    cs=configs([16,17],[32,128])
    exp=dict(count=3,batch_size=2,layer_ids=[16,17],top_k_values=[32,128],configs=cs,mapping=identity(rows))
    run=initialize(tmp_path,exp,rows,'measure')
    c=cs[0];folder=tmp_path/'configs'/c['name'];atomic_json(folder/'selection.json',{'policy':{'layer':16,'k':32},'sha256':'selection'})
    store=BatchStore(tmp_path,run,c)
    result=[dict(r,prediction='answer',reference=r['answer'],generated_ids=[8,92542],generated_length=2,stop_reason='eos') for r in rows]
    for start in [0,2]:store.commit(start,result[start:start+2],{'attempt':'one','seconds':1})
    assert store.complete_rows()==result
    atomic_jsonl(folder/'predictions.jsonl',result)
    atomic_json(folder/'complete.json',dict(fingerprint=store.fingerprint,count=3,predictions_sha256=digest(folder/'predictions.jsonl')))
    assert store.finalized_rows()==result and read_run(tmp_path)==run
    with pytest.raises(ValueError,match='identity'):initialize(tmp_path,dict(exp,batch_size=1),rows,'resume')
    bad=dict(result[0],generated_ids=[92542,8])
    with pytest.raises(ValueError):store._check(0,[bad,result[1]])
