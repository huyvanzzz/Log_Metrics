import numpy as np
import pytest
import torch
from internvl_analysis.storage import Journal


def test_sum24_probing_conditions_resume_and_query_binding(tmp_path):
    from internvl_sum24.probing import execute_probing,condition_specs,probing_complete
    assert len(condition_specs())==10
    run=dict(policy=dict(batch_size=2,probing_count=3),identities={'probing':'fixture'})
    rows=[dict(sample_id=str(i),feature_index=i,localization_targets={}) for i in range(3)]
    calls={'gen':0,'score':0,'replay':0}
    def gen(model,tok,batch,features):
        calls['gen']+=1
        return [dict(sample_id=r['sample_id'],generation_status='valid',generated_ids=[7],response='car') for r in batch]
    def prepare(model,batch,*args,**kw):
        n=len(batch)
        return dict(inputs_embeds=torch.zeros(n,1537,1),image_positions=[list(range(1536)) for r in batch],content_query_positions=[[1536] for r in batch],generated_positions=[[1536] for r in batch],prompt_mask=torch.ones(n,1537,dtype=torch.bool))
    def replay(model,batch,queries,**kw):
        calls['replay']+=1;assert kw['layer_ids']==list(range(24));assert queries==[[1536]]*len(queries)
        values=torch.zeros(len(queries),24,1536);values[:,:,500]=.5
        return dict(visual=values,query_count=torch.ones(len(queries),dtype=torch.long),targets={})
    def score(model,batch):calls['score']+=1;return torch.full((len(batch['inputs_embeds']),),-1.)
    ops=dict(generate=gen,prepare=prepare,replay=replay,score=score,zero=lambda b,s,a:b)
    tok=type('Tok',(),{'all_special_ids':[]})()
    execute_probing(tmp_path,run,0,rows,None,tok,[0,0,0],operations=ops)
    assert calls=={'gen':1,'score':11,'replay':1}
    assert probing_complete(tmp_path,run,0)
    assert not probing_complete(tmp_path,run,1)
    baseline=Journal(tmp_path/'probing/state','fixture').load('baseline','batch-000000')
    assert baseline[1]['ranking'].shape==(2,1536) and baseline[1]['ranking'][0,500]==12
    execute_probing(tmp_path,run,0,rows,None,tok,[],operations={k:lambda *a,**kw:pytest.fail('committed stage recomputed') for k in ops})
    assert calls=={'gen':1,'score':11,'replay':1}


def test_sum_localization_uses_phrase_queries_all24_not_prompt(tmp_path):
    from internvl_sum24.probing import execute_probing
    run=dict(policy=dict(batch_size=1,probing_count=1),identities={'probing':'fixture'})
    target=dict(object_tag='car1',camera='Front',bbox=[0,0,100,100],image_size=[100,100],reference_span={'text':'car'})
    rows=[dict(sample_id='a',feature_index=0,localization_targets={'with_coordinates':[target]})]
    class Tok:
        all_special_ids=[]
        def decode(self,ids,**kw):return ''.join('car' if i==7 else 'red ' for i in ids)
    def prepare(*a,**kw):return dict(inputs_embeds=torch.zeros(1,1538,1),image_positions=[list(range(1536))],content_query_positions=[[1536,1537]],generated_positions=[[1536,1537]],prompt_mask=torch.ones(1,1538,dtype=torch.bool))
    def replay(model,batch,query,**kw):
        assert query==[[1536,1537]]
        groups=kw['query_groups'];assert list(groups.values())==[[[1537]]]
        visual=torch.zeros(1,24,1536);visual[:,:,30]=.1
        maps=torch.zeros(1,24,1536);maps[:,:,17]=.5
        return dict(visual=visual,targets={name:maps for name in groups},query_count=torch.tensor([2]))
    ops=dict(generate=lambda *a:[dict(sample_id='a',generation_status='valid',generated_ids=[6,7],response='red car')],prepare=prepare,replay=replay,score=lambda *a:torch.tensor([-1.]),zero=lambda b,s,a:b)
    execute_probing(tmp_path,run,0,rows,None,Tok(),[0],operations=ops)
    meta,arrays=Journal(tmp_path/'probing/state','fixture').load('baseline','batch-000000')
    assert arrays['targetmaps'].shape==(1,1536) and arrays['targetmaps'][0,17]==12
    assert meta['records'][0]['localization'][0]['map_indices']==[0]
