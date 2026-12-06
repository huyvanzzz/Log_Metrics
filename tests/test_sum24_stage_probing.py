import numpy as np
import pytest
import torch


class Tokenizer:
    all_special_ids=[]
    def decode(self,ids,**kw):return ''.join('car' for i in ids)


def fixture():
    calls={'generate':0,'replay':0,'score':0}
    rows=[dict(sample_id=str(i),feature_index=i,localization_targets={'with_coordinates':[dict(object_tag='car',camera='Front',bbox=[0,0,100,100],image_size=[100,100],reference_span={'text':'car'})]}) for i in range(3)]
    def generate(model,tok,rows,features):
        calls['generate']+=1
        return [dict(sample_id=r['sample_id'],generation_status='valid',generated_ids=[7],response='car') for r in rows]
    def prepare(model,rows,*a,**kw):
        n=len(rows)
        return dict(inputs_embeds=torch.zeros(n,1537,1),image_positions=[list(range(1536))]*n,content_query_positions=[[1536]]*n,generated_positions=[[1536]]*n)
    def replay(model,batch,queries,**kw):
        calls['replay']+=1
        values=torch.zeros(len(queries),24,1536);values[:,:,9]=.5
        return dict(visual=values,query_count=torch.tensor([len(q) for q in queries]),targets={name:values for name in kw['query_groups']})
    def score(model,b):calls['score']+=1;return torch.full((len(b['inputs_embeds']),),-1.)
    ops=dict(generate=generate,prepare=prepare,replay=replay,score=score,zero=lambda b,s,a:b)
    run=dict(policy=dict(batch_size=2),identities=dict(generation='g',causal='c',localization='l'))
    return rows,run,ops,calls


def test_localization_only_never_scores_and_causal_addition_reuses_generation(tmp_path):
    from internvl_sum24.stage_probing import execute_probing,load_sample,task_complete
    rows,run,ops,calls=fixture();tok=Tokenizer()
    execute_probing(tmp_path,run,0,rows,None,tok,[0]*3,tasks=('localization',),operations=ops)
    assert calls==dict(generate=1,replay=1,score=0)
    assert task_complete(tmp_path,run,rows[:2],'localization')
    assert not task_complete(tmp_path,run,rows[:2],'causal')
    execute_probing(tmp_path,run,0,rows,None,tok,[0]*3,tasks=('causal',),operations=ops)
    assert calls==dict(generate=1,replay=2,score=11)
    assert task_complete(tmp_path,run,rows[:2],'causal')
    assert load_sample(tmp_path,run,'0','causal_baseline')[1]['ranking'][9]==12
    execute_probing(tmp_path,run,0,rows,None,tok,[],tasks=('causal','localization'),operations={k:lambda *a,**kw:pytest.fail('recomputed') for k in ops})


def test_generation_reused_when_batch_membership_changes(tmp_path):
    from internvl_sum24.stage_probing import execute_probing
    rows,run,ops,calls=fixture();tok=Tokenizer()
    execute_probing(tmp_path,run,0,rows[:1],None,tok,[0]*3,tasks=('localization',),operations=ops)
    execute_probing(tmp_path,run,0,rows,None,tok,[0]*3,tasks=('causal',),operations=ops)
    assert calls['generate']==2


def test_both_tasks_one_replay_phrase_binding_and_sum24(tmp_path):
    from internvl_sum24.stage_probing import execute_probing,load_sample
    rows,run,ops,calls=fixture();rows=rows[:1]
    target=dict(object_tag='car1',camera='Front',bbox=[0,0,100,100],image_size=[100,100],reference_span={'text':'car'})
    rows[0]['localization_targets']={'with_coordinates':[target]}
    class Tok:
        all_special_ids=[]
        def decode(self,ids,**kw):return ''.join('car' for i in ids)
    replay=ops['replay']
    def bound(model,b,queries,**kw):
        assert queries==[[1536]]
        assert list(kw['query_groups'].values())==[[[1536]]]
        return replay(model,b,queries,**kw)
    ops['replay']=bound
    execute_probing(tmp_path,run,0,rows,None,Tok(),[0],operations=ops)
    assert calls==dict(generate=1,replay=1,score=11)
    meta,a=load_sample(tmp_path,run,'0','phrase_maps')
    assert a['targetmaps'].shape==(1,1536) and a['targetmaps'][0,9]==12
    assert meta['localization'][0]['map_indices']==[0]


def test_condition_failure_keeps_generation_and_completed_conditions(tmp_path):
    from internvl_sum24.stage_probing import execute_probing,load_sample
    rows,run,ops,calls=fixture();rows=rows[:1];tok=Tokenizer()
    score=ops['score']
    def broken(model,b):
        if calls['score']==2:raise RuntimeError('condition failed')
        return score(model,b)
    ops['score']=broken
    with pytest.raises(RuntimeError,match='condition failed'):
        execute_probing(tmp_path,run,0,rows,None,tok,[0],tasks=('causal',),operations=ops)
    assert load_sample(tmp_path,run,'0','generation') is not None
    assert load_sample(tmp_path,run,'0','condition_top_remove') is not None
    ops['score']=score
    execute_probing(tmp_path,run,0,rows,None,tok,[0],tasks=('causal',),operations=ops)
    assert calls==dict(generate=1,replay=1,score=11)


def test_completed_causal_plus_new_localization_does_not_rescore(tmp_path):
    from internvl_sum24.stage_probing import execute_probing
    rows,run,ops,calls=fixture();tok=Tokenizer()
    execute_probing(tmp_path,run,0,rows,None,tok,[0]*3,tasks=('causal',),operations=ops)
    ops['score']=lambda *a:pytest.fail('causal rescore while adding localization')
    execute_probing(tmp_path,run,0,rows,None,tok,[0]*3,tasks=('causal','localization'),operations=ops)
    assert calls==dict(generate=1,replay=2,score=11)


def test_supplemental_localization_skips_non_target_rows(tmp_path):
    from internvl_sum24.stage_probing import execute_probing,task_complete,pending_rows
    rows,run,ops,calls=fixture();rows=rows[:1];rows[0]['localization_targets']={}
    execute_probing(tmp_path,run,0,rows,None,Tokenizer(),[0],tasks=('causal',),operations=ops)
    previous=dict(calls)
    assert task_complete(tmp_path,run,rows,'localization')
    assert pending_rows(tmp_path,run,rows,('causal','localization'))==[]
    execute_probing(tmp_path,run,0,rows,None,Tokenizer(),[],tasks=('causal','localization'),operations=ops)
    assert calls==previous


def test_ineligible_phrase_audit_without_replay(tmp_path):
    from internvl_sum24.stage_probing import execute_probing,load_sample
    rows,run,ops,calls=fixture();rows=rows[:1]
    rows[0]['localization_targets']['with_coordinates'][0]['reference_span']['text']='bus'
    execute_probing(tmp_path,run,0,rows,None,Tokenizer(),[0],tasks=('localization',),operations=ops)
    assert calls==dict(generate=1,replay=0,score=0)
    meta,arrays=load_sample(tmp_path,run,'0','phrase_maps')
    assert arrays['targetmaps'].shape==(0,1536)
    assert meta['localization'][0]['decisions'][0]['status']!='eligible'


def test_sparse_resume_progress_is_monotonic(tmp_path):
    from internvl_sum24.stage_probing import execute_probing
    rows,run,ops,calls=fixture();run['policy']['batch_size']=1
    # First commit row1 in isolation; the resumed shard then traverses missing row0 and old row1.
    execute_probing(tmp_path,run,0,[rows[1]],None,Tokenizer(),[0]*3,tasks=('causal',),operations=ops)
    events=[]
    execute_probing(tmp_path,run,0,rows,None,Tokenizer(),[0]*3,tasks=('causal',),operations=ops,progress=lambda **kw:events.append(kw))
    commits=[event for event in events if event['stage']=='probing_batch_complete']
    assert [event['processed'] for event in commits]==[2,2]
    assert [event['new_committed'] for event in commits]==[1,1]
