import json
import types
import numpy as np
import torch


def test_engine_shared_replay_once_random_shared_and_resume(tmp_path):
    from internvl_compact_checks.engine import execute_shared,execute_causal
    from internvl_compact_checks.state import load_record
    rows=[dict(sample_id='x',input_ids=[1,5,8],image_positions=[1],feature_index=0)]
    (tmp_path/'inputs.jsonl').write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
    run=dict(tasks=['causal_sum24','causal_16','causal_17'],batches=[dict(rank=0,sample_ids=['x'])],work_ids=['x'],batch_size=8,top_k=64,identities=dict(generation='g',shared='s',causal='c'))
    calls=dict(generate=0,replay=0,score=0,conditions=[])
    def generate(*args):
        calls['generate']+=1
        return [dict(sample_id='x',generated_ids=[9],generation_status='valid')]
    def prepare(*args,**kw):
        if 'selections' in kw:calls['conditions'].append((kw['action'],kw['selections']))
        return dict(content_query_positions=[[2]],generated_positions=[[2]])
    def replay(*args,**kw):
        calls['replay']+=1
        return dict(visual=torch.arange(1536).float().expand(1,24,1536)/1536**2,targets={},query_count=torch.tensor([1]))
    def score(*args):calls['score']+=1;return torch.tensor([-2.])
    ops=dict(generate=generate,prepare=prepare,replay=replay,score=score)
    tok=types.SimpleNamespace(all_special_ids=[])
    execute_shared(tmp_path,run,0,None,tok,[np.zeros(1)],operations=ops)
    execute_shared(tmp_path,run,0,None,tok,[np.zeros(1)],operations=ops)
    assert calls['generate']==calls['replay']==1
    for task in run['tasks']:execute_causal(tmp_path,run,0,task,None,tok,[np.zeros(1)],operations=ops)
    assert len(calls['conditions'])==18
    assert all(len(selected[0])==64 for action,selected in calls['conditions'])
    assert calls['score']==19
    assert load_record(tmp_path,run,'x','ranking_sum24')[1]['map'].shape==(1536,)
    assert load_record(tmp_path,run,'x','condition_random_0_keep')[0]['selected_indices']==load_record(tmp_path,run,'x','condition_random_0_remove')[0]['selected_indices']


def test_localization_only_no_head_and_requested_layers(tmp_path):
    from internvl_compact_checks.engine import execute_shared
    from internvl_compact_checks.state import load_record
    row=dict(sample_id='x',feature_index=0,input_ids=[1,5,8],image_positions=[1],localization_targets={})
    (tmp_path/'inputs.jsonl').write_text(json.dumps(row),encoding='utf-8')
    run=dict(tasks=['localization_16','localization_18'],batches=[dict(rank=0,sample_ids=['x'])],batch_size=8,identities=dict(generation='g',shared='s',causal='c'))
    def forbidden(*a,**k):raise AssertionError('No targets: no replay/head')
    ops=dict(generate=lambda *a:[dict(sample_id='x',generated_ids=[9],generation_status='valid')],prepare=lambda *a,**k:dict(content_query_positions=[[2]],generated_positions=[[2]]),replay=forbidden,score=forbidden)
    execute_shared(tmp_path,run,0,None,types.SimpleNamespace(all_special_ids=[]),[np.zeros(1)],operations=ops)
    assert load_record(tmp_path,run,'x','phrase_16') is None
    assert load_record(tmp_path,run,'x','baseline') is None

def test_partial_generation_keeps_published_batch_membership(tmp_path):
    from internvl_compact_checks.engine import execute_shared
    from internvl_compact_checks.state import save_record,load_record
    rows=[dict(sample_id=s,feature_index=0,input_ids=[1,5,8],image_positions=[1]) for s in ('a','b')]
    (tmp_path/'inputs.jsonl').write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
    run=dict(tasks=['localization_16'],batches=[dict(rank=0,sample_ids=['a','b'])],batch_size=8,identities=dict(generation='g',shared='s',causal='c'))
    original=dict(sample_id='a',generated_ids=[9],generation_status='valid')
    save_record(tmp_path,run,'a','generation',dict(record=original,batch=dict(sample_ids=['a','b'])))
    generated=[]
    def generate(model,tok,batch,features):
        generated.append([r['sample_id'] for r in batch])
        return [dict(sample_id=r['sample_id'],generated_ids=[10],generation_status='valid') for r in batch]
    ops=dict(generate=generate,prepare=lambda *a,**k:dict(content_query_positions=[[2],[2]],generated_positions=[[2],[2]]))
    execute_shared(tmp_path,run,0,None,types.SimpleNamespace(all_special_ids=[]),[np.zeros(1)],operations=ops)
    assert generated==[['a','b']]
    assert load_record(tmp_path,run,'a','generation')[0]['record']==original
    assert load_record(tmp_path,run,'b','generation')[0]['batch']['sample_ids']==['a','b']

def test_shared_resume_progress_excludes_preexisting_from_new_work(tmp_path):
    from internvl_compact_checks.engine import execute_shared
    from internvl_compact_checks.state import save_record
    rows=[dict(sample_id=s,feature_index=0,input_ids=[1,5,8],image_positions=[1]) for s in ('a','b')]
    (tmp_path/'inputs.jsonl').write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
    run=dict(tasks=['localization_16'],batches=[dict(rank=0,sample_ids=['a']),dict(rank=0,sample_ids=['b'])],batch_size=8,identities=dict(generation='g',shared='s',causal='c'))
    save_record(tmp_path,run,'a','generation',dict(record=dict(sample_id='a',generated_ids=[9],generation_status='valid'),batch=dict(sample_ids=['a'])))
    events=[]
    ops=dict(generate=lambda model,tok,batch,features:[dict(sample_id=r['sample_id'],generated_ids=[10],generation_status='valid') for r in batch])
    execute_shared(tmp_path,run,0,None,types.SimpleNamespace(all_special_ids=[]),[np.zeros(1)],operations=ops,progress=lambda **kw:events.append(kw))
    assert events[0]==dict(stage='shared_resume',initial_processed=1,processed=1,total=2)
    commits=[e for e in events if e['stage']=='shared_committed']
    assert [(e['processed'],e['advance'],e['new_committed']) for e in commits]==[(1,0,0),(2,1,1)]
