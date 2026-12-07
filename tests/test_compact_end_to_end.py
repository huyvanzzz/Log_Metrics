"""Offline integration through real compaction, immutable journals and portable ZIP."""
import json
import types
import zipfile
import numpy as np
import torch
from internvl_benchmark.store import atomic_jsonl,digest,identity


def test_shared_to_compact_localization_report_and_relocation(tmp_path):
    from internvl_compact_checks.state import publish_run,new_schedule,task_complete,load_record
    from internvl_compact_checks.engine import execute_shared,execute_causal
    from internvl_compact_checks.reporting import finalize_task,plot_results,bundle_results
    from internvl_compact_checks.config import TASKS
    root=tmp_path/'source';root.mkdir()
    target=dict(object_tag='car',camera='Front',bbox=[0,0,100,100],image_size=[100,100],reference_span=dict(text='car'))
    rows=[dict(sample_id=str(i),eval_id=i,input_ids=[1]+[5]*1536+[8],image_positions=list(range(1,1537)),feature_index=0,camera_paths={'Front':'a.jpg'},localization_targets={'with_coordinates':[target] if i==0 else [],'without_coordinates':[]}) for i in range(2)]
    atomic_jsonl(root/'inputs.jsonl',rows)
    run=dict(schema='internvl-compact-checks-v1',tasks=list(TASKS),top_k=64,batch_size=1,work_ids=['0','1'],batches=new_schedule(rows,['0','1'],1),inputs_sha256=digest(root/'inputs.jsonl'),identities=dict(generation='g',shared='s',causal='c'),execution={})
    config=publish_run(root,run)
    embedding=torch.nn.Embedding(30,4)
    model=types.SimpleNamespace(model=types.SimpleNamespace(layers=[]),get_input_embeddings=lambda:embedding)
    class Tokenizer:
        all_special_ids=[]
        def decode(self,ids,**kwargs):return ''.join('car' if i==9 else 'x' for i in ids)
    tok=Tokenizer();calls={'generation':0,'replay':0,'score':0}
    def generate(model,tok,batch,features):
        calls['generation']+=len(batch)
        return [dict(sample_id=r['sample_id'],raw_generated_ids=[9],generated_ids=[9],content_mask=[True],generation_status='valid',stop_reason='length') for r in batch]
    def replay(model,batch,queries,layer_ids,query_groups):
        calls['replay']+=1;b=len(queries);a=torch.zeros(b,len(layer_ids),1536);a[:,:,0]=.5
        return dict(visual=a,targets={name:a.clone() for name in query_groups},query_count=torch.tensor([len(q) for q in queries]))
    def score(model,batch):
        calls['score']+=1
        return torch.tensor([-1. if len(p)==1536 else -2. for p in batch['image_positions']])
    ops=dict(generate=generate,replay=replay,score=score)
    cache=[np.zeros((6,256,4),dtype='f4')]
    for rank in (0,1):execute_shared(root,run,rank,model,tok,cache,operations=ops)
    assert calls['generation']==2 and calls['replay']==2
    for task in run['tasks'][:3]:
        for rank in (0,1):execute_causal(root,run,rank,task,model,tok,cache,operations=ops)
        assert task_complete(root,run,task)
    assert calls['score']==38
    for task in run['tasks']:finalize_task(config,task)
    assert json.loads((root/'results/localization_16/summary.json').read_text())['with_coordinates']['groups'][0]['accuracy']==1.
    plot_results(config,dpi=20)
    archive=bundle_results(config)
    moved=tmp_path/'moved'
    with zipfile.ZipFile(archive) as z:
        assert 'run.json' in z.namelist()
        assert not any(n.startswith(('work/','workers/','montage_images/')) for n in z.namelist())
        z.extractall(moved)
    from internvl_compact_checks.runtime import resolve_mode
    from internvl_compact_checks.artifacts import prepare_run_impl
    assert resolve_mode(moved,'auto',tasks=run['tasks'],top_k=64,batch_size=1)=='report'
    assert prepare_run_impl(moved,mode='report',tasks=run['tasks'],batch_size=1)==moved/'run.json'
    assert finalize_task(moved/'run.json','causal_16')['questions']==2
    assert bundle_results(moved/'run.json').is_file()
