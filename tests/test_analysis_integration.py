"""CPU integration from worker commit journals to portable finalized numeric outputs."""
import numpy as np
import torch
from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,identity,read_jsonl


def fixture(tmp_path,kind):
    target=dict(object_tag='<c1>',camera='Front',bbox=[0,0,1600,900],image_size=[1600,900],reference_span=dict(text='car',start=0,end=3))
    rows=[dict(sample_id=f'sample-{i}',eval_id=i,row_index=i,question='what?',answer='car',feature_index=i,camera_paths={},
        localization_targets={'with_coordinates':[target] if i==0 else [],'without_coordinates':[]}) for i in range(3)]
    inputs=tmp_path/'inputs.jsonl';atomic_jsonl(inputs,rows)
    config=dict(kind=kind,output=str(tmp_path),count=3,layers=list(range(24)),visual_tokens=1536,shards=2,batch_size=16,
        fingerprint=identity({}),measurement={},inputs_file=str(inputs),inputs_sha256=digest(inputs),source_provenance={})
    path=tmp_path/'run.json';atomic_json(path,config)
    class Tokenizer:
        all_special_ids=[]
        def decode(self,ids,**kwargs):return 'car' if ids else ''
    def generate(model,tokenizer,batch,projected):
        return [dict(sample_id=r['sample_id'],generation_status='valid' if r['eval_id']!=1 else 'empty',generated_ids=[9] if r['eval_id']!=1 else [],response='car' if r['eval_id']!=1 else '') for r in batch]
    def prepare(model,batch,projected,generated_ids,**kwargs):
        n=len(batch)
        return dict(image_positions=torch.arange(1536)[None].expand(n,-1),inputs_embeds=torch.zeros(n,1536,1),
            generated_positions=[[2] if ids else [] for ids in generated_ids],content_query_positions=[[2] if ids else [] for ids in generated_ids],
            prompt_mask=torch.ones(n,3,dtype=torch.bool))
    def replay(model,batch,queries,**kwargs):
        n=len(queries);layers=len(kwargs['layer_ids']);visual=torch.zeros(n,layers,1536);visual[:,:,0]=.25
        groups=torch.tensor([.25,.5,.25]).expand(n,layers,-1).clone()
        targets={}
        for name,positions in kwargs.get('query_groups',{}).items():
            values=torch.zeros(n,layers,1536)
            for row,q in enumerate(positions):
                if q:values[row,:,0]=.5
            targets[name]=values
        return dict(visual=visual,groups=groups,targets=targets,query_count=torch.tensor([len(q) for q in queries]))
    ops=dict(generate=generate,prepare=prepare,replay=replay,score=lambda m,b:torch.full((b['inputs_embeds'].shape[0],),-1.),zero=lambda b,s,a:b)
    return path,config,rows,Tokenizer(),ops


def test_generated_execute_finalize_unequal_shards_and_invalid_audit(tmp_path):
    from internvl_analysis.worker import execute_batches
    from internvl_analysis.reporting import finalize_results,verify_complete
    path,cfg,rows,tok,ops=fixture(tmp_path,'generated')
    for rank in (0,1):execute_batches(cfg,rank,rows,None,tok,[0]*3,operations=ops)
    summary=finalize_results(path)
    assert summary['questions']==3 and summary['valid_questions']==2
    assert summary['excluded']=={'empty':1}
    with np.load(tmp_path/'summary.npz',allow_pickle=False) as values:
        np.testing.assert_allclose(values['group_mean'],np.tile([.25,.5,.25],(24,1)))
    assert [r['sample_id'] for r in read_jsonl(tmp_path/'responses.jsonl')]==[r['sample_id'] for r in rows]
    verify_complete(path)
    assert finalize_results(path)==summary


def test_probing_execute_finalize_condition_and_targetmap_binding(tmp_path):
    from internvl_analysis.worker import execute_batches
    from internvl_analysis.reporting import finalize_results,bundle_results
    from internvl_analysis.storage import Journal
    path,cfg,rows,tok,ops=fixture(tmp_path,'probing')
    for rank in (0,1):execute_batches(cfg,rank,rows,None,tok,[0]*3,operations=ops)
    baseline=Journal(tmp_path/'state',cfg['fingerprint']).load('baseline','batch-000000')
    assert baseline[0]['records'][0]['localization'][0]['map_indices']==[0]
    assert baseline[1]['targetmaps'].shape==(1,6,1536)
    summary=finalize_results(path)
    causal=read_jsonl(tmp_path/'causal.jsonl')
    assert len(causal[0]['conditions'])==26 and causal[0]['conditions']['top_1_remove']['indices']==list(range(64))
    assert causal[0]['random']=={'comp':0.,'sgap':0.}
    assert not causal[1]['eligible'] and causal[1]['conditions']=={}
    audits=read_jsonl(tmp_path/'localization_audit.jsonl')
    target=next(t for r in audits for t in r['targets'])
    assert target['status']=='eligible' and target['map_index']==0
    assert all(g['correct'] for g in target['group_results'])
    assert summary['valid_questions']==2
    with np.load(tmp_path/'localization_maps.npz',allow_pickle=False) as maps:assert maps['maps'].shape==(1,6,1536)
    archive=bundle_results(path)
    import zipfile
    with zipfile.ZipFile(archive) as z:assert 'causal.jsonl' in z.namelist() and 'localization_maps.npz' in z.namelist()


def test_probing_worker_uses_configured_k_for_all_conditions(tmp_path):
    from internvl_analysis.worker import execute_batches
    from internvl_analysis.storage import Journal
    from internvl_analysis.measurement import condition_specs
    path,cfg,rows,tok,ops=fixture(tmp_path,'probing')
    cfg['top_k']=17
    execute_batches(cfg,0,rows,None,tok,[0]*3,operations=ops)
    journal=Journal(tmp_path/'state',cfg['fingerprint'])
    for spec in condition_specs():
        selected=journal.load('condition_'+spec['key'],'batch-000000')[0]['selected_indices']
        assert all(len(indices)==len(set(indices))==17 for indices in selected)
