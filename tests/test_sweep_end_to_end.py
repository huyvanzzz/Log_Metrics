"""Tiny native weights exercise selection -> real generation -> portable report.

CPU geometry and three decode steps are fixture-only, not a production preflight.
"""
from types import SimpleNamespace
import numpy as np
import torch
from test_online_engine import native_type


def test_native_selection_generation_reporting_and_zip(tmp_path,native_type,monkeypatch):
    from internvl_benchmark.adapter import build_adapter
    from internvl_benchmark.store import identity,read_json
    from internvl_topk_benchmark import generation
    from internvl_topk_sweep import worker
    from internvl_topk_sweep.config import configs
    from internvl_topk_sweep.data import prepare_selections
    from internvl_topk_sweep.state import initialize
    from internvl_topk_sweep.reporting import score_results,bundle_results
    cls,cfg=native_type;torch.manual_seed(41)
    model=build_adapter(cls(cfg(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=4096)).eval())
    rows=[dict(sample_id=str(i),eval_id=i,question='object?',answer='vehicle',feature_index=i,
               input_ids=[1]+[5]*1536+[7,8],image_positions=list(range(1,1537))) for i in range(3)]
    rows[1]=dict(rows[1],input_ids=[1,9]+[5]*1536+[7,8],image_positions=list(range(2,1538)))
    cs=configs([16,17],[32,128,256]);exp=dict(count=3,batch_size=2,layer_ids=[16,17],top_k_values=[32,128,256],configs=cs,mapping=identity(rows))
    run=initialize(tmp_path,exp,rows,'measure')
    attention=np.zeros((3,24,1536),np.float32);attention[:,17,800:832]=1/32
    reader=SimpleNamespace(array=attention,samples=rows,metadata={'layer_ids':list(range(24))},manifest={'fingerprint':'fixture','files':{'attention.npy':'fixture'}})
    prepare_selections(tmp_path,reader,[16,17],[32,128,256])
    cache=torch.randn(3,6,256,32)
    monkeypatch.setattr(worker,'prefetch_batches',lambda rows,cache,starts,batch:((i,[cache[j] for j in range(i,min(i+batch,len(rows)))]) for i in starts))
    monkeypatch.setattr(generation,'GENERATION',dict(generation.GENERATION,max_new_tokens=3))
    class Tokenizer:
        def decode(self,ids,**kw):return ' '.join(map(str,ids))
    seen=[]
    hook=model.output.register_forward_pre_hook(lambda m,args:seen.append(args[0].shape[-2]))
    try:
        for c in cs:worker.execute_config(tmp_path,run,c,rows,model,Tokenizer(),cache,'one')
    finally:hook.remove()
    assert seen and set(seen)=={1}
    def scorer(result,expected_count):
        assert len(result)==expected_count==3
        return {'metrics':{'fixture':1.}}
    result=score_results(tmp_path/'run.json',scorer=scorer)
    assert [(r['layer'],r['k']) for r in result['results']]==[(l,k) for l in [16,17] for k in [32,128,256]]
    archive=bundle_results(tmp_path/'run.json')
    import zipfile
    with zipfile.ZipFile(archive) as z:
        assert sum(n.endswith('predictions.jsonl') for n in z.namelist())==6
        assert not any('batches/' in n or 'attention.npy' in n for n in z.namelist())
