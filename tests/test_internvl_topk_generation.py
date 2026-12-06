import torch


def test_generation_does_not_inherit_quota_or_reference_policy(monkeypatch):
    from internvl_topk_benchmark.generation import generate_batch
    import internvl_benchmark.adapter as adapter
    rows=[dict(selection=[0]),dict(selection=[1])]
    monkeypatch.setattr(adapter,'fuse_and_compact',lambda *a,**k:dict(input_ids=torch.ones(2,3,dtype=torch.long)))
    class Model:
        def generate(self,**kwargs):
            config=kwargs['generation_config']
            assert config.do_sample is False and config.max_new_tokens==512
            assert config.forced_eos_token_id is None and config.min_new_tokens==0
            assert config.eos_token_id==92542 and config.use_cache
            assert 'logits_processor' not in kwargs
            return torch.tensor([[1,1,1,7,92542,2],[1,1,1,8,9,10]])
    class Tokenizer:
        def decode(self,ids,**kw):return str(ids)
    result=generate_batch(Model(),Tokenizer(),rows,[None,None])
    assert result[0]['generated_ids']==[7,92542] and result[0]['stop_reason']=='eos'
    assert result[1]['generated_ids']==[8,9,10] and result[1]['stop_reason']=='length'


def test_execute_config_commit_resume_and_final_batch(tmp_path):
    from internvl_topk_benchmark.state import initialize,BatchStore
    from internvl_topk_benchmark.worker import execute_config
    from internvl_topk_benchmark.data import save_selection
    import numpy as np
    rows=[dict(sample_id=str(i),eval_id=i,feature_index=i,question='q',answer='a') for i in range(5)]
    run=initialize(tmp_path,dict(count=5,k=2,batch_size=2),rows,[3],'measure')
    reader=type('Export',(),dict(samples=rows,metadata={'layer_ids':[3]},manifest={'fingerprint':'x','files':{'attention.npy':'y'}},array=np.zeros((5,1,1536),dtype='f4')))()
    save_selection(tmp_path,reader,3,2)
    calls=[]
    def generate(model,tok,batch,features):
        calls.append(len(batch));assert all(len(r['selection'])==2 for r in batch)
        return [dict(prediction='a',generated_ids=[7],generated_length=1,stop_reason='length') for r in batch]
    execute_config(tmp_path,run,3,rows,None,None,[np.zeros((6,256,2048),dtype='f2')]*5,'attempt',generate_fn=generate)
    execute_config(tmp_path,run,3,rows,None,None,[],'attempt2',generate_fn=lambda *a:(_ for _ in ()).throw(AssertionError('regenerated')))
    assert calls==[2,2,1]
    assert len(BatchStore(tmp_path,run,3).complete_rows())==5
