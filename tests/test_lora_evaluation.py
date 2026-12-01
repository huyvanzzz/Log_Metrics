import numpy as np
import torch
import pytest


def test_generation_rows_never_include_supervised_answer():
    from internvl_lora.evaluation import generation_rows
    source=dict(sample_id='test-0',eval_id=0,question='what?',answer='SECRET',feature_index=3,
        input_ids=np.array([1,92546,9,10,92542]),inference_input_ids=np.array([1,92546,9]),
        image_positions=np.array([1]),labels=np.array([-100,-100,-100,10,92542]))
    rows=generation_rows([source])
    assert rows[0]['input_ids']==[1,92546,9]
    assert 'answer' not in rows[0] and 'labels' not in rows[0] and 'quota' not in rows[0]


def test_natural_generation_does_not_force_reference_length(monkeypatch):
    from internvl_lora.evaluation import generate_natural
    class Model:
        def generate(self,**kwargs):
            assert kwargs['max_new_tokens']==512 and kwargs['do_sample'] is False
            assert 'logits_processor' not in kwargs
            return torch.tensor([[1,5,7,92542,2],[1,5,8,9,92542]])
    class Tokenizer:
        def decode(self,ids,**kwargs):return str(ids)
    import internvl_benchmark.adapter
    monkeypatch.setattr(internvl_benchmark.adapter,'fuse_and_compact',lambda *a,**k:dict(input_ids=torch.ones(2,2,dtype=torch.long)))
    results=generate_natural(Model(),Tokenizer(),[{},{}],[None,None])
    assert results[0]['generated_ids']==[7,92542]
    assert results[1]['generated_ids']==[8,9,92542]
