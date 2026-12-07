"""Offline contract tests for all-nonvisual prompt queries and sum24."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def apply_rotary_pos_emb(q,k,cos,sin,positions):
    return q,k


def repeat_kv(k,groups):
    return k.repeat_interleave(groups,dim=1)


class FakeAttention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.wqkv=torch.nn.Linear(4,12,bias=False)
        self.num_key_value_groups=self.num_key_value_heads=1
        self.head_dim=4;self.max_position_embeddings=64

    def rotary_emb(self,k,seq_len):
        return None,None

    def forward(self,hidden_states,position_ids=None,past_key_value=None):
        self.wqkv(hidden_states)
        return hidden_states


class FakeDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=torch.nn.ModuleList([torch.nn.Module() for _ in range(24)])
        for layer in self.layers:layer.attention=FakeAttention()

    def forward(self,inputs_embeds,attention_mask,position_ids,**kwargs):
        hidden=inputs_embeds
        for layer in self.layers:
            result=layer.attention(hidden,position_ids=position_ids)
            hidden=result[0] if isinstance(result,tuple) else result
        return SimpleNamespace(last_hidden_state=hidden)


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.embedding=torch.nn.Embedding(16,4);self.model=FakeDecoder()

    def get_input_embeddings(self):
        return self.embedding

    def forward(self,**kwargs):
        pytest.fail('outer LM head must not be called')


def fixture(monkeypatch):
    import internvl_benchmark.adapter as adapter
    import internvl_analysis.collector as replay
    rows=[dict(input_ids=[1,9,9,3],image_positions=[1,2]),
          dict(input_ids=[1,2,9,9,3,4],image_positions=[2,3])]
    batch=dict(input_ids=torch.tensor([[0,0,1,9,9,3],[1,2,9,9,3,4]]),
               attention_mask=torch.tensor([[0,0,1,1,1,1],[1,1,1,1,1,1]]))
    model=SimpleNamespace(model=SimpleNamespace(layers=[None]*24))
    monkeypatch.setattr(adapter,'fuse_and_compact',lambda m,r,p,**kw:batch)
    seen={}
    def collect(m,b,queries,images,**kwargs):
        seen.update(queries=queries,images=images,kwargs=kwargs)
        # Exact oracle for uniform causal softmax, including self and every key.
        maps=[]
        for i,qs in enumerate(queries):
            rows_attention=[]
            for q in qs:
                allowed=b['attention_mask'][i].bool() & (torch.arange(6)<=q)
                rows_attention.append(allowed[images[i]].float()/allowed.sum())
            maps.append(torch.stack(rows_attention).mean(0))
        visual=torch.stack(maps)[:,None].expand(-1,24,-1).clone()
        return dict(visual=visual,query_count=torch.tensor([len(q) for q in queries]),layer_ids=list(range(24)))
    monkeypatch.setattr(replay,'collect_replay_attention',collect)
    return model,rows,seen


def test_all_nonvisual_queries_include_preimage_and_special_tokens(monkeypatch):
    from internvl_prompt_mean.collector import collect_prompt_mean_sum24
    model,rows,seen=fixture(monkeypatch)
    result=collect_prompt_mean_sum24(model,rows,np.zeros((2,2,4)),query_chunk_size=8)
    assert seen['queries']==[[2,5],[0,1,4,5]]
    assert seen['images']==[[3,4],[2,3]]
    assert seen['kwargs']['layer_ids']==tuple(range(24))
    assert seen['kwargs']['query_chunk_size']==8
    assert result['query_counts']==[2,4]
    # Pre-image queries contribute zero but remain in the denominator.
    np.testing.assert_allclose(result['scores'],[[3,3],[2.2,2.2]],rtol=1e-6)
    assert result['scores'].dtype==np.float32


@pytest.mark.parametrize('chunk',[0,-1,True,1.5])
def test_chunk_validation(monkeypatch,chunk):
    from internvl_prompt_mean.collector import collect_prompt_mean_sum24
    model,rows,_=fixture(monkeypatch)
    with pytest.raises(ValueError,match='chunk'):
        collect_prompt_mean_sum24(model,rows,np.zeros((2,2,4)),query_chunk_size=chunk)


def test_requires_all_24_layers(monkeypatch):
    from internvl_prompt_mean.collector import collect_prompt_mean_sum24
    model,rows,_=fixture(monkeypatch);model.model.layers=[]
    with pytest.raises(ValueError,match='24'):
        collect_prompt_mean_sum24(model,rows,np.zeros((2,2,4)))


def test_real_observer_matches_full_matrix_oracle_and_single_batch():
    from internvl_prompt_mean.collector import collect_prompt_mean_sum24
    from internvl_benchmark.adapter import fuse_and_compact
    torch.manual_seed(99);model=FakeModel().eval()
    rows=[dict(input_ids=[1,9,9,3],image_positions=[1,2]),
          dict(input_ids=[1,2,9,9,3,4],image_positions=[2,3])]
    projected=torch.randn(2,2,4)
    actual=collect_prompt_mean_sum24(model,rows,projected,query_chunk_size=1)
    with torch.inference_mode():
        fused=fuse_and_compact(model,rows,projected,topk=False)
        expected=torch.zeros(2,2,dtype=torch.float64)
        for layer in model.model.layers:
            packed=layer.attention.wqkv(fused['inputs_embeds'])
            q,k,_=packed.split(4,dim=-1)
            scores=(q@k.transpose(-1,-2))*.5
            causal=torch.arange(6)[None,:]<=torch.arange(6)[:,None]
            allowed=causal[None]&fused['attention_mask'].bool()[:,None]
            probs=scores.masked_fill(~allowed,-torch.inf).softmax(-1)
            for i,(queries,images) in enumerate([([2,5],[3,4]),([0,1,4,5],[2,3])]):
                expected[i]+=probs[i,queries][:,images].mean(0).double()
    np.testing.assert_allclose(actual['scores'],expected.float().numpy(),atol=1e-6,rtol=1e-5)
    other=collect_prompt_mean_sum24(model,rows,projected,query_chunk_size=8)
    np.testing.assert_allclose(actual['scores'],other['scores'],atol=1e-6)
    for index,row in enumerate(rows):
        single=collect_prompt_mean_sum24(model,[row],projected[index:index+1])
        np.testing.assert_allclose(actual['scores'][index:index+1],single['scores'],atol=1e-6,rtol=1e-5)
    for layer in model.model.layers:
        assert not layer.attention._forward_pre_hooks
        assert not layer.attention.wqkv._forward_hooks


def test_native_probe_reduces_same_eager_pass_and_restores_forward():
    import types
    from internvl_prompt_mean.collector import native_mean_oracle
    torch.manual_seed(91);model=FakeModel().eval()
    def native(self,hidden_states,position_ids=None,past_key_value=None,output_attentions=False):
        q,k,_=self.wqkv(hidden_states).split(4,dim=-1)
        n=q.shape[1];scores=(q@k.transpose(-1,-2))*.5
        allowed=torch.arange(n)[None,:]<=torch.arange(n)[:,None]
        return hidden_states,scores.masked_fill(~allowed,-torch.inf).softmax(-1)[:,None],None
    for layer in model.model.layers:layer.attention._native_forward=types.MethodType(native,layer.attention)
    saved=[layer.attention.forward for layer in model.model.layers]
    row=dict(input_ids=[1,9,9,3],image_positions=[1,2])
    report=native_mean_oracle(model,row,torch.randn(1,2,4))
    assert report['native_mean_attention'] is True
    assert report['max_absolute_error']<1e-5
    assert [layer.attention.forward for layer in model.model.layers]==saved
    assert all(not layer.attention.wqkv._forward_hooks for layer in model.model.layers)


def test_native_probe_restores_wrappers_and_observers_on_decoder_error():
    import types
    from internvl_prompt_mean.collector import native_mean_oracle
    model=FakeModel().eval()
    def fail(self,*args,**kwargs):
        raise RuntimeError('native probe failure')
    for layer in model.model.layers:layer.attention._native_forward=types.MethodType(fail,layer.attention)
    saved=[layer.attention.forward for layer in model.model.layers]
    with pytest.raises(RuntimeError,match='native probe failure'):
        native_mean_oracle(model,dict(input_ids=[1,9,9,3],image_positions=[1,2]),torch.randn(1,2,4))
    assert [layer.attention.forward for layer in model.model.layers]==saved
    for layer in model.model.layers:
        assert not layer.attention._forward_pre_hooks
        assert not layer.attention.wqkv._forward_hooks
