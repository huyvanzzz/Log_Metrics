from pathlib import Path
import copy
import importlib
import json
import torch
import pytest


def test_static_cache_views_reuse_and_overflow():
    from internvl_online_pruning.engine import LayerBuffers
    c=LayerBuffers(2,[5,3]);a=torch.randn(1,2,3,4)
    k,v=c.append(0,a,a+1)
    assert k.shape==(1,2,3,4) and c.used==[3,0]
    ptr=k.data_ptr();c.append(0,a[:,:,:1],a[:,:,:1])
    assert c.views(0)[0].data_ptr()==ptr
    with pytest.raises(ValueError,match='capacity'):c.append(0,a,a)
    c.reset();assert c.used==[0,0]
    c.append(0,a*0,a*0);assert c.views(0)[0].abs().sum()==0


@pytest.fixture(scope='module')
def native_type(tmp_path_factory):
    import requests
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cache=Path.home()/'.cache'/'internvl-online-native-fixture'
    cache.mkdir(parents=True,exist_ok=True)
    for n in ('modeling_internlm2.py','configuration_internlm2.py'):
        p=cache/n
        if not p.exists():
            r=requests.get('https://huggingface.co/OpenGVLab/InternVL2_5-2B/resolve/573169ee54df216786bb9a189e9a32a060a008cf/'+n,timeout=45)
            r.raise_for_status();p.write_text(r.text,encoding='utf-8')
    cls=get_class_from_dynamic_module('modeling_internlm2.InternLM2ForCausalLM',str(cache))
    cfg=get_class_from_dynamic_module('configuration_internlm2.InternLM2Config',str(cache))
    return cls,cfg


def tiny(native_type):
    cls,cfg=native_type;torch.manual_seed(8)
    return cls(cfg(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128)).eval()


def inputs():
    rows=[dict(input_ids=[1]+[5]*12+[7,8],image_positions=list(range(1,13)),question_positions=[13]),
          dict(input_ids=[1,9]+[5]*12+[7,8],image_positions=list(range(2,14)),question_positions=[14])]
    return rows,torch.randn(2,12,32)


def method(name):
    return dict(name=name,visual_tokens=12,stages=[dict(before=0,keep=8),dict(before=2,keep=6)] if name=='mvpruner' else [dict(before=1,keep=9),dict(before=2,keep=6),dict(before=3,keep=3)])


@pytest.mark.parametrize('name',['mvpruner','v2drop'])
def test_native_pruning_cached_frozen_oracle(native_type,name):
    from internvl_online_pruning.engine import PruningSession
    m=tiny(native_type);rows,features=inputs();session=PruningSession(m,method(name),batch_capacity=2,max_prompt_length=16,max_new_tokens=5)
    with torch.inference_mode():
        logits,past=session.prefill(rows,features)
        assert session.layer_counts==([8,8,6,6] if name=='mvpruner' else [12,9,6,3])
        frozen={k:v.clone() for k,v in session.stages.items()}
        assert [p[0].shape[-2] for p in past]==[16-12+n for n in session.layer_counts]
        generated=[];cached=[]
        for j in range(3):
            token=logits[:,-1].argmax(-1,keepdim=True);generated.append(token)
            logits=session.decode(token);cached.append(logits.clone())
        for j,out in enumerate(cached):
            expected=session.recompute(rows,features,torch.cat(generated[:j+1],1),frozen_stages=frozen)
            torch.testing.assert_close(out,expected,atol=2e-6,rtol=2e-5)
        assert session.cache.used==[16-12+n+3 for n in session.layer_counts]
        session.prefill(rows[:1],features[:1]);assert all(session.cache.views(i)[0].shape[0]==1 for i in range(4))
    session.close()


def test_allkeep_native_and_single_last_head(native_type):
    from internvl_online_pruning.engine import PruningSession
    from internvl_benchmark.adapter import fuse_and_compact
    m=tiny(native_type);rows,features=inputs();s=PruningSession(m,method('v2drop'),batch_capacity=2,max_prompt_length=16,max_new_tokens=5)
    with torch.inference_mode():
        fused=fuse_and_compact(m,rows,features,topk=False)
        expected=m._native_forward(inputs_embeds=fused['inputs_embeds'],attention_mask=fused['attention_mask'],position_ids=fused['prompt_positions'],use_cache=False).logits[:,-1:]
        seen=[];h=m.output.register_forward_pre_hook(lambda mod,a:seen.append(a[0].shape[-2]))
        actual,_=s.prefill(rows,features,disable_pruning=True,use_cache=False)
        h.remove();assert seen==[1]
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
    s.close()


def test_generation_mixin_eos_last_batch_and_no_decode_pruning(native_type,monkeypatch):
    from internvl_online_pruning.engine import PruningSession,generate_batch
    m=tiny(native_type);rows,features=inputs();s=PruningSession(m,method('v2drop'),batch_capacity=2,max_prompt_length=16,max_new_tokens=5)
    class Tok:
        def decode(self,ids,**kw):return str(ids)
    from internvl_online_pruning import config
    monkeypatch.setattr(config,'GENERATION',dict(config.GENERATION,eos_token_id=63))
    result=generate_batch(m,Tok(),rows,features,method('v2drop'),session=s,max_new_tokens=4)
    assert len(result)==2 and all(1<=r['generated_length']<=4 for r in result)
    assert result[0]['stop_reason']=='eos' and result[0]['generated_ids'][-1]==63
    assert result[1]['stop_reason']=='length'
    assert len(result[0]['stages'])==3
    assert [x['keep'] for x in result[0]['stages']]==[9,6,3]
    assert all(s.cache.used[i]==16-12+n+3 for i,n in enumerate([12,9,6,3]))
    assert all(all(a<b for a,b in zip(st['indices'],st['indices'][1:])) for r in result for st in r['stages'])
    s.close()


def test_fp16_attention_full_oracle_and_chunking():
    from internvl_online_pruning.engine import question_attention,_bias
    torch.manual_seed(4)
    q=torch.randn(2,4,9,8,dtype=torch.float16);k=torch.randn_like(q)
    valid=torch.tensor([[0,1,1,1,1,1,1,1,1],[1,1,1,1,1,1,1,1,1]],dtype=torch.bool)
    image=torch.tensor([[2,3,4],[1,3,5]])
    question=torch.tensor([[0,0,0,0,0,0,1,1,0],[0,0,0,0,0,0,0,1,0]],dtype=torch.bool)
    bias=_bias(valid,q.dtype)
    weights=((q@k.transpose(-1,-2))/(8**.5)+bias).softmax(-1,dtype=torch.float32).half().mean(1)
    expected=torch.stack([weights[i,question[i]][:,image[i]].mean(0) for i in range(2)])
    for chunk in (1,8):
        observed=question_attention(q,k,bias,question,image,chunk)
        assert observed.dtype==torch.float16
        torch.testing.assert_close(observed,expected,atol=0,rtol=0)


@pytest.mark.parametrize('name',['mvpruner','v2drop'])
def test_native_fp16_and_buffer_reuse(native_type,name):
    from internvl_online_pruning.engine import PruningSession
    m=tiny(native_type).half();rows,features=inputs();features=features.half()
    s=PruningSession(m,method(name),batch_capacity=2,max_prompt_length=16,max_new_tokens=5)
    with torch.inference_mode():
        actual,_=s.prefill(rows,features);frozen={k:v.clone() for k,v in s.stages.items()}
        expected=s.recompute(rows,features,torch.empty(2,0,dtype=torch.long),frozen_stages=frozen)
        torch.testing.assert_close(actual,expected,atol=.002,rtol=.01)
        ptr=s.cache.views(0)[0].data_ptr()
        s.prefill(rows[:1],features[:1]);assert s.cache.views(0)[0].data_ptr()==ptr
        if name=='mvpruner':
            pair=s.attention_diagnostics();assert len(pair)==1
            torch.testing.assert_close(*pair[0],atol=1e-3,rtol=1e-2)
    s.close()
