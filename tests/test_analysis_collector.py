import importlib
import types
import urllib.request
import pytest
import torch

@pytest.fixture(scope='module')
def native(tmp_path_factory):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    p=tmp_path_factory.mktemp('analysis_native')
    base='https://huggingface.co/OpenGVLab/InternVL2_5-2B/resolve/573169ee54df216786bb9a189e9a32a060a008cf/'
    for name in ['modeling_internlm2.py','configuration_internlm2.py']:
        (p/name).write_bytes(urllib.request.urlopen(base+name,timeout=30).read())
    cls=get_class_from_dynamic_module('modeling_internlm2.InternLM2ForCausalLM',str(p))
    cfg=get_class_from_dynamic_module('configuration_internlm2.InternLM2Config',str(p))
    torch.manual_seed(11)
    return cls(cfg(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128)).eval()

def batch():
    return dict(input_ids=torch.tensor([[0,1,5,5,8,9],[1,4,5,5,7,9]]),attention_mask=torch.tensor([[0,1,1,1,1,1],[1,1,1,1,1,1]]),position_ids=torch.tensor([[0,0,1,2,3,4],[0,1,2,3,4,5]]),image_positions=[[2,3],[2,3]])

def test_prompt_and_replay_native_oracle(native):
    from internvl_analysis.collector import collect_prompt_attention,collect_replay_attention
    b=batch()
    with torch.inference_mode():
        oracle=native.model(input_ids=b['input_ids'],attention_mask=b['attention_mask'],position_ids=b['position_ids'],output_attentions=True,return_dict=True,use_cache=False).attentions
    actual=collect_prompt_attention(native,b)
    expected=torch.stack([a[:,:,5,[2,3]].mean(1) for a in oracle],1)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-4)
    prompt_mask=b['attention_mask'].bool().clone();prompt_mask[:,4:]=False
    result=collect_replay_attention(native,b,[[4,5],[4,5]],prompt_mask=prompt_mask,query_groups={'phrase':[[5],[4]]},query_chunk_size=1)
    for l,a in enumerate(oracle):
        torch.testing.assert_close(result['visual'][:,l],a[:,:,4:6,[2,3]].mean((1,2)),atol=1e-6,rtol=1e-4)
    torch.testing.assert_close(result['groups'].sum(-1),torch.ones(2,2))
    other=collect_replay_attention(native,b,[[4,5],[4,5]],prompt_mask=prompt_mask,query_chunk_size=8)
    torch.testing.assert_close(result['visual'],other['visual'])
    assert result['targets']['phrase'].shape==(2,2,2)
    assert not any(a.attention.wqkv._forward_hooks for a in native.model.layers)

def test_direct_decoder_scoring_never_calls_outer_last_forward(native,monkeypatch):
    from internvl_analysis.collector import score_fixed_answer
    b=batch();labels=torch.full_like(b['input_ids'],-100);labels[:,4:]=b['input_ids'][:,4:]
    with torch.inference_mode():
        h=native.model(input_ids=b['input_ids'],attention_mask=b['attention_mask'],position_ids=b['position_ids'],return_dict=True).last_hidden_state
        full=native.output(h).float().log_softmax(-1)
        expected=torch.stack([full[i,3:5].gather(1,labels[i,4:,None]).mean() for i in range(2)])
    monkeypatch.setattr(native,'forward',lambda *a,**k:pytest.fail('outer last head called'))
    seen=[];hook=native.output.register_forward_pre_hook(lambda m,a:seen.append(a[0].shape))
    actual=score_fixed_answer(native,b,labels,chunk_size=1);hook.remove()
    torch.testing.assert_close(actual,expected)
    assert all(s[0]==1 and len(s)==2 for s in seen)

def test_empty_queries_and_hook_cleanup(native):
    from internvl_analysis.collector import collect_replay_attention
    b=batch();result=collect_replay_attention(native,b,[[],[5]],query_groups={'empty':[[],[]]})
    assert result['query_count'].tolist()==[0,1]
    assert result['visual'][0].eq(0).all()
    assert result['targets']['empty'].eq(0).all()
    with pytest.raises(ValueError,match='padding'):
        collect_replay_attention(native,b,[[0],[5]])
    assert not any(layer.attention.wqkv._forward_hooks for layer in native.model.layers)

def test_lora_projection_sdpa_and_batch_single_match(native):
    import copy
    from peft import LoraConfig,get_peft_model
    from internvl_benchmark.adapter import build_adapter
    from internvl_analysis.collector import collect_prompt_attention
    m=get_peft_model(copy.deepcopy(native),LoraConfig(r=2,lora_alpha=4,target_modules=['wqkv']))
    with torch.no_grad():
        for name,p in m.named_parameters():
            if 'lora_B' in name:p.normal_(0,.1)
    m=m.get_base_model().eval();b=batch()
    actual=collect_prompt_attention(m,b)
    adapted=build_adapter(m)
    optimized=collect_prompt_attention(adapted,b)
    torch.testing.assert_close(actual,optimized,atol=1e-6,rtol=1e-4)
    for i in range(2):
        single={k:(v[i:i+1] if torch.is_tensor(v) else [v[i]]) for k,v in b.items()}
        torch.testing.assert_close(optimized[i:i+1],collect_prompt_attention(adapted,single),atol=1e-6,rtol=1e-4)

def test_prepare_replay_keeps_special_context_and_offsets(native):
    from internvl_analysis.collector import prepare_replay_batch,score_fixed_answer
    rows=[dict(input_ids=[1,5,5,8],image_positions=[1,2]),dict(input_ids=[1,4,5,5,8],image_positions=[2,3])]
    projected=torch.randn(2,2,32)
    b=prepare_replay_batch(native,rows,projected,[[9,10,11],[9]],special_ids=[10])
    assert b['input_ids'][0,-3:].tolist()==[9,10,11]
    assert len(b['content_query_positions'][0])==2
    assert b['content_labels'][0,-2]==-100
    assert b['generated_positions']==[[4,5,6],[6]]
    assert b['image_positions']==[[1,2],[3,4]]
    assert torch.isfinite(score_fixed_answer(native,b)).all()

def test_hooks_removed_when_decoder_fails(native,monkeypatch):
    from internvl_analysis.collector import collect_prompt_attention
    with monkeypatch.context() as patch:
        patch.setattr(native.model,'forward',lambda **kw:(_ for _ in ()).throw(RuntimeError('fixture failure')))
        with pytest.raises(RuntimeError,match='fixture failure'):collect_prompt_attention(native,batch())
    for layer in native.model.layers:
        assert not layer.attention._forward_pre_hooks
        assert not layer.attention.wqkv._forward_hooks

def test_observer_retains_no_layer_hidden_states(native):
    from internvl_analysis.collector import AttentionObserver,_decoder_args
    b=batch()
    with AttentionObserver(native,b,[[5],[5]],b['image_positions']) as observer:
        seen=[]
        handles=[]
        for index,layer in enumerate(native.model.layers):
            def at_projection(module,args,index=index):
                state=observer.state[index]
                assert set(state)<= {'position_ids','past_key_value'}
                assert 'hidden_states' not in state
                seen.append(index)
            handles.append(layer.attention.wqkv.register_forward_pre_hook(at_projection))
        with torch.inference_mode():native.model(**_decoder_args(b))
        for handle in handles:handle.remove()
        assert observer.state=={}
        assert seen==list(range(len(native.model.layers)))
