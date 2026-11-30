import json
import urllib.request
import pytest
import torch
from pathlib import Path

@pytest.fixture(scope='module')
def native(tmp_path_factory):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    p=tmp_path_factory.mktemp('native')
    url='https://huggingface.co/OpenGVLab/InternVL2_5-2B/resolve/573169ee54df216786bb9a189e9a32a060a008cf/'
    for name in ['modeling_internlm2.py','configuration_internlm2.py']:
        try:
            (p/name).write_bytes(urllib.request.urlopen(url+name, timeout=30).read())
        except OSError as exc:
            pytest.skip(f'Pinned native source unavailable: {exc}')
    cls=get_class_from_dynamic_module('modeling_internlm2.InternLM2ForCausalLM',str(p))
    config_cls=get_class_from_dynamic_module('configuration_internlm2.InternLM2Config',str(p))
    torch.manual_seed(42)
    return cls(config_cls(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128)).eval()

def test_native_sdpa_lasthead_cached_and_gapped_rope(native):
    from internvl_benchmark.adapter import build_adapter
    ids=torch.tensor([[1,4,5,6]])
    pos=torch.tensor([[0,3,8,12]])
    with torch.no_grad():
        expected=native(ids,use_cache=True)
        adapter=build_adapter(native)
        contiguous=adapter(ids,use_cache=True)
        torch.testing.assert_close(contiguous.logits,expected.logits[:,-1:],atol=1e-6,rtol=1e-5)
        expected=adapter(ids,position_ids=pos,use_cache=True)
        adapter=build_adapter(native)
        actual=adapter(ids,position_ids=pos,use_cache=True)
        torch.testing.assert_close(actual.logits,expected.logits[:,-1:],atol=1e-6,rtol=1e-5)
        decoded=adapter(torch.tensor([[7]]),position_ids=torch.tensor([[13]]),past_key_values=actual.past_key_values,use_cache=True)
        full=adapter(torch.tensor([[1,4,5,6,7]]),position_ids=torch.tensor([[0,3,8,12,13]]))
        torch.testing.assert_close(decoded.logits,full.logits,atol=1e-6,rtol=1e-5)
        assert actual.past_key_values[0][0].shape[-2]==4

def test_compaction_preserves_nonvisual_positions_and_embeddings(native):
    from internvl_benchmark.adapter import fuse_and_compact
    rows=[dict(input_ids=[1,5,5,5,5,6],image_positions=[1,2,3,4],selection=[1,3],quota=3)]
    projected=torch.arange(128.).reshape(1,4,32)
    fused=fuse_and_compact(native,rows,projected,topk=True)
    assert fused['input_ids'].tolist()==[[1,5,5,6]]
    assert fused['prompt_positions'].tolist()==[[0,2,4,5]]
    torch.testing.assert_close(fused['inputs_embeds'][0,1:3],projected[0,[1,3]])

def test_quota_processor_vectorized_forces_only_last():
    from internvl_benchmark.adapter import QuotaLogitsProcessor
    processor=QuotaLogitsProcessor([2,4],3,eos=6)
    scores=torch.zeros(2,8)
    out=processor(torch.ones(2,3,dtype=torch.long),scores.clone())
    assert torch.isneginf(out[:,6]).all()
    out=processor(torch.ones(2,4,dtype=torch.long),scores.clone())
    assert out[0].argmax()==6 and torch.isneginf(out[1,6])


def test_native_generation_with_unequal_quotas(native):
    from internvl_benchmark.adapter import build_adapter, fuse_and_compact, QuotaLogitsProcessor
    from transformers import LogitsProcessorList
    adapter=build_adapter(native)
    rows=[dict(input_ids=[1,5,5,6],image_positions=[1,2],selection=[1],quota=q) for q in [2,4]]
    fused=fuse_and_compact(adapter,rows,torch.randn(2,2,32),topk=True)
    width=fused['input_ids'].shape[1]
    result=adapter.generate(**fused,do_sample=False,max_new_tokens=4,eos_token_id=63,pad_token_id=2,
        logits_processor=LogitsProcessorList([QuotaLogitsProcessor([2,4],width,eos=63)]))
    assert result[:,width:].tolist()[0][-2:]==[2,2]
    assert result[0,width+1]==63 and result[1,-1]==63

def test_preflight_rejects_cpu_without_claiming_gpu_checks(native):
    from internvl_benchmark.preflight import numerical_preflight
    with pytest.raises(RuntimeError,match='CUDA'):
        numerical_preflight(native,None,[],None)

def test_left_padding_compaction_and_prepare_original_decode_positions(native):
    from internvl_benchmark.adapter import build_adapter, fuse_and_compact
    adapter=build_adapter(native)
    rows=[dict(input_ids=[1,5,5,6],image_positions=[1,2],selection=[0],quota=2),
          dict(input_ids=[1,4,5,5,6,7],image_positions=[2,3],selection=[1],quota=2)]
    fused=fuse_and_compact(adapter,rows,torch.randn(2,2,32),topk=True)
    assert fused['attention_mask'].tolist()==[[0,0,1,1,1],[1,1,1,1,1]]
    assert fused['prompt_positions'].tolist()==[[0,0,0,1,3],[0,1,3,4,5]]
    out=adapter(inputs_embeds=fused['inputs_embeds'],attention_mask=fused['attention_mask'],position_ids=fused['prompt_positions'],use_cache=True)
    prepared=adapter.prepare_inputs_for_generation(torch.cat((fused['input_ids'],torch.ones(2,1,dtype=torch.long)),1),
        past_key_values=out.past_key_values,**{k:v for k,v in fused.items() if k!='input_ids'})
    assert prepared['position_ids'].tolist()==[[4],[6]]
    assert out.past_key_values[0][0].shape[-2]==5
    assert torch.isfinite(out.logits).all()
    from internvl_benchmark.preflight import eager_oracle
    with eager_oracle(adapter):
        oracle=adapter(inputs_embeds=fused['inputs_embeds'],attention_mask=fused['attention_mask'],position_ids=fused['prompt_positions'],use_cache=True)
    torch.testing.assert_close(out.logits,oracle.logits,atol=1e-6,rtol=1e-5)


def test_eager_oracle_gapped_matches_sdpa(native):
    from internvl_benchmark.adapter import build_adapter
    from internvl_benchmark.preflight import eager_oracle
    adapter=build_adapter(native)
    args=dict(input_ids=torch.tensor([[1,4,6]]),position_ids=torch.tensor([[0,7,14]]),use_cache=True)
    with torch.no_grad():
        actual=adapter(**args)
        with eager_oracle(adapter):
            expected=adapter(**args)
        torch.testing.assert_close(actual.logits,expected.logits,atol=1e-6,rtol=1e-5)

def test_loader_extracts_only_language_weights_from_single_safetensor(native,tmp_path):
    import importlib
    import shutil
    from safetensors.torch import save_file
    from internvl_benchmark.adapter import load_llm
    module_path=Path(importlib.import_module(type(native).__module__).__file__).parent
    for name in ['modeling_internlm2.py','configuration_internlm2.py']:
        shutil.copy(module_path/name,tmp_path/name)
    (tmp_path/'config.json').write_text(json.dumps({'llm_config':native.config.to_dict()}))
    state={'language_model.'+key:value.detach().clone() for key,value in native.state_dict().items()}
    state['vision_model.unrelated.weight']=torch.randn(3,3)
    save_file(state,str(tmp_path/'model.safetensors'))
    with pytest.raises(ValueError,match='geometry mismatch'):
        load_llm(tmp_path,'cpu')
    loaded=load_llm(tmp_path,'cpu',expected_config=None)
    assert not any(buffer.is_meta for buffer in loaded.buffers())
    assert not hasattr(loaded,'vision_model')
    for key,value in native.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key],value)


def test_aligned_attention_bias_preserves_logical_shape_values_and_causal_sdpa():
    from internvl_benchmark.adapter import aligned_attention_bias
    from torch.nn import functional as F
    bias=torch.zeros(2,1,3,5)
    bias.masked_fill_(torch.arange(5)[None,:] > (2+torch.arange(3))[:,None],float('-inf'))
    aligned=aligned_attention_bias(bias)
    assert aligned.shape==bias.shape
    assert aligned.stride(-2)%8==0
    torch.testing.assert_close(aligned,bias)
    q,k,v=torch.randn(2,4,3,8),torch.randn(2,4,5,8),torch.randn(2,4,5,8)
    torch.testing.assert_close(F.scaled_dot_product_attention(q,k,v,attn_mask=aligned),
        F.scaled_dot_product_attention(q,k,v,attn_mask=bias))

def test_prepare_visual_transfer_gathers_only_selected_cpu_rows():
    from internvl_benchmark.adapter import prepare_visual_transfer
    projected=torch.arange(2*6*4.).reshape(2,6,4)
    original=projected.clone()
    selected=prepare_visual_transfer(projected,[[4,1],[0,5]])
    assert selected.shape==(4,4)
    assert selected.is_contiguous()
    torch.testing.assert_close(selected,torch.stack([original[0,4],original[0,1],original[1,0],original[1,5]]))
    torch.testing.assert_close(projected,original)
    allkeep=prepare_visual_transfer(projected,None)
    assert allkeep.data_ptr()==projected.data_ptr()
    torch.testing.assert_close(allkeep,projected.reshape(-1,4))

def test_cpu_visual_selection_never_stacks_full_frame_sequence():
    import numpy as np
    from internvl_benchmark.adapter import prepare_visual_transfer
    class NoWholeArray(list):
        def __array__(self,*args,**kwargs):
            raise AssertionError('Top32 must never materialize full batch')
    frames=NoWholeArray([np.arange(24,dtype=np.float32).reshape(2,3,4)+100*i for i in range(2)])
    for frame in frames:
        frame.flags.writeable=False
    compact=prepare_visual_transfer(frames,[[1,4],[0,5]])
    expected=np.stack([frames[0].reshape(6,4)[1],frames[0].reshape(6,4)[4],frames[1].reshape(6,4)[0],frames[1].reshape(6,4)[5]])
    torch.testing.assert_close(compact,torch.from_numpy(expected))
