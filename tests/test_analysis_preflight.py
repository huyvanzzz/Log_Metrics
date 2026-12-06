import pytest
import torch

def test_probe_selection_keeps_short_long_and_longest_batch():
    from internvl_analysis.preflight import probe_rows
    rows=[{'input_ids':list(range(n)),'sample_id':str(n)} for n in range(20,2,-1)]
    small,stress=probe_rows(rows)
    assert [len(x['input_ids']) for x in small]==[3,20]
    assert len(stress)==16 and len(stress[0]['input_ids'])==20

def test_preflight_rejects_cpu_before_loading(monkeypatch):
    from internvl_analysis.preflight import numerical_preflight
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    with pytest.raises(RuntimeError,match='CUDA'):numerical_preflight({},0,[],None)


def test_probe_respects_configurable_batch():
    from internvl_analysis.preflight import probe_rows
    rows=[dict(input_ids=list(range(n)),sample_id=str(n)) for n in range(1,35)]
    for size in (1,8,32):
        _,stress=probe_rows(rows,batch_size=size)
        assert len(stress)==size
        assert len(stress[0]['input_ids'])==34


def test_reference_is_released_before_merged_load_and_entire_probe_inference_mode(monkeypatch):
    import weakref
    from internvl_analysis import preflight
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'set_device',lambda device:None)
    cleanup=[];monkeypatch.setattr(torch.cuda,'empty_cache',lambda:cleanup.append('released'))
    weak=[]
    class Reference:pass
    def reference(*args):
        assert torch.is_inference_mode_enabled()
        value=Reference();weak.append(weakref.ref(value));return value
    def merged(*args):
        assert weak[0]() is None and cleanup==['released']
        assert torch.is_inference_mode_enabled()
        raise RuntimeError('merge-load-sentinel')
    monkeypatch.setattr(preflight,'load_reference',reference)
    monkeypatch.setattr(preflight,'load_merged',merged)
    monkeypatch.setattr(preflight,'_generate',lambda *a,**k:[[3]])
    monkeypatch.setattr(preflight,'_prefix_logits',lambda *a,**k:[torch.zeros(1,4)])
    config=dict(artifacts=dict(model_dir='base',adapter_dir='lora',merged={'path':'merged'}))
    rows=[dict(input_ids=[1,2],sample_id='a',feature_index=0)]
    with pytest.raises(RuntimeError,match='merge-load-sentinel'):preflight.numerical_preflight(config,0,rows,[None])

def test_bounded_eager_probe_on_real_native_tiny_model(tmp_path):
    import urllib.request
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from internvl_benchmark.adapter import build_adapter
    from internvl_analysis.preflight import _native_attention_probe,_prefix_logits
    base='https://huggingface.co/OpenGVLab/InternVL2_5-2B/resolve/573169ee54df216786bb9a189e9a32a060a008cf/'
    for name in ('modeling_internlm2.py','configuration_internlm2.py'):
        (tmp_path/name).write_bytes(urllib.request.urlopen(base+name,timeout=30).read())
    cls=get_class_from_dynamic_module('modeling_internlm2.InternLM2ForCausalLM',str(tmp_path))
    cfg=get_class_from_dynamic_module('configuration_internlm2.InternLM2Config',str(tmp_path))
    model=build_adapter(cls(cfg(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128)).eval())
    row=dict(input_ids=[1,5,5,7,9],image_positions=[1,2],sample_id='tiny')
    features=[torch.randn(1,2,32)]
    report=_native_attention_probe(model,row,features)
    assert report['native_fp16_attention'] and report['chunk_equivalence']
    assert _prefix_logits(model,[row],features,[[3,4]])[0].shape==(2,64)
    assert not any(layer.attention.wqkv._forward_hooks for layer in model.model.layers)
