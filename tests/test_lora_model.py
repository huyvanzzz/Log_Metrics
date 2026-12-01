import types
import torch
from torch import nn
from internvl_lora.model import supervised_loss, set_checkpointing

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(11,4)
        self.output=nn.Linear(4,11,bias=False)
        self.seen=[]
        self.output.register_forward_pre_hook(lambda m,a:self.seen.append(a[0].shape))
    def get_base_model(self): return self
    def model(self,inputs_embeds,**kwargs): return types.SimpleNamespace(last_hidden_state=inputs_embeds)

def test_answer_head_loss_and_gradient_match_full_logits():
    torch.manual_seed(9)
    m=Tiny(); x=torch.randn(2,5,4,requires_grad=True)
    labels=torch.tensor([[-100,-100,2,3,-100],[-100,5,-100,7,8]])
    batch=dict(inputs_embeds=x,labels=labels,attention_mask=torch.ones(2,5),position_ids=torch.arange(5)[None].expand(2,-1))
    loss,n=supervised_loss(m,batch)
    grad=torch.autograd.grad(loss,x,retain_graph=True)[0]
    assert n==5 and m.seen==[torch.Size([5,4])]
    oracle=torch.nn.functional.cross_entropy(m.output(x[:,:-1]).float().reshape(-1,11),labels[:,1:].reshape(-1),ignore_index=-100)
    torch.testing.assert_close(loss,oracle)
    torch.testing.assert_close(grad,torch.autograd.grad(oracle,x)[0])

import pytest

@pytest.fixture
def tiny_native(tmp_path):
    import requests
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    url='https://huggingface.co/OpenGVLab/InternVL2_5-2B/resolve/573169ee54df216786bb9a189e9a32a060a008cf/'
    for name in ['modeling_internlm2.py','configuration_internlm2.py']:
        response=requests.get(url+name,timeout=30); response.raise_for_status()
        (tmp_path/name).write_bytes(response.content)
    cls=get_class_from_dynamic_module('modeling_internlm2.InternLM2ForCausalLM',str(tmp_path))
    config=get_class_from_dynamic_module('configuration_internlm2.InternLM2Config',str(tmp_path))
    torch.manual_seed(14)
    return cls(config(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128))

def adapter_fixture(native):
    from peft import LoraConfig,get_peft_model
    from internvl_lora.model import TARGETS,install_attention
    model=get_peft_model(native,LoraConfig(r=2,lora_alpha=4,lora_dropout=.2,bias='none',target_modules=list(TARGETS)))
    # Nonzero B ensures parity exercises A gradients as well as B.
    with torch.no_grad():
        for n,p in model.named_parameters():
            if 'lora_B' in n: p.normal_(0,.01)
    install_attention(model)
    return model

def native_batch():
    return dict(input_ids=torch.tensor([[1,4,5,6,7],[1,3,8,2,2]]),attention_mask=torch.tensor([[1,1,1,1,1],[1,1,1,0,0]]),labels=torch.tensor([[-100,-100,5,6,7],[-100,3,8,-100,-100]]))

def test_native_packed_gqa_answer_loss_and_lora_gradient_oracle(tiny_native):
    from internvl_lora.model import native_vs_optimized
    result=native_vs_optimized(adapter_fixture(tiny_native),native_batch(),rtol=2e-4,atol=2e-6)
    assert result['adapter_gradients_verified']

def test_checkpoint_preserves_dropout_rng_and_adapter_gradients(tiny_native):
    from internvl_lora.model import supervised_loss,set_checkpointing
    model=adapter_fixture(tiny_native).train()
    params=[p for p in model.parameters() if p.requires_grad]
    torch.manual_seed(51); state=torch.get_rng_state()
    set_checkpointing(model,False)
    loss,_=supervised_loss(model,native_batch())
    expected=torch.autograd.grad(loss,params)
    torch.set_rng_state(state); set_checkpointing(model,True)
    actual,_=supervised_loss(model,native_batch())
    grads=torch.autograd.grad(actual,params)
    torch.testing.assert_close(loss,actual)
    for x,y in zip(expected,grads): torch.testing.assert_close(x,y)
    assert not tiny_native.model.gradient_checkpointing
    assert all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum()>0 for g in grads)

def test_fusion_rejects_left_padding_and_supervised_images(tiny_native):
    from internvl_lora.model import fuse_batch
    batch=native_batch(); batch['attention_mask'][1]=torch.tensor([0,0,1,1,1])
    with pytest.raises(ValueError,match='right padding'): fuse_batch(tiny_native,batch)
    batch=native_batch(); batch.update(projected=torch.randn(2,1,1,32),image_positions=[[2],[2]])
    with pytest.raises(ValueError,match='masked'): fuse_batch(tiny_native,batch)

def test_bfloat16_base_fp32_lora_and_checkpoint_gradients(tiny_native):
    tiny_native.to(torch.bfloat16)
    model=adapter_fixture(tiny_native)
    trainable=[p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype==torch.float32 for p in trainable)
    assert all(p.dtype==torch.bfloat16 for p in model.parameters() if not p.requires_grad)
    set_checkpointing(model,True)
    loss,_=supervised_loss(model,native_batch())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)

@pytest.mark.parametrize('rope_scaling',[None,{'type':'dynamic','factor':2.0},{'type':'linear','factor':2.0}])
def test_language_loader_strict_bfloat16_without_vision(tiny_native,tmp_path,rope_scaling):
    import importlib,json,shutil
    from pathlib import Path
    from safetensors.torch import save_file
    from internvl_lora.model import load_native_language
    tiny_native.config.rope_scaling=rope_scaling
    for layer in tiny_native.model.layers:
        result=layer.attention._init_rope()
        assert result is layer.attention.rotary_emb
    source=Path(importlib.import_module(type(tiny_native).__module__).__file__).parent
    dest=tmp_path/'weights'; dest.mkdir()
    for name in ['modeling_internlm2.py','configuration_internlm2.py']: shutil.copy(source/name,dest/name)
    (dest/'config.json').write_text(json.dumps({'llm_config':tiny_native.config.to_dict()}))
    state={'language_model.'+n:p.detach().clone() for n,p in tiny_native.state_dict().items()}
    state['vision_model.not_loaded']=torch.ones(3,3)
    save_file(state,str(dest/'model.safetensors'))
    loaded=load_native_language(dest,'cpu')
    assert loaded.name_or_path=='OpenGVLab/InternVL2_5-2B'
    assert loaded.config._name_or_path=='OpenGVLab/InternVL2_5-2B'
    assert loaded.config._commit_hash=='573169ee54df216786bb9a189e9a32a060a008cf'
    assert not hasattr(loaded,'vision_model') and not any(p.is_meta for p in loaded.parameters())
    assert not any(b.is_meta for b in loaded.buffers())
    assert all(p.dtype==torch.bfloat16 for p in loaded.parameters())
    for n,p in tiny_native.state_dict().items(): torch.testing.assert_close(loaded.state_dict()[n],p.to(torch.bfloat16))
    del state[next(n for n in state if n.startswith('language_model.'))]
    save_file(state,str(dest/'model.safetensors'))
    with pytest.raises(ValueError,match='Missing language weights'): load_native_language(dest,'cpu')

def test_fusion_vectorized_scatter_is_one_batch_and_preserves_inputs(tiny_native,monkeypatch):
    from internvl_lora.model import fuse_batch
    batch=native_batch(); batch['labels'][:,:2]=-100
    batch['projected']=torch.randn(2,1,2,32)
    batch['image_positions']=[[0,1],[0,1]]
    original=batch['input_ids'].clone()
    calls=[]
    original_copy=torch.Tensor.index_copy_
    def scatter(self,*args,**kwargs):
        calls.append(1)
        return original_copy(self,*args,**kwargs)
    monkeypatch.setattr(torch.Tensor,'index_copy_',scatter)
    result=fuse_batch(tiny_native,batch)
    assert calls==[1]
    torch.testing.assert_close(result['inputs_embeds'][:,:2],batch['projected'].flatten(1,-2))
    torch.testing.assert_close(result['input_ids'] if 'input_ids' in result else batch['input_ids'],original)
    torch.testing.assert_close(result['inputs_embeds'][0,2:],tiny_native.get_input_embeddings()(original)[0,2:])


def test_checkpoint_saves_only_adapter_without_base_config_network(tiny_native,tmp_path,monkeypatch):
    from internvl_lora.checkpoint import save_checkpoint,save_best_adapter,restore_checkpoint
    from safetensors.torch import load_file
    import peft.utils.save_and_load as saving
    model=adapter_fixture(tiny_native)
    model.peft_config['default'].base_model_name_or_path='OpenGVLab/InternVL2_5-2B'
    def forbidden(*args,**kwargs):raise AssertionError('Checkpoint must not fetch base config or auto-save frozen embeddings')
    monkeypatch.setattr(saving,'check_file_exists_on_hf_hub',forbidden)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1)
    path=save_checkpoint(model,opt,sched,tmp_path/'local',tmp_path/'drive',state=dict(step=1),fingerprint='x')
    state=load_file(str(path/'adapter'/'adapter_model.safetensors'))
    assert state and all('lora_' in name for name in state)
    restore_checkpoint(path,model,opt,sched,fingerprint='x')
    best=save_best_adapter(model,tmp_path/'best',fingerprint='x',epoch=1,validation_loss=1.)
    assert all('lora_' in name for name in load_file(str(best/'adapter_model.safetensors')))


def test_padded_preflight_runs_native_oracle_on_distinct_real_lengths(tiny_native,monkeypatch):
    import numpy as np
    import internvl_lora.cache
    from internvl_lora.model import padded_preflight
    model=adapter_fixture(tiny_native)
    source=native_batch();rows=[]
    for i,n in enumerate([5,3]):
        rows.append(dict(sample_id=str(i),input_ids=source['input_ids'][i,:n].numpy(),
            labels=source['labels'][i,:n].numpy(),image_positions=np.array([0]),feature_index=i))
    monkeypatch.setattr(internvl_lora.cache,'open_cache',lambda _:np.zeros((2,1,32),dtype=np.float16))
    result=padded_preflight(model,rows,{})
    assert result['right_padding_verified'] and result['adapter_gradients_verified']
    assert result['batch_size']==2 and result['sequence_lengths']==[3,5]

def test_full_native_geometry_has_120_targets_and_31457280_lora_parameters(tiny_native,monkeypatch):
    from peft import LoraConfig,get_peft_model
    from internvl_lora.model import TARGETS
    config=type(tiny_native.config)(vocab_size=92553,hidden_size=2048,intermediate_size=8192,num_hidden_layers=24,num_attention_heads=16,num_key_value_heads=8,max_position_embeddings=128)
    with torch.device('meta'):
        native=type(tiny_native)(config)
        targets=[n for n,_ in native.named_modules() if any(n.endswith(t) for t in TARGETS)]
        assert len(targets)==120
        import internvl_lora.model as training
        native.name_or_path=training.MODEL_ID
        monkeypatch.setattr(training,'load_native_language',lambda *args,**kwargs:native)
        model=training.load_training_model('fixture','cpu')
    assert model.peft_config['default'].base_model_name_or_path==training.MODEL_ID
    assert model.peft_config['default'].revision==training.MODEL_REVISION
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==31457280
    assert all('lora_' in n for n,p in model.named_parameters() if p.requires_grad)
    for layer in range(24): assert sum(n.startswith(f'model.layers.{layer}.') for n in targets)==5
    assert not hasattr(native,'vision_model')
