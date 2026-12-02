"""Independent language-only InternLM2 LoRA training path."""
import importlib
import json
import types
from pathlib import Path
import torch
from torch.nn import functional as F
from .backend import fused_context

MODEL_ID='OpenGVLab/InternVL2_5-2B'
MODEL_REVISION='573169ee54df216786bb9a189e9a32a060a008cf'

TARGETS=('attention.wqkv','attention.wo','feed_forward.w1','feed_forward.w2','feed_forward.w3')

def base_model(model):
    return model.get_base_model() if hasattr(model,'get_base_model') else model

def training_attention(self,hidden_states,attention_mask=None,position_ids=None,past_key_value=None,output_attentions=False,use_cache=False,**kwargs):
    if past_key_value is not None or use_cache or output_attentions: raise ValueError('Training attention forbids cache/attention outputs')
    b,t,_=hidden_states.shape; g=self.num_key_value_groups; h=self.num_key_value_heads; d=self.head_dim
    packed=self.wqkv(hidden_states).view(b,t,h,g+2,d)
    q=packed[...,:g,:].reshape(b,t,h*g,d).transpose(1,2)
    k=packed[...,-2,:].transpose(1,2); v=packed[...,-1,:].transpose(1,2)
    native=importlib.import_module(type(self).__module__)
    cos,sin=self.rotary_emb(v,seq_len=t)
    if position_ids is None: position_ids=torch.arange(t,device=q.device)[None]
    q,k=native.apply_rotary_pos_emb(q,k,cos,sin,position_ids)
    # Right padded training: valid queries cannot attend to later padding.
    if getattr(self,'_training_backend','sdpa')=='flash_attention_2':
        from flash_attn import flash_attn_func
        out=flash_attn_func(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),dropout_p=0.,causal=True).reshape(b,t,self.hidden_size)
    else:
        k=native.repeat_kv(k,g); v=native.repeat_kv(v,g)
        with fused_context(q.device): out=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.)
        out=out.transpose(1,2).reshape(b,t,self.hidden_size)
    return self.wo(out),None,None

def install_attention(model,backend='sdpa'):
    decoder=base_model(model).model
    if not hasattr(decoder,'_training_native_mask'):
        decoder._training_native_mask=decoder._prepare_decoder_attention_mask
    # Native mask construction allocates B,T,T although fused causal attention
    # does not consume it. Public loss/fusion validate right padding first.
    decoder._prepare_decoder_attention_mask=types.MethodType(lambda self,*args,**kwargs:None,decoder)
    for layer in decoder.layers:
        attn=layer.attention
        if not hasattr(attn,'_training_native_forward'): attn._training_native_forward=attn.forward
        attn._training_backend=backend
        attn.forward=types.MethodType(training_attention,attn)

def set_checkpointing(model,enabled):
    native=base_model(model)
    if hasattr(native,'gradient_checkpointing_disable'): native.gradient_checkpointing_disable()
    native.model.gradient_checkpointing=False
    for layer in native.model.layers:
        if not hasattr(layer,'_training_uncheckpointed_forward'): layer._training_uncheckpointed_forward=layer.forward
        def forward(self,*args,**kwargs):
            if self.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                return checkpoint(self._training_uncheckpointed_forward,*args,use_reentrant=False,preserve_rng_state=True,**kwargs)
            return self._training_uncheckpointed_forward(*args,**kwargs)
        layer.forward=types.MethodType(forward,layer) if enabled else layer._training_uncheckpointed_forward
    native._training_checkpointing=bool(enabled)

def fuse_batch(model,batch,device=None):
    """Validate on CPU, pin bounded buffers, transfer once and scatter once."""
    native=base_model(model); embed=native.get_input_embeddings()
    device=torch.device(device or embed.weight.device)
    ids=batch['input_ids'].detach().to('cpu')
    labels=batch['labels'].detach().to('cpu')
    mask=batch.get('attention_mask',ids.ne(2)).detach().to('cpu')
    if ids.ndim!=2 or labels.shape!=ids.shape or mask.shape!=ids.shape: raise ValueError('Expected B,T ids, labels, mask')
    if ((mask!=0)&(mask!=1)).any() or (mask[:,1:]>mask[:,:-1]).any(): raise ValueError('Training requires binary right padding')
    if labels.masked_select(~mask.bool()).ne(-100).any(): raise ValueError('Padding labels must be ignored')
    def transfer(value,dtype=None):
        value=value.contiguous()
        if device.type=='cuda' and value.device.type=='cpu' and not value.is_pinned(): value=value.pin_memory()
        return value.to(device=device,dtype=dtype,non_blocking=device.type=='cuda')
    target=None; features=None
    if 'projected' in batch:
        features=batch['projected'].detach().to('cpu').flatten(1,-2)
        if features.ndim!=3 or features.shape[0]!=ids.shape[0] or features.shape[-1]!=embed.weight.shape[-1]: raise ValueError('Projected geometry mismatch')
        positions=batch['image_positions']
        if len(positions)!=len(ids): raise ValueError('Image position rows mismatch')
        indices=[]
        for row,pos in enumerate(positions):
            pos=torch.as_tensor(pos,dtype=torch.long,device='cpu').flatten()
            if len(pos)!=features.shape[1] or len(pos.unique())!=len(pos) or (pos<0).any() or (pos>=ids.shape[1]).any(): raise ValueError('Invalid image positions')
            if labels[row,pos].ne(-100).any() or (~mask[row,pos].bool()).any(): raise ValueError('Image positions must be masked valid tokens')
            indices.append(pos+row*ids.shape[1])
        target=torch.cat(indices)
    position_ids=mask.long().cumsum(-1).sub(1).clamp_min(0)
    values=embed(transfer(ids))
    if features is not None:
        values.reshape(-1,values.shape[-1]).index_copy_(0,transfer(target),transfer(features.reshape(-1,features.shape[-1]),values.dtype))
    return dict(inputs_embeds=values,attention_mask=transfer(mask),position_ids=transfer(position_ids),labels=transfer(labels))

def supervised_loss(model,batch):
    native=base_model(model)
    already_fused='inputs_embeds' in batch
    fused=batch if already_fused else fuse_batch(model,batch)
    mask=fused.get('attention_mask') if already_fused else None
    if mask is not None:
        if mask.ndim!=2 or ((mask!=0)&(mask!=1)).any() or (mask[:,1:]>mask[:,:-1]).any(): raise ValueError('Training requires a binary right padding mask')
        if fused['labels'].masked_select(~mask.bool()).ne(-100).any(): raise ValueError('Padding labels must be ignored')
    labels=fused['labels'][:,1:]
    selected=labels.ne(-100)
    count=int(selected.sum())
    if not count: raise ValueError('Batch has no supervised answer tokens')
    outputs=native.model(**{k:v for k,v in fused.items() if k!='labels'},use_cache=False,return_dict=True)
    hidden=outputs.last_hidden_state[:,:-1][selected]
    logits=native.output(hidden).float()
    return F.cross_entropy(logits,labels[selected]),count

def load_native_language(model_dir,device,*,expected_geometry=None):
    from safetensors import safe_open
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    p=Path(model_dir); raw=json.loads((p/'config.json').read_text(encoding='utf-8'))['llm_config']
    if expected_geometry is not None and any(raw.get(k)!=v for k,v in expected_geometry.items()): raise ValueError('Checkpoint geometry mismatch')
    cfg_cls=get_class_from_dynamic_module('configuration_internlm2.InternLM2Config',str(p))
    cls=get_class_from_dynamic_module('modeling_internlm2.InternLM2ForCausalLM',str(p))
    raw.update(attn_implementation='eager',_attn_implementation='eager',use_cache=False)
    with torch.device('meta'): native=cls(cfg_cls(**raw))
    expected=set(native.state_dict()); found=set()
    for file in sorted(p.glob('*.safetensors')):
        with safe_open(str(file),framework='pt',device='cpu') as handle:
            for key in handle.keys():
                if not key.startswith('language_model.'): continue
                name=key[len('language_model.'):]
                if name not in expected or name in found: raise ValueError(f'Unexpected/duplicate language weight {key}')
                tensor=handle.get_tensor(key).to(device=device,dtype=torch.bfloat16)
                native.load_state_dict({name:tensor},strict=False,assign=True); found.add(name)
    if found!=expected: raise ValueError(f'Missing language weights: {sorted(expected-found)}')
    for layer in native.model.layers: layer.attention._init_rope().to(device=device,dtype=torch.bfloat16)
    native.name_or_path=MODEL_ID
    native.config._name_or_path=MODEL_ID
    native.config._commit_hash=MODEL_REVISION
    native.config.revision=MODEL_REVISION
    return native

def load_training_model(model_dir,device='cuda:0',*,backend='sdpa',checkpointing=False):
    from peft import LoraConfig,get_peft_model
    from .backend import verify_backend
    if torch.device(device).type=='cuda': verify_backend(backend,device)
    geometry=dict(num_hidden_layers=24,hidden_size=2048,num_attention_heads=16,num_key_value_heads=8,vocab_size=92553)
    native=load_native_language(model_dir,device,expected_geometry=geometry)
    targets=[n for n,_ in native.named_modules() if any(n.endswith(t) for t in TARGETS)]
    if len(targets)!=120: raise ValueError(f'Expected 120 LoRA modules, got {len(targets)}')
    native.requires_grad_(False)
    model=get_peft_model(native,LoraConfig(r=32,lora_alpha=64,lora_dropout=.05,bias='none',target_modules=targets,base_model_name_or_path=MODEL_ID,revision=MODEL_REVISION))
    for name,param in model.named_parameters():
        if param.requires_grad:
            if 'lora_' not in name: raise ValueError(f'Unexpected trainable base parameter {name}')
            param.data=param.data.float()
    count=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count!=31457280: raise ValueError(f'Expected 31457280 trainable parameters, got {count}')
    install_attention(model,backend); set_checkpointing(model,checkpointing)
    return model.train()

def native_vs_optimized(model,batch,*,rtol=.02,atol=.002):
    """Real native attention + full vocabulary head loss/adapter-gradient oracle."""
    native=base_model(model); was_training=model.training; checkpointing=getattr(native,'_training_checkpointing',False)
    trainables=[p for p in model.parameters() if p.requires_grad]
    rng=torch.get_rng_state(); cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    saved_grads=[None if p.grad is None else p.grad.detach().clone() for p in trainables]
    attentions=[layer.attention for layer in native.model.layers]
    forwards=[a.forward for a in attentions]
    decoder=native.model
    mask_forward=decoder._prepare_decoder_attention_mask
    try:
        model.eval(); set_checkpointing(model,False)
        for layer in native.model.layers:
            def eval_ckpt(self,*args,**kwargs):
                if torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    return checkpoint(self._training_uncheckpointed_forward,*args,use_reentrant=False,preserve_rng_state=True,**kwargs)
                return self._training_uncheckpointed_forward(*args,**kwargs)
            layer.forward=types.MethodType(eval_ckpt,layer)
        for a in attentions: a.forward=a._training_native_forward
        decoder._prepare_decoder_attention_mask=decoder._training_native_mask
        fused=fuse_batch(model,batch) if 'inputs_embeds' not in batch else batch
        hidden=native.model(**{k:v for k,v in fused.items() if k!='labels'},use_cache=False,return_dict=True).last_hidden_state
        logits=native.output(hidden).float()
        expected=F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),fused['labels'][:,1:].reshape(-1),ignore_index=-100)
        grads=torch.autograd.grad(expected,trainables)
        expected_val=expected.detach().clone()
        del hidden,logits,expected,fused
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        for a,f in zip(attentions,forwards): a.forward=f
        decoder._prepare_decoder_attention_mask=mask_forward
        actual,_=supervised_loss(model,batch)
        actual_grads=torch.autograd.grad(actual,trainables)
        is_bf16=native.get_input_embeddings().weight.dtype==torch.bfloat16
        loss_atol=max(atol,.05) if is_bf16 else atol
        torch.testing.assert_close(actual,expected_val,rtol=rtol,atol=loss_atol)
        max_abs=0.;max_rel_l2=0.;min_cos=1.
        for a,b in zip(actual_grads,grads):
            if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
                raise AssertionError('Nonfinite preflight gradients')
            max_abs=max(max_abs,float((a-b).abs().max()))
            bnorm=float(b.norm())
            if bnorm>0:
                max_rel_l2=max(max_rel_l2,float((a-b).norm()/bnorm))
                min_cos=min(min_cos,float(F.cosine_similarity(a.flatten(),b.flatten(),dim=0)))
            if not is_bf16:
                torch.testing.assert_close(a,b,rtol=rtol,atol=atol)
        head_diff=0.
        if is_bf16:
            if min_cos<.99:
                raise AssertionError(f'BF16 native vs SDPA gradient cosine {min_cos:.6f} < 0.99 (max_abs={max_abs:.5f})')
            # Verify answer-only head matches full-vocab head under the exact same SDPA attention.
            fused_opt=fuse_batch(model,batch) if 'inputs_embeds' not in batch else batch
            with torch.no_grad():
                h_opt=native.model(**{k:v for k,v in fused_opt.items() if k!='labels'},use_cache=False,return_dict=True).last_hidden_state
                full_opt=F.cross_entropy(native.output(h_opt).float()[:,:-1].reshape(-1,native.output.out_features),fused_opt['labels'][:,1:].reshape(-1),ignore_index=-100)
                head_diff=float((actual.detach()-full_opt).abs())
                torch.testing.assert_close(actual.detach(),full_opt,rtol=1e-3,atol=1e-4)
                del h_opt,full_opt,fused_opt
        return dict(native_loss=float(expected_val),optimized_loss=float(actual.detach()),
                    max_grad_abs=max_abs,max_grad_rel_l2=max_rel_l2,min_grad_cosine=min_cos,
                    answer_head_loss_diff=head_diff,adapter_gradients_verified=True)
    finally:
        decoder._prepare_decoder_attention_mask=mask_forward
        for a,f in zip(attentions,forwards): a.forward=f
        set_checkpointing(model,checkpointing); model.train(was_training)
        for p,g in zip(trainables,saved_grads): p.grad=g
        torch.set_rng_state(rng)
        if cuda is not None: torch.cuda.set_rng_state_all(cuda)


def padded_preflight(model,dataset,cache_receipt):
    from .data import preflight_batch
    batch=preflight_batch(dataset,cache_receipt)
    lengths=batch['attention_mask'].sum(-1).tolist()
    if len(lengths)!=2 or lengths[0]==lengths[1]:
        raise ValueError('Native preflight must exercise real right padding')
    result=native_vs_optimized(model,batch)
    return dict(result,batch_size=2,sequence_lengths=lengths,right_padding_verified=True)
