"""Native InternLM2 inference with compact physical KV and preserved rotary positions."""
import contextlib
import importlib
import json
import types
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import LogitsProcessor, LogitsProcessorList
from transformers.modeling_outputs import CausalLMOutputWithPast

REVISION = '573169ee54df216786bb9a189e9a32a060a008cf'
EOS, PAD = 92542, 2


def efficient_attention(device):
    if torch.device(device).type != 'cuda':
        return contextlib.nullcontext()
    from torch.nn.attention import sdpa_kernel, SDPBackend
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])


def aligned_attention_bias(bias, alignment=8):
    """Align physical row strides for CUTLASS without adding logical KV tokens."""
    if bias is None or bias.ndim<2 or (bias.stride(-1)==1 and bias.stride(-2)%alignment==0):
        return bias
    width=bias.shape[-1]
    storage=torch.empty((*bias.shape[:-1],((width+alignment-1)//alignment)*alignment),
                        device=bias.device,dtype=bias.dtype)
    logical=storage[..., :width]
    logical.copy_(bias)
    return logical


def load_llm(model_dir, device, *, expected_config='production'):
    """Read only language_model tensors; never instantiate vision or projector."""
    from safetensors import safe_open
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    p = Path(model_dir)
    raw = json.loads((p / 'config.json').read_text())['llm_config']
    if expected_config == 'production':
        expected_config=dict(num_hidden_layers=24,hidden_size=2048,num_attention_heads=16,num_key_value_heads=8,vocab_size=92553)
    if expected_config is not None:
        for name,value in expected_config.items():
            if raw.get(name)!=value:
                raise ValueError(f'Checkpoint geometry mismatch {name}: {raw.get(name)} != {value}')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    raw['attn_implementation'] = 'eager'
    raw['_attn_implementation'] = 'eager'
    cfg_cls = get_class_from_dynamic_module('configuration_internlm2.InternLM2Config', str(p))
    cls = get_class_from_dynamic_module('modeling_internlm2.InternLM2ForCausalLM', str(p))
    cfg = cfg_cls(**raw)
    cfg.attn_implementation = 'eager'
    cfg._attn_implementation = 'eager'
    with torch.device('meta'):
        model = cls(cfg)
    expected = set(model.state_dict())
    found = set()
    # safe_open.get_tensor only touches selected language tensors, including single-file checkpoints.
    for file in sorted(p.glob('*.safetensors')):
        with safe_open(str(file), framework='pt', device='cpu') as handle:
            for key in handle.keys():
                if not key.startswith('language_model.'):
                    continue
                name = key[len('language_model.'):]
                if name not in expected or name in found:
                    raise ValueError(f'Unexpected or duplicate language weight: {key}')
                tensor = handle.get_tensor(key).to(device=device, dtype=torch.float16 if torch.device(device).type == 'cuda' else torch.float32)
                model.load_state_dict({name: tensor}, strict=False, assign=True)
                found.add(name)
    if found != expected:
        raise ValueError(f'Missing language weights: {sorted(expected-found)}')
    # Rotary buffers were created on meta too. Recreate native RoPE on the target device.
    for layer in model.model.layers:
        layer.attention._init_rope().to(device=device, dtype=torch.float16 if torch.device(device).type == 'cuda' else torch.float32)
    if hasattr(model,'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    return model.eval()


def _sdpa(self, hidden_states, attention_mask=None, position_ids=None,
          past_key_value=None, output_attentions=False, use_cache=False, **kwargs):
    if output_attentions:
        raise ValueError('SDPA benchmark does not materialize attention matrices')
    b, t, _ = hidden_states.shape
    g, d, h = self.num_key_value_groups, self.head_dim, self.num_key_value_heads
    packed = self.wqkv(hidden_states).view(b, t, h, g + 2, d)
    q = packed[..., :g, :].reshape(b, t, h*g, d).transpose(1, 2)
    k, v = packed[..., -2, :].transpose(1, 2), packed[..., -1, :].transpose(1, 2)
    past_len = 0 if past_key_value is None else past_key_value[0].shape[-2]
    if position_ids is None:
        position_ids = torch.arange(past_len, past_len+t, device=q.device)[None]
    # Native code sizes RoPE by compact KV length, which is invalid after pruning.
    seq_len = max(past_len+t, getattr(self, '_rope_seq_len', self.max_position_embeddings))
    module = importlib.import_module(type(self).__module__)
    cos, sin = self.rotary_emb(v, seq_len=seq_len)
    q, k = module.apply_rotary_pos_emb(q, k, cos, sin, position_ids)
    if past_key_value is not None:
        k = torch.cat((past_key_value[0], k), dim=2)
        v = torch.cat((past_key_value[1], v), dim=2)
    cache = (k, v) if use_cache else None
    k = module.repeat_kv(k, g)
    v = module.repeat_kv(v, g)
    if attention_mask is None:
        # Explicit bottom-right causal mask for chunked cached decoding.
        if t > 1 and past_len:
            attention_mask = torch.arange(k.shape[-2], device=q.device)[None,:] <= (past_len+torch.arange(t,device=q.device))[:,None]
        causal = t > 1 and past_len == 0
    else:
        causal = False
    if q.device.type=='cuda' and attention_mask is not None:
        if attention_mask.dtype==torch.bool:
            attention_mask=torch.zeros_like(attention_mask,dtype=q.dtype).masked_fill_(~attention_mask,float('-inf'))
        attention_mask=aligned_attention_bias(attention_mask)
    with efficient_attention(q.device):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=causal, dropout_p=0.)
    out = self.wo(out.transpose(1,2).reshape(b,t,self.hidden_size))
    return out, None, cache


def _last_forward(self, input_ids=None, attention_mask=None, position_ids=None,
                  past_key_values=None, inputs_embeds=None, use_cache=None,
                  output_attentions=None, output_hidden_states=None, return_dict=True,
                  prompt_positions=None, original_lengths=None, **kwargs):
    if kwargs.get('labels') is not None:
        raise ValueError('Inference-only last-position head does not support labels')
    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask,
        position_ids=position_ids, past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,use_cache=use_cache,output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,return_dict=True)
    logits = self.output(outputs.last_hidden_state[:, -1:, :]).float()
    result = CausalLMOutputWithPast(logits=logits,past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,attentions=outputs.attentions)
    return result if return_dict else result.to_tuple()


def _prepare(self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None,
             prompt_positions=None, original_lengths=None, **kwargs):
    if past_key_values is None:
        return dict(inputs_embeds=inputs_embeds, input_ids=None if inputs_embeds is not None else input_ids,
                    position_ids=prompt_positions, attention_mask=attention_mask,use_cache=True)
    prompt_width = prompt_positions.shape[1]
    generated_count = input_ids.shape[1]-prompt_width
    positions = original_lengths[:,None]+generated_count-1
    return dict(input_ids=input_ids[:,-1:],position_ids=positions,
                attention_mask=attention_mask,past_key_values=past_key_values,use_cache=True)


def _prepare_aligned_decoder_mask(self, *args, **kwargs):
    mask=self._native_prepare_decoder_attention_mask(*args, **kwargs)
    # Align once per decoder invocation, shared by all layers.
    return aligned_attention_bias(mask) if mask is not None and mask.device.type=='cuda' else mask


def build_adapter(native):
    if hasattr(native, '_native_forward'):
        return native
    native.model._native_prepare_decoder_attention_mask=native.model._prepare_decoder_attention_mask
    native.model._prepare_decoder_attention_mask=types.MethodType(_prepare_aligned_decoder_mask,native.model)
    native._native_forward = native.forward
    native.forward = types.MethodType(_last_forward,native)
    native.prepare_inputs_for_generation = types.MethodType(_prepare,native)
    for layer in native.model.layers:
        attn=layer.attention
        attn._native_forward=attn.forward
        attn.forward=types.MethodType(_sdpa,attn)
    native.eval()
    return native


def prepare_visual_transfer(projected, selections=None):
    """Gather cached CPU frames before stacking, pinning, or H2D transfer."""
    import numpy as np
    if torch.is_tensor(projected):
        if projected.device.type!='cpu':
            raise ValueError('Projected cache features must remain on CPU until visual selection')
        projected=projected.flatten(1,-2)
        flat=projected.reshape(-1,projected.shape[-1])
        if selections is None:
            return flat.contiguous()
        count=projected.shape[1]
        indices=torch.tensor([batch*count+int(index) for batch,selection in enumerate(selections)
                              for index in selection],dtype=torch.long)
        return flat.index_select(0,indices)
    if selections is not None:
        # np.take copies only selected rows, including from readonly memmaps.
        selected=[np.take(frame.reshape(-1,frame.shape[-1]),selection,axis=0)
                  for frame,selection in zip(projected,selections)]
        compact=np.concatenate(selected,axis=0)
    else:
        stacked=projected if isinstance(projected,np.ndarray) else np.stack(list(projected))
        compact=np.ascontiguousarray(stacked.reshape(-1,stacked.shape[-1]))
        if not compact.flags.writeable:
            compact=compact.copy()
    return torch.from_numpy(compact)


def fuse_and_compact(adapter, rows, projected, *, topk=False, device=None, rope_extra=512):
    """rope_extra: generated tokens the RoPE table must cover beyond the longest prompt. After pruning the
    compact KV is shorter than the original positions, so _sdpa sizes RoPE by this bound (prompt + rope_extra),
    not by the KV length; a decode position past it is an out-of-bounds gather. Default 512 = the benchmark's
    generation limit; callers that generate more (Prune2Drive TPE on test_llama, 1024) pass their max_new_tokens.
    Only the slice length changes: the native table already holds max_position_embeddings rows."""
    import numpy as np
    if type(rope_extra) is not int or rope_extra < 1:
        raise ValueError('rope_extra must be a positive integer')
    embed=adapter.get_input_embeddings()
    device=torch.device(device or embed.weight.device)
    dtype=embed.weight.dtype
    def transfer(tensor):
        if device.type=='cuda' and tensor.device.type=='cpu':
            tensor=tensor.pin_memory()
        return tensor.to(device=device,non_blocking=device.type=='cuda')
    if len(projected)!=len(rows) or not len(projected):
        raise ValueError('Projected feature batch must match rows')
    frame_shape=tuple(projected[0].shape)
    if len(frame_shape)<2 or any(tuple(frame.shape)!=frame_shape for frame in projected):
        raise ValueError('Projected frames must share visual token and hidden dimensions')
    visual_count=int(np.prod(frame_shape[:-1]))
    rotary_bound=max(len(row['input_ids']) for row in rows)+rope_extra
    for layer in adapter.model.layers:
        layer.attention._rope_seq_len=rotary_bound
    packed=[]
    # All validation and layout construction stays on CPU. One embedding call and scatter per batch.
    for row in rows:
        tokens=np.asarray(row['input_ids'],dtype=np.int64)
        image=np.asarray(row['image_positions'],dtype=np.int64).reshape(-1)
        if image.size!=visual_count or np.unique(image).size!=image.size or np.any(image<0) or np.any(image>=tokens.size):
            raise ValueError('image_positions must uniquely match projected visual tokens')
        selection=np.asarray(row['selection'],dtype=np.int64).reshape(-1) if topk else np.arange(visual_count)
        if np.unique(selection).size!=selection.size or np.any(selection<0) or np.any(selection>=visual_count):
            raise ValueError('Invalid visual selection')
        keep=np.ones(tokens.size,dtype=bool)
        keep[image]=False
        keep[image[selection]]=True
        positions=np.flatnonzero(keep)
        # Search in original positions guarantees canonical sequence order even for unsorted selections.
        dest=np.searchsorted(positions,image[selection])
        packed.append((tokens[keep],positions,tokens.size,dest,selection))
    width=max(item[0].size for item in packed)
    ids=np.full((len(rows),width),PAD,dtype=np.int64)
    mask=np.zeros_like(ids)
    positions=np.zeros_like(ids)
    target=[]
    for i,(tokens,pos,_,dest,selection) in enumerate(packed):
        n=tokens.size
        ids[i,-n:]=tokens; mask[i,-n:]=1; positions[i,-n:]=pos
        target.extend((i*width+width-n+dest).tolist())
    ids=transfer(torch.from_numpy(ids))
    mask=transfer(torch.from_numpy(mask))
    positions=transfer(torch.from_numpy(positions))
    values=embed(ids).masked_fill(~mask.bool()[...,None],0)
    target=transfer(torch.tensor(target,dtype=torch.long))
    selected=prepare_visual_transfer(projected,[item[4] for item in packed] if topk else None)
    selected=transfer(selected).to(dtype=dtype)
    values.view(-1,values.shape[-1])[target]=selected
    return dict(input_ids=ids,inputs_embeds=values,attention_mask=mask,prompt_positions=positions,
                original_lengths=transfer(torch.tensor([item[2] for item in packed],dtype=torch.long)))


class QuotaLogitsProcessor(LogitsProcessor):
    def __init__(self, quotas, prompt_width, eos=EOS, device=None):
        self.quotas=torch.as_tensor(quotas,device=device)
        if not ((self.quotas>=1)&(self.quotas<=512)).all():
            raise ValueError('Quotas must be 1..512')
        self.prompt_width,self.eos=prompt_width,eos
    def __call__(self,input_ids,scores):
        step=input_ids.shape[1]-self.prompt_width
        force=step>=self.quotas-1
        scores[:,self.eos]=-torch.inf
        scores.masked_fill_(force[:,None],-torch.inf)
        scores[:,self.eos]=torch.where(force,torch.zeros_like(scores[:,self.eos]),scores[:,self.eos])
        return scores


@torch.inference_mode()
def generate_batch(adapter,tokenizer,rows,projected,*,topk=False):
    fused=fuse_and_compact(adapter,rows,projected,topk=topk)
    quotas=[int(r['quota']) for r in rows]
    width=fused['input_ids'].shape[1]
    processor=QuotaLogitsProcessor(quotas,width,device=fused['input_ids'].device)
    outputs=adapter.generate(**fused,do_sample=False,num_beams=1,max_new_tokens=max(quotas),
        eos_token_id=EOS,pad_token_id=PAD,use_cache=True,repetition_penalty=1.0,no_repeat_ngram_size=0,
        logits_processor=LogitsProcessorList([processor]))
    generated=outputs[:,width:].cpu().tolist()
    return [dict(prediction=tokenizer.decode(ids[:q],skip_special_tokens=True),generated_ids=ids[:q],quota=q)
            for ids,q in zip(generated,quotas)]
