"""Native InternLM2 blocks with layer-local KV and prefill-only selection.

No new model weights, decoder loop or HF Cache class is introduced. GenerationMixin
owns greedy/EOS; this session owns physical masks, cache views and logical RoPE IDs.
"""
import importlib
import math
import types
import torch
from torch.nn import functional as F
from transformers import GenerationConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
from internvl_benchmark.adapter import build_adapter, efficient_attention, aligned_attention_bias, fuse_and_compact
from .selection import stage1_indices, stage2_indices, variation_indices


class LayerBuffers:
    def __init__(self, batch_capacity, capacities):
        self.batch_capacity=batch_capacity;self.capacities=list(capacities)
        self.buffers={};self.reset()

    def reset(self):
        self.used=[0]*len(self.capacities);self.batches=[0]*len(self.capacities)

    def append(self, layer, k, v):
        b,h,t,d=k.shape;end=self.used[layer]+t
        if k.shape!=v.shape or b>self.batch_capacity or end>self.capacities[layer]:
            raise ValueError('Layer KV capacity/shape exceeded')
        if self.used[layer] and self.batches[layer]!=b:raise ValueError('KV batch changed without reset')
        if layer not in self.buffers:
            shape=(self.batch_capacity,h,self.capacities[layer],d)
            self.buffers[layer]=(k.new_empty(shape),v.new_empty(shape))
        target=self.buffers[layer]
        if target[0].dtype!=k.dtype or target[0].device!=k.device or target[0].shape[1::2]!=(h,d):raise ValueError('KV geometry changed')
        target[0][:b,:,self.used[layer]:end].copy_(k);target[1][:b,:,self.used[layer]:end].copy_(v)
        self.used[layer]=end;self.batches[layer]=b
        return self.views(layer)

    def adopt(self, layer, pair):
        if layer in self.buffers and pair[0].data_ptr()==self.buffers[layer][0].data_ptr():
            if pair[0].shape[-2]!=self.used[layer]:raise ValueError('Unexpected KV view length')
            return self.views(layer)
        self.used[layer]=0
        return self.append(layer,*pair)

    def views(self,layer):
        return tuple(a[:self.batches[layer],:,:self.used[layer]] for a in self.buffers[layer])


def _gather(x,ix):
    return x.gather(1,ix[...,None].expand(-1,-1,x.shape[-1])) if x.ndim==3 else x.gather(1,ix)


def _positions(mask):
    counts=mask.sum(1)
    if not bool((counts==counts[0]).all()):raise ValueError('Unequal visual token budgets')
    return mask.nonzero()[:,1].reshape(mask.shape[0],int(counts[0]))


def _queries(mask):
    counts=mask.sum(1);width=int(counts.max())
    if not bool((counts>0).all()):raise ValueError('Empty question span')
    valid=torch.arange(width,device=mask.device)[None]<counts[:,None]
    index=torch.zeros_like(valid,dtype=torch.long);index[valid]=mask.nonzero()[:,1]
    return index,valid,counts


def _compact(state,selected,total):
    chosen=torch.zeros((selected.shape[0],total),device=selected.device,dtype=torch.bool).scatter_(1,selected,True)
    keep=state['valid'] & ((state['image']<0)|chosen.gather(1,state['image'].clamp_min(0)))
    counts=keep.sum(1);width=int(counts.max());valid=torch.arange(width,device=keep.device)[None]>=width-counts[:,None]
    ix=torch.zeros_like(valid,dtype=torch.long);ix[valid]=keep.nonzero()[:,1]
    result={k:_gather(v,ix) for k,v in state.items()}
    result['valid']=valid;result['question'] &=valid
    for name in ('image','camera'):result[name]=result[name].masked_fill(~valid,-1)
    result['pos']=result['pos'].masked_fill(~valid,0)
    result['hidden']=result['hidden'].masked_fill(~valid[...,None],0)
    return result


def _bias(valid,dtype):
    t=valid.shape[1];positions=torch.arange(t,device=valid.device)
    allowed=valid[:,None,None,:] & (positions[None,:]<=positions[:,None])[None,None]
    # Only fully padded query rows are unmasked; they remain invalid keys.
    allowed=allowed|~allowed.any(-1,keepdim=True)
    return aligned_attention_bias(torch.zeros(allowed.shape,device=valid.device,dtype=dtype).masked_fill(~allowed,torch.finfo(dtype).min))


def question_attention(q,k,bias,question,image,chunk=8):
    """Upstream FP16 reductions: head mean first, then one query mean."""
    b,h,t,d=q.shape;ix,_,counts=_queries(question);all_means=[]
    for start in range(0,ix.shape[1],chunk):
        selected=ix[:,start:start+chunk];c=selected.shape[1]
        query=q.gather(2,selected[:,None,:,None].expand(-1,h,-1,d))
        mask=bias.gather(2,selected[:,None,:,None].expand(-1,1,-1,t))
        logits=(query@k.transpose(-1,-2))/math.sqrt(d)
        p=(logits+mask).softmax(-1,dtype=torch.float32).to(q.dtype)
        columns=p.gather(3,image[:,None,None,:].expand(-1,h,c,-1))
        all_means.append(columns.mean(1))
    means=torch.cat(all_means,1)
    return torch.stack([means[row,:count].mean(0) for row,count in enumerate(counts.cpu().tolist())])


class PruningSession:
    def __init__(self,model,method,*,batch_capacity,max_prompt_length,max_new_tokens=512):
        from .config import METHODS
        if isinstance(method,str):method=next(dict(m) for m in METHODS if m['name']==method)
        self.model=build_adapter(model);self.method=method;self.total=method.get('visual_tokens',1536)
        self.schedule={s['before']:s['keep'] for s in method['stages']}
        self.batch_capacity=batch_capacity;self.max_prompt_length=max_prompt_length;self.max_new_tokens=max_new_tokens
        self.kind=method['name'];self.saved_forward=model.forward;self.saved_prepare=model.prepare_inputs_for_generation
        self.saved_attention=[l.attention.forward for l in model.model.layers]
        n=self.total;capacities=[]
        for i in range(len(model.model.layers)):
            n=self.schedule.get(i,n)
            capacities.append(max_prompt_length-self.total+n+max_new_tokens-1)
        if min(capacities)<1:raise ValueError('Invalid maximum prompt length')
        self.cache=LayerBuffers(batch_capacity,capacities);self._context=None;self._oracle=False
        self._pairs=[];self._probe=None;self._groups={};self.stages={};self.layer_counts=[]
        self.activate()

    def activate(self):
        session=self
        def forward(model,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,inputs_embeds=None,use_cache=True,return_dict=True,**kwargs):
            if not use_cache:raise ValueError('Use session.recompute for uncached oracle')
            if past_key_values is None:
                logits,past=session._prefill_active()
            else:
                if len(past_key_values)!=len(session.cache.used) or any(p[0].shape[-2]!=session.cache.used[i] or p[0].data_ptr()!=session.cache.views(i)[0].data_ptr() for i,p in enumerate(past_key_values)):raise ValueError('Foreign/stale layer cache')
                logits=session.decode(input_ids,positions=position_ids);past=tuple(session.cache.views(i) for i in range(len(session.cache.used)))
            result=CausalLMOutputWithPast(logits=logits,past_key_values=past)
            return result if return_dict else result.to_tuple()
        def prepare(model,input_ids,past_key_values=None,inputs_embeds=None,attention_mask=None,**kwargs):
            if past_key_values is None:return dict(inputs_embeds=inputs_embeds,input_ids=None,attention_mask=attention_mask,use_cache=True)
            step=input_ids.shape[1]-session.prompt_width
            return dict(input_ids=input_ids[:,-1:],position_ids=session.original_lengths[:,None]+step-1,past_key_values=past_key_values,use_cache=True)
        self.model.forward=types.MethodType(forward,self.model)
        self.model.prepare_inputs_for_generation=types.MethodType(prepare,self.model)
        for i,layer in enumerate(self.model.model.layers):
            def attention(attn,hidden_states,attention_mask=None,position_ids=None,past_key_value=None,output_attentions=False,use_cache=False,_i=i,**kw):
                if self._context is None:
                    return self.saved_attention[_i](hidden_states,attention_mask=attention_mask,position_ids=position_ids,past_key_value=past_key_value,output_attentions=output_attentions,use_cache=use_cache,**kw)
                return self._attention(_i,attn,hidden_states,attention_mask,position_ids,use_cache)
            layer.attention.forward=types.MethodType(attention,layer.attention)

    def close(self):
        self.model.forward=self.saved_forward;self.model.prepare_inputs_for_generation=self.saved_prepare
        for layer,forward in zip(self.model.model.layers,self.saved_attention):layer.attention.forward=forward
        self._context=None

    def _input(self,rows,projected):
        fused=fuse_and_compact(self.model,rows,projected,topk=False)
        valid=fused['attention_mask'].bool();b,t=valid.shape;device=valid.device
        image=torch.full((b,t),-1,device=device,dtype=torch.long);question=torch.zeros_like(valid)
        for i,row in enumerate(rows):
            offset=t-len(row['input_ids']);p=torch.as_tensor(row['image_positions'],device=device)+offset
            if p.numel()!=self.total:raise ValueError('Visual geometry mismatch')
            image[i,p]=torch.arange(self.total,device=device)
            q=torch.as_tensor(row['question_positions'],device=device,dtype=torch.long)+offset
            if q.numel()==0 or (q<offset).any() or (q>=t).any() or (image[i,q]>=0).any():raise ValueError('Invalid native question positions')
            question[i,q]=True
        state=dict(hidden=fused['inputs_embeds'],valid=valid,pos=fused['prompt_positions'],question=question,image=image,camera=torch.where(image>=0,image//(self.total//6),-1))
        bound=max(self.max_prompt_length+self.max_new_tokens,self.model.config.max_position_embeddings)
        for layer in self.model.model.layers:layer.attention._rope_seq_len=bound
        return state,fused

    def _attention(self,index,attn,hidden,bias,pos,use_cache):
        b,t,_=hidden.shape;g,d,h=attn.num_key_value_groups,attn.head_dim,attn.num_key_value_heads
        packed=attn.wqkv(hidden).view(b,t,h,g+2,d)
        q=packed[...,:g,:].reshape(b,t,h*g,d).transpose(1,2)
        k,v=packed[...,-2,:].transpose(1,2),packed[...,-1,:].transpose(1,2)
        module=importlib.import_module(type(attn).__module__)
        cos,sin=attn.rotary_emb(v,seq_len=attn._rope_seq_len)
        q,k=module.apply_rotary_pos_emb(q,k,cos,sin,pos)
        if use_cache:k,v=self.cache.append(index,k,v)
        present=(k,v) if use_cache else None
        k=module.repeat_kv(k,g);v=module.repeat_kv(v,g)
        context=self._context
        if context.get('capture') and index==self._attention_layer:
            state=context['state'];image=_positions(state['image']>=0)
            self._ranking=question_attention(q,k,bias,state['question'],image)
            if not torch.isfinite(self._ranking).all():raise ValueError('Nonfinite stage2 attention')
            if self._oracle:
                weights=((q@k.transpose(-1,-2))/math.sqrt(d)+bias).softmax(-1,dtype=torch.float32).to(q.dtype).mean(1)
                expected=torch.stack([weights[row,state['question'][row]][:,image[row]].mean(0) for row in range(b)])
                self._pairs.append((self._ranking.detach().cpu(),expected.detach().cpu()))
        with efficient_attention(hidden.device):
            out=F.scaled_dot_product_attention(q,k,v,attn_mask=bias,is_causal=False,dropout_p=0.)
        return attn.wo(out.transpose(1,2).reshape(b,t,attn.hidden_size)),None,present

    def _head(self,hidden):
        logits=self.model.output(self.model.model.norm(hidden[:,-1:])).float()
        self._bad_logits |= ~torch.isfinite(logits).all()
        return logits

    def _run_prefill(self,state,*,use_cache,frozen_stages=None,disable_pruning=False,record=True):
        stages={};counts=[];past=[];biases={};before_visual=None
        schedule={} if disable_pruning else self.schedule
        self._attention_layer=sorted(schedule)[1]-1 if self.kind=='mvpruner' and len(schedule)>1 else -1
        self._bad_logits=torch.zeros((),dtype=torch.bool,device=state['hidden'].device)
        count=self.total
        try:
            for i,layer in enumerate(self.model.model.layers):
                if i in schedule:
                    keep=schedule[i];key=str(i)
                    if frozen_stages is not None:
                        selected=frozen_stages[key].to(state['hidden'].device)
                    elif self.kind=='mvpruner' and i==0:
                        vp=_positions(state['image']>=0);qi,qvalid,_=_queries(state['question'])
                        selected,_,_=stage1_indices(_gather(state['hidden'],vp),_gather(state['hidden'],qi),qvalid,keep=keep)
                    else:
                        vp=_positions(state['image']>=0);original=_gather(state['image'],vp)
                        if self.kind=='mvpruner':local,_,_=stage2_indices(self._ranking,_gather(state['camera'],vp),keep=keep)
                        else:local=variation_indices(before_visual,_gather(state['hidden'],vp),original,keep)
                        selected=original.gather(1,local)
                    stages[key]=selected;state=_compact(state,selected,self.total);before_visual=None;count=keep
                counts.append(count)
                if self.kind=='v2drop' and i+1 in schedule and frozen_stages is None:
                    before_visual=_gather(state['hidden'],_positions(state['image']>=0))
                group=count
                if group not in biases:
                    biases[group]=_bias(state['valid'],state['hidden'].dtype)
                    if use_cache:
                        b,t=state['valid'].shape;capacity=self.cache.capacities[i]
                        mask=state['hidden'].new_zeros((self.batch_capacity,1,1,((capacity+7)//8)*8))
                        mask[:b,0,0,:t].masked_fill_(~state['valid'],torch.finfo(mask.dtype).min)
                        self._groups[group]=dict(bias=mask,prefix=t,batch=b)
                capture=self.kind=='mvpruner' and not disable_pruning and frozen_stages is None
                self._context=dict(state=state,capture=capture)
                output=layer(state['hidden'],attention_mask=biases[group],position_ids=state['pos'],use_cache=use_cache)
                state=dict(state,hidden=output[0])
                if use_cache:past.append(self.cache.adopt(i,output[-1]))
            logits=self._head(state['hidden'])
        finally:self._context=None
        if record:self.stages=stages;self.layer_counts=counts
        return logits,tuple(past)

    def _prefill_active(self):
        self.cache.reset();self._groups={};self._steps=0
        return self._run_prefill(self._source,use_cache=True,disable_pruning=self._disable_pruning)

    @torch.inference_mode()
    def prefill(self,rows,projected,*,frozen_stages=None,use_cache=True,disable_pruning=False):
        state,fused=self._input(rows,projected)
        self.original_lengths=fused['original_lengths'];self.prompt_width=fused['input_ids'].shape[1]
        self._source=state;self._disable_pruning=disable_pruning;self.cache.reset();self._groups={};self._steps=0
        if len(rows)==1:self._probe=(rows,projected)
        return self._run_prefill(state,use_cache=use_cache,frozen_stages=frozen_stages,disable_pruning=disable_pruning)

    @torch.inference_mode()
    def decode(self,token,positions=None):
        if token.ndim==1:token=token[:,None]
        b=token.shape[0];positions=self.original_lengths[:,None]+self._steps if positions is None else positions
        hidden=self.model.get_input_embeddings()(token);masks={}
        for group,g in self._groups.items():
            size=g['prefix']+self._steps+1
            masks[group]=g['bias'][:b,:,:,:size]
        try:
            self._context=dict(capture=False)
            for i,layer in enumerate(self.model.model.layers):
                output=layer(hidden,attention_mask=masks[self.layer_counts[i]],position_ids=positions,past_key_value=self.cache.views(i),use_cache=True)
                hidden=output[0];self.cache.adopt(i,output[-1])
            logits=self._head(hidden);self._steps+=1
        finally:self._context=None
        return logits

    @torch.inference_mode()
    def recompute(self,rows,projected,generated_ids,*,frozen_stages,disable_pruning=False):
        state,fused=self._input(rows,projected);b,n=generated_ids.shape;device=state['hidden'].device
        ids=generated_ids.to(device);state=dict(state)
        state['hidden']=torch.cat((state['hidden'],self.model.get_input_embeddings()(ids)),1)
        for key in ('valid','question','image','camera','pos'):
            if key=='valid':tail=torch.ones((b,n),device=device,dtype=torch.bool)
            elif key=='question':tail=torch.zeros((b,n),device=device,dtype=torch.bool)
            elif key=='pos':tail=fused['original_lengths'][:,None]+torch.arange(n,device=device)[None]
            else:tail=torch.full((b,n),-1,device=device,dtype=torch.long)
            state[key]=torch.cat((state[key],tail),1)
        return self._run_prefill(state,use_cache=False,frozen_stages=frozen_stages,disable_pruning=disable_pruning,record=False)[0]

    @torch.inference_mode()
    def last_head_diagnostic(self):
        device=self.model.get_input_embeddings().weight.device
        ids=torch.arange(1,9,device=device)[None]%self.model.config.vocab_size
        reference=self.model._native_forward(input_ids=ids,use_cache=False).logits[:,-1:]
        hidden=self.model.model(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
        return self.model.output(hidden[:,-1:]).float(),reference.float()

    @torch.inference_mode()
    def attention_diagnostics(self):
        if self.kind!='mvpruner':return []
        if self._probe is None:raise ValueError('Run a single-row short probe first')
        self._pairs=[];self._oracle=True
        try:self.prefill(*self._probe)
        finally:self._oracle=False
        return self._pairs


@torch.inference_mode()
def generate_batch(model,tokenizer,rows,projected,method,*,session=None,max_new_tokens=512,force_steps=False):
    from .config import GENERATION
    own=session is None
    if own:session=PruningSession(model,method,batch_capacity=len(rows),max_prompt_length=max(len(r['input_ids']) for r in rows),max_new_tokens=max_new_tokens)
    if max_new_tokens>session.max_new_tokens:raise ValueError('Generation exceeds KV capacity')
    state,fused=session._input(rows,projected)
    session._source=state;session.original_lengths=fused['original_lengths'];session.prompt_width=fused['input_ids'].shape[1];session._disable_pruning=False
    if len(rows)==1:session._probe=(rows,projected)
    policy=dict(GENERATION,max_new_tokens=max_new_tokens)
    if force_steps:policy['min_new_tokens']=max_new_tokens
    try:
        result=model.generate(input_ids=fused['input_ids'],inputs_embeds=fused['inputs_embeds'],attention_mask=fused['attention_mask'],generation_config=GenerationConfig(**policy))[:,session.prompt_width:].cpu().tolist()
        if bool(session._bad_logits):raise ValueError('Nonfinite generation logits')
        stages={key:value.cpu().tolist() for key,value in session.stages.items()};records=[]
        for row,ids in enumerate(result):
            stopped=policy['eos_token_id'] in ids
            if stopped:ids=ids[:ids.index(policy['eos_token_id'])+1]
            info=[dict(before=int(key),keep=len(value[row]),indices=value[row],camera_counts=[sum(v//(session.total//6)==c for v in value[row]) for c in range(6)]) for key,value in stages.items()]
            records.append(dict(prediction=tokenizer.decode(ids,skip_special_tokens=True),generated_ids=ids,generated_length=len(ids),generation_iterations=len(result[row]),stop_reason='eos' if stopped else 'length',stages=info))
        return records
    finally:
        session._context=None;session._source=None
        if own:session.close()
