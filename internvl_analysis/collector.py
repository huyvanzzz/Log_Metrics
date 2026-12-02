"""Selected-row InternLM2 attention, direct-decoder replay and fixed-answer scoring.

Rows are physical padded sequence indices. Attention is reconstructed in FP32
from the actual (possibly LoRA-adapted) projection output; it is not attribution.
"""
import importlib
import inspect
import torch


def _decoder_args(batch):
    values={k:batch[k] for k in ('attention_mask','inputs_embeds') if k in batch}
    if 'inputs_embeds' not in values: values['input_ids']=batch['input_ids']
    positions=batch.get('position_ids',batch.get('prompt_positions'))
    if positions is not None: values['position_ids']=positions
    return dict(**values,use_cache=False,output_attentions=False,return_dict=True)


def _rows(rows,mask,name):
    if len(rows)!=mask.shape[0]:raise ValueError(name+' batch mismatch')
    result=[]
    for i,positions in enumerate(rows):
        p=torch.as_tensor(positions,dtype=torch.long,device=mask.device).reshape(-1)
        if p.numel() and ((p<0).any() or (p>=mask.shape[1]).any()):raise ValueError(name+' outside sequence')
        if p.numel() and not mask[i,p].all():raise ValueError(name+' selects padding')
        if p.unique().numel()!=p.numel():raise ValueError(name+' contains duplicate positions')
        result.append(p)
    return result


class AttentionObserver:
    """Context manager observing selected layers without changing their outputs."""
    def __init__(self,model,batch,queries,image_positions,*,layer_ids=None,query_groups=None,prompt_mask=None,query_chunk_size=8):
        if query_chunk_size<1:raise ValueError('query_chunk_size must be positive')
        self.model=model;self.batch=batch;self.mask=batch['attention_mask'].bool()
        self.images=_rows(image_positions,self.mask,'image positions')
        if len({p.numel() for p in self.images})!=1:raise ValueError('visual counts must match')
        self.layers=tuple(range(len(model.model.layers))) if layer_ids is None else tuple(layer_ids)
        if len(set(self.layers))!=len(self.layers) or any(i<0 or i>=len(model.model.layers) for i in self.layers):raise ValueError('invalid layer_ids')
        self.queries={'visual':_rows(queries,self.mask,'queries')}
        self.queries.update({name:_rows(rows,self.mask,'target queries') for name,rows in (query_groups or {}).items()})
        if query_groups and ('visual' in query_groups or 'groups' in query_groups):raise ValueError('reserved query group name')
        self.prompt_mask=None if prompt_mask is None else torch.as_tensor(prompt_mask,device=self.mask.device,dtype=torch.bool)
        if self.prompt_mask is not None:
            if self.prompt_mask.shape!=self.mask.shape or (self.prompt_mask & ~self.mask).any():raise ValueError('invalid prompt_mask')
            if any(not self.prompt_mask[i,p].all() for i,p in enumerate(self.images)):raise ValueError('visual keys must be in prompt_mask')
        self.chunk=query_chunk_size;self.handles=[];self.state={};self.results={};self.seen=set()
        shape=(self.mask.shape[0],len(self.layers),self.images[0].numel())
        for name in self.queries:self.results[name]=torch.zeros(shape,dtype=torch.float32)
        if self.prompt_mask is not None:self.results['groups']=torch.zeros((*shape[:2],3),dtype=torch.float32)

    def __enter__(self):
        try:
            for axis,index in enumerate(self.layers):
                attn=self.model.model.layers[index].attention
                def pre(module,args,kwargs,index=index):
                    bound=inspect.signature(module.forward).bind_partial(*args,**kwargs).arguments
                    self.state[index]={name:bound.get(name) for name in ('position_ids','past_key_value')}
                def projected(module,args,output,attn=attn,index=index,axis=axis):
                    self._capture(attn,index,axis,output)
                self.handles.append(attn.register_forward_pre_hook(pre,with_kwargs=True))
                self.handles.append(attn.wqkv.register_forward_hook(projected))
        except BaseException:
            self.__exit__(None,None,None);raise
        return self

    def __exit__(self,*args):
        for handle in self.handles:handle.remove()
        self.handles.clear();self.state.clear()

    def _capture(self,attn,index,axis,packed):
        state=self.state.pop(index)
        if state.get('past_key_value') is not None:raise ValueError('collector replay requires no KV cache')
        b,t,_=packed.shape;g,d,h=attn.num_key_value_groups,attn.head_dim,attn.num_key_value_heads
        packed=packed.view(b,t,h,g+2,d)
        q=packed[...,:g,:].reshape(b,t,h*g,d).transpose(1,2)
        k=packed[...,-2,:].transpose(1,2)
        module=importlib.import_module(type(attn).__module__)
        positions=state.get('position_ids')
        if positions is None:positions=torch.arange(t,device=q.device)[None]
        # Match the existing native/SDPA rotary-table policy, including dynamic RoPE.
        seq_len=max(t,getattr(attn,'_rope_seq_len',attn.max_position_embeddings)) if hasattr(attn,'_native_forward') else t
        cos,sin=attn.rotary_emb(k,seq_len=seq_len)
        q,k=module.apply_rotary_pos_emb(q,k,cos,sin,positions)
        k=module.repeat_kv(k,g).float()
        key_indices=torch.arange(t,device=q.device)
        layer_values={name:torch.zeros((b,self.images[0].numel()),dtype=torch.float32,device=q.device) for name in self.queries}
        layer_groups=torch.zeros((b,3),dtype=torch.float32,device=q.device)
        for row in range(b):
            image=self.images[row]
            for name,queries in self.queries.items():
                selected=queries[row]
                if selected.numel()==0:continue
                total=torch.zeros(image.numel(),dtype=torch.float32,device=q.device)
                group_total=torch.zeros(3,dtype=torch.float32,device=q.device)
                image_mask=torch.zeros(t,dtype=torch.bool,device=q.device);image_mask[image]=True
                for start in range(0,selected.numel(),self.chunk):
                    positions_q=selected[start:start+self.chunk]
                    scores=(q[row,:,positions_q].float()@k[row].transpose(-2,-1))*(d**-0.5)
                    allowed=self.mask[row][None,:] & (key_indices[None,:]<=positions_q[:,None])
                    probs=scores.masked_fill(~allowed[None],float('-inf')).softmax(-1).mean(0)
                    total+=probs[:,image].sum(0)
                    if name=='visual' and self.prompt_mask is not None:
                        group_total+=torch.stack((probs[:,image_mask].sum(),probs[:,self.prompt_mask[row]&~image_mask].sum(),probs[:,self.mask[row]&~self.prompt_mask[row]].sum()))
                layer_values[name][row]=total/selected.numel()
                if name=='visual' and self.prompt_mask is not None:layer_groups[row]=group_total/selected.numel()
        for name,value in layer_values.items():self.results[name][:,axis]=value.cpu()
        if self.prompt_mask is not None:self.results['groups'][:,axis]=layer_groups.cpu()
        self.seen.add(index)

    def output(self):
        if self.seen!=set(self.layers):raise RuntimeError('not all requested attention layers executed')
        visual=self.results['visual']
        if not torch.isfinite(visual).all() or (visual<0).any() or (visual.sum(-1)>1.0001).any():raise ValueError('invalid reconstructed attention')
        return dict(visual=visual,groups=self.results.get('groups'),targets={n:v for n,v in self.results.items() if n not in ('visual','groups')},query_count=torch.tensor([p.numel() for p in self.queries['visual']]),layer_ids=list(self.layers))


@torch.inference_mode()
def collect_replay_attention(model,batch,query_positions,image_positions=None,*,prompt_mask=None,layer_ids=None,query_groups=None,query_chunk_size=8):
    images=batch.get('image_positions') if image_positions is None else image_positions
    if images is None:raise ValueError('image_positions required')
    with AttentionObserver(model,batch,query_positions,images,layer_ids=layer_ids,query_groups=query_groups,prompt_mask=prompt_mask,query_chunk_size=query_chunk_size) as observer:
        model.model(**_decoder_args(batch))
    return observer.output()


@torch.inference_mode()
def collect_prompt_attention(model,batch,image_positions=None,*,layer_ids=None,query_chunk_size=8):
    mask=batch['attention_mask'].bool()
    if not mask.any(-1).all():raise ValueError('empty prompt')
    last=torch.where(mask,torch.arange(mask.shape[1],device=mask.device)[None],-1).max(-1).values
    return collect_replay_attention(model,batch,[[int(p)] for p in last],image_positions,layer_ids=layer_ids,query_chunk_size=query_chunk_size)['visual']


@torch.inference_mode()
def score_fixed_answer(model,batch,labels=None,*,chunk_size=8):
    if chunk_size<1:raise ValueError('chunk_size must be positive')
    labels=batch.get('content_labels',batch.get('labels')) if labels is None else labels
    if labels is None:raise ValueError('labels required')
    mask=batch['attention_mask'].bool();labels=torch.as_tensor(labels,device=mask.device)
    if labels.shape!=mask.shape:raise ValueError('labels shape mismatch')
    scored=labels.ne(-100)
    if (scored & ~mask).any() or scored[:,0].any() or (scored[:,1:] & ~mask[:,:-1]).any():raise ValueError('target predecessor is padding or absent')
    hidden=model.model(**_decoder_args(batch)).last_hidden_state
    indices=scored.nonzero();sums=torch.zeros(mask.shape[0],dtype=torch.float64,device=hidden.device);counts=scored.sum(-1)
    for start in range(0,len(indices),chunk_size):
        selected=indices[start:start+chunk_size];rows,pos=selected.unbind(1)
        logits=model.output(hidden[rows,pos-1]).float()
        values=logits.log_softmax(-1).gather(1,labels[rows,pos,None]).squeeze(1)
        sums.index_add_(0,rows,values.double())
    result=sums/counts.clamp_min(1)
    result[counts==0]=float('nan')
    return result.float().cpu()


@torch.inference_mode()
def prepare_replay_batch(model,rows,projected,generated_ids,*,special_ids=(),pad_id=2):
    """Append original pre-EOS IDs without deleting internal special positions."""
    from internvl_benchmark.adapter import fuse_and_compact
    if len(rows)!=len(generated_ids):raise ValueError('generated_ids batch mismatch')
    fused=fuse_and_compact(model,rows,projected,topk=False)
    device=fused['input_ids'].device;special=set(special_ids)
    width=max(len(r['input_ids'])+len(g) for r,g in zip(rows,generated_ids));b=len(rows)
    ids=torch.full((b,width),pad_id,dtype=torch.long,device=device)
    mask=torch.zeros((b,width),dtype=torch.long,device=device);pos=torch.zeros_like(mask)
    prompt_mask=torch.zeros((b,width),dtype=torch.bool,device=device)
    values=torch.zeros((b,width,fused['inputs_embeds'].shape[-1]),dtype=fused['inputs_embeds'].dtype,device=device)
    labels=torch.full_like(ids,-100);images=[];generated_positions=[];content=[]
    for i,(row,raw) in enumerate(zip(rows,generated_ids)):
        n=len(row['input_ids']);g=torch.as_tensor(raw,dtype=torch.long,device=device);offset=width-n-len(raw)
        ids[i,offset:offset+n]=fused['input_ids'][i,-n:];values[i,offset:offset+n]=fused['inputs_embeds'][i,-n:]
        ids[i,offset+n:]=g
        if len(raw):values[i,offset+n:]=model.get_input_embeddings()(g)
        mask[i,offset:]=1;pos[i,offset:]=torch.arange(n+len(raw),device=device);prompt_mask[i,offset:offset+n]=True
        images.append([offset+int(p) for p in row['image_positions']])
        gp=list(range(offset+n,width));generated_positions.append(gp)
        cp=[p for p,token in zip(gp,raw) if token not in special];content.append(cp)
        if cp:labels[i,cp]=ids[i,cp]
    return dict(input_ids=ids,inputs_embeds=values,attention_mask=mask,position_ids=pos,image_positions=images,prompt_mask=prompt_mask,generated_positions=generated_positions,content_query_positions=content,content_labels=labels)
