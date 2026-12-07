"""True compact fixed-answer replay; original logical positions are retained."""
import numpy as np
import torch


def causal_specs(rankings):
    rankings=list(rankings)
    if not rankings or len(set(rankings))!=len(rankings) or any(str(r) not in ('sum24','16','17') for r in rankings):
        raise ValueError('Invalid causal rankings')
    return [dict(key=f'{kind}_{ranking}_{action}',kind=kind,ranking=str(ranking),action=action)
            for ranking in rankings for kind in ('top','bottom') for action in ('remove','keep')]+[
        dict(key=f'random_{repeat}_{action}',kind='random',repeat=repeat,action=action)
        for repeat in range(3) for action in ('remove','keep')]


def reduce_ranking(values,layer_ids,ranking):
    values=np.asarray(values.detach().cpu() if torch.is_tensor(values) else values)
    if values.shape[-2]!=len(layer_ids):raise ValueError('Layer axis mismatch')
    if str(ranking)=='sum24':
        if list(layer_ids)!=list(range(24)):raise ValueError('sum24 requires all 24 layers')
        result=values.astype('f8').sum(-2).astype('f4')
    else:result=values[...,list(layer_ids).index(int(ranking)),:].astype('f4')
    if not np.isfinite(result).all() or (result<0).any():raise ValueError('Invalid ranking attention')
    return result


@torch.inference_mode()
def prepare_compact_replay(model,rows,projected,generated_ids,*,selections=None,action='keep',special_ids=(),pad_id=2):
    from internvl_benchmark.adapter import fuse_and_compact
    if not rows or len(rows)!=len(generated_ids) or action not in ('keep','remove'):raise ValueError('Invalid compact replay batch')
    if selections is not None and len(selections)!=len(rows):raise ValueError('Selection batch mismatch')
    compact=[];logical=[];kept=[]
    for i,row in enumerate(rows):
        images=list(map(int,row['image_positions']));count=len(images)
        selected=list(range(count)) if selections is None else list(selections[i])
        if any(isinstance(j,(bool,np.bool_)) or not isinstance(j,(int,np.integer)) or j<0 or j>=count for j in selected) or len(set(selected))!=len(selected):raise ValueError('Invalid compact selection')
        chosen=set(selected)
        selected=sorted(j for j in range(count) if (j in chosen if action=='keep' or selections is None else j not in chosen))
        keep=set(images[j] for j in selected);image_set=set(images)
        positions=[p for p in range(len(row['input_ids'])) if p not in image_set or p in keep]
        if not positions:raise ValueError('Compact prompt is empty')
        compact.append(dict(row,selection=selected));logical.append(positions);kept.append([positions.index(images[j]) for j in selected])
    fused=fuse_and_compact(model,compact,projected,topk=True)
    device=fused['input_ids'].device;special=set(special_ids)
    width=max(len(p)+len(g) for p,g in zip(logical,generated_ids));b=len(rows)
    ids=torch.full((b,width),pad_id,dtype=torch.long,device=device);mask=torch.zeros_like(ids);pos=torch.zeros_like(ids)
    values=torch.zeros((b,width,fused['inputs_embeds'].shape[-1]),dtype=fused['inputs_embeds'].dtype,device=device)
    labels=torch.full_like(ids,-100);prompt_mask=torch.zeros_like(ids,dtype=torch.bool);images=[];gp_all=[];content=[]
    for i,(row,raw,p) in enumerate(zip(rows,generated_ids,logical)):
        n=len(p);offset=width-n-len(raw);g=torch.as_tensor(raw,dtype=torch.long,device=device)
        ids[i,offset:offset+n]=fused['input_ids'][i,-n:];values[i,offset:offset+n]=fused['inputs_embeds'][i,-n:]
        ids[i,offset+n:]=g
        if len(raw):values[i,offset+n:]=model.get_input_embeddings()(g)
        mask[i,offset:]=1;pos[i,offset:offset+n]=torch.tensor(p,device=device)
        pos[i,offset+n:]=torch.arange(len(row['input_ids']),len(row['input_ids'])+len(raw),device=device)
        prompt_mask[i,offset:offset+n]=True;images.append([offset+j for j in kept[i]])
        gp=list(range(offset+n,width));gp_all.append(gp);cp=[p for p,t in zip(gp,raw) if t not in special];content.append(cp)
        if cp:labels[i,cp]=ids[i,cp]
    return dict(input_ids=ids,inputs_embeds=values,attention_mask=mask,position_ids=pos,image_positions=images,prompt_mask=prompt_mask,generated_positions=gp_all,content_query_positions=content,content_labels=labels)
