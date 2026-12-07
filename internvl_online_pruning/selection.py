"""Deterministic online MVPruner selection without model/runtime dependencies."""
import torch
import torch.nn.functional as F


def _finite(name, tensor):
    if not bool(torch.isfinite(tensor).all()):
        raise FloatingPointError(f'{name} contains NaN/Inf; shape={tuple(tensor.shape)} dtype={tensor.dtype}')


def _floating(name, tensor):
    if not tensor.is_floating_point():
        raise ValueError(f'{name} must have floating dtype')
    _finite(name, tensor)


@torch.no_grad()
def allocate_bounded_budget(weights, capacity, *, total, minimum=1, eps=1e-8):
    """Exact bounded integer allocation; FP32 quotas, stable camera tie breaks."""
    if weights.ndim != 2 or capacity.shape != weights.shape or weights.shape[0] == 0 or weights.shape[1] == 0:
        raise ValueError('weights and capacity must be nonempty [B,V]')
    _finite('allocation weights', weights)
    _finite('capacity', capacity)
    if capacity.is_floating_point() and bool((capacity != capacity.floor()).any()):
        raise ValueError('capacities must be integral')
    if not isinstance(total, int) or not isinstance(minimum, int) or minimum < 0 or total < 1:
        raise ValueError('invalid allocation budget')
    if minimum * weights.shape[1] > total or bool((capacity < minimum).any()) or bool((capacity.sum(1) < total).any()):
        raise ValueError('capacity cannot satisfy requested allocation')
    weights = weights.float().clamp_min(0)
    weights = torch.where(weights.sum(1, keepdim=True) <= eps, capacity.float(), weights)
    quotas = weights / weights.sum(1, keepdim=True).clamp_min(eps) * float(total)
    allocation = quotas.floor().long().clamp_min(minimum)
    allocation = torch.minimum(allocation, capacity.long())
    units = torch.arange(total, device=weights.device)[None,None,:]
    for removing in (True,False):
        count = ((allocation.sum(1)-total) if removing else (total-allocation.sum(1))).clamp_min(0)
        room = allocation-minimum if removing else capacity-allocation
        levels = allocation.unsqueeze(-1)-units if removing else allocation.unsqueeze(-1)+units
        marginal = levels.float()-quotas.unsqueeze(-1) if removing else quotas.unsqueeze(-1)-levels.float()
        marginal = marginal.masked_fill(units >= room.unsqueeze(-1), -torch.inf)
        ranked = marginal.flatten(1).argsort(dim=1, descending=True, stable=True)
        chosen = torch.arange(ranked.shape[1], device=weights.device)[None,:] < count[:,None]
        changes = torch.zeros_like(allocation).scatter_add_(1,ranked//total,chosen.long())
        allocation = allocation-changes if removing else allocation+changes
    if bool((allocation.sum(1)!=total).any()):
        raise RuntimeError('allocation failed exact budget')
    return allocation


def _shares(values):
    high,low=values.max(1,keepdim=True).values,values.min(1,keepdim=True).values
    z=(values-high)/(high-low+1e-5)
    exp=z.exp()
    result=exp/(exp.sum(1,keepdim=True)+1e-8)
    _finite('camera normalization',result)
    return result


@torch.no_grad()
def stage1_indices(visual, question, question_mask, *, keep=256, num_views=6):
    """Return sorted source indices, selected camera IDs, and DRA/CCTS diagnostics."""
    if num_views < 1 or visual.ndim != 3 or not all(visual.shape) or visual.shape[1] % num_views:
        raise ValueError('visual must be nonempty [B,V*N,D]')
    b,total,d=visual.shape
    n=total//num_views
    if question.ndim!=3 or question.shape[0]!=b or question.shape[2]!=d or not question.shape[1]:
        raise ValueError('question must be nonempty [B,Q,D]')
    if question_mask.dtype!=torch.bool or question_mask.shape!=question.shape[:2] or not bool(question_mask.any(1).all()):
        raise ValueError('question needs a boolean mask with valid tokens in every row')
    if not isinstance(keep,int) or not num_views<=keep<=total:
        raise ValueError('invalid stage1 budget')
    if visual.dtype!=question.dtype or visual.device!=question.device or visual.device!=question_mask.device:
        raise ValueError('visual/question dtype and devices must match')
    _floating('visual',visual); _floating('question',question)
    per_view=visual.reshape(b,num_views,n,d)
    dots=torch.einsum('bvnd,bqd->bvnq',per_view,question)
    _finite('question similarity',dots)
    probabilities=dots.softmax(2)
    relevance=torch.stack([probabilities[row,...,question_mask[row]].mean(-1) for row in range(b)])
    normalized=F.normalize(per_view,dim=-1,eps=1e-12)
    _finite('normalized visual',normalized)
    distances=1-normalized@normalized.transpose(-1,-2)
    _finite('cosine distances',distances)
    distances.masked_fill_(torch.eye(n,device=visual.device,dtype=torch.bool)[None,None],float('inf'))
    diversity=distances.min(-1).values.mean(-1) if n>1 else visual.new_zeros(b,num_views)
    _finite('diversity',diversity); _finite('relevance',relevance)
    weights=_shares(diversity)
    budgets=allocate_bounded_budget(weights,torch.full((b,num_views),n,device=visual.device,dtype=torch.long),total=keep)
    selected=torch.zeros_like(relevance,dtype=torch.bool)
    seed=relevance.argmax(-1)
    selected.scatter_(-1,seed.unsqueeze(-1),True)
    def row(ids):
        return distances.gather(-2,ids[...,None,None].expand(b,num_views,1,n)).squeeze(-2)
    running=row(seed)
    for step in range(1,int(budgets.max().item())):
        active=step<budgets
        scores=(running*relevance).masked_fill(selected|~active.unsqueeze(-1),-torch.inf)
        chosen=scores.argmax(-1)
        selected |= torch.zeros_like(selected).scatter_(-1,chosen.unsqueeze(-1),active.unsqueeze(-1))
        running=torch.minimum(running,row(chosen))
    base=torch.arange(total,device=visual.device).expand(b,-1)
    indices=base.masked_fill(~selected.reshape(b,total),total).sort(1).values[:,:keep]
    return indices,indices//n,dict(relevance=relevance,raw_relevance=relevance.reshape(b,total),stage1_budgets=budgets,stage1_indices=indices,stage1_diversity=diversity,stage1_dra_weights=weights,stage1_seed_indices=seed)


@torch.no_grad()
def stage2_indices(scores,camera_ids,*,keep=64,num_views=6):
    """Allocate camera quotas and retain stable descending raw attention scores."""
    if num_views<1 or scores.ndim!=2 or not all(scores.shape) or camera_ids.shape!=scores.shape:
        raise ValueError('scores and camera IDs must be nonempty [B,N]')
    if camera_ids.dtype!=torch.long or camera_ids.device!=scores.device or bool(((camera_ids<0)|(camera_ids>=num_views)).any()):
        raise ValueError('camera IDs must be long values within camera range on scores device')
    _floating('scores',scores)
    b,n=scores.shape
    counts=torch.stack([(camera_ids==c).sum(1) for c in range(num_views)],1)
    if bool((counts==0).any()):
        raise ValueError('every camera requires at least one token')
    relevance=torch.stack([torch.stack([scores[row][camera_ids[row]==c].mean() for c in range(num_views)]) for row in range(b)])
    _finite('camera relevance',relevance)
    shares=_shares(relevance)
    weights=counts.float()*(1+shares-counts.float()/n)
    budgets=allocate_bounded_budget(weights,counts,total=keep)
    selected=torch.zeros_like(camera_ids,dtype=torch.bool)
    for c in range(num_views):
        ranked=scores.masked_fill(camera_ids!=c,-torch.inf).argsort(dim=1,descending=True,stable=True)
        active=torch.arange(n,device=scores.device)[None,:]<budgets[:,c,None]
        selected.scatter_(1,ranked,selected.gather(1,ranked)|active)
    base=torch.arange(n,device=scores.device).expand(b,-1)
    indices=base.masked_fill(~selected,n).sort(1).values[:,:keep]
    return indices,camera_ids.gather(1,indices),dict(stage2_indices=indices,stage2_budgets=budgets,camera_relevance=relevance,stage2_dra_weights=shares,weights=weights)


@torch.no_grad()
def variation_indices(before,after,original_ids,keep):
    """Select greatest L2 variation, breaking ties by original ID; restore source order."""
    if before.ndim!=3 or not all(before.shape) or before.shape!=after.shape or original_ids.shape!=before.shape[:2]:
        raise ValueError('variation tensors must be [B,N,D], IDs [B,N]')
    if before.dtype!=after.dtype or before.device!=after.device or original_ids.device!=before.device or original_ids.dtype!=torch.long:
        raise ValueError('variation dtype/device mismatch or non-long IDs')
    if not isinstance(keep,int) or not 1<=keep<=before.shape[1]:
        raise ValueError('invalid variation budget')
    if bool((original_ids<0).any()) or bool((original_ids.sort(1).values.diff(dim=1)==0).any()):
        raise ValueError('original IDs must be unique nonnegative IDs per sample')
    _floating('before',before); _floating('after',after)
    variation=torch.norm(after-before,p=2,dim=-1)
    _finite('L2 variation',variation)
    source_order=original_ids.argsort(dim=1,stable=True)
    ranked=variation.gather(1,source_order).argsort(dim=1,descending=True,stable=True)
    chosen=source_order.gather(1,ranked[:,:keep])
    return chosen.gather(1,original_ids.gather(1,chosen).argsort(dim=1,stable=True))




