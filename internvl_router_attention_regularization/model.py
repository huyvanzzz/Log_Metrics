"""Preserve native SDPA; capture only graph-connected pre-dropout CLS rows."""
import math
import torch
from torch.nn import functional as F
from internvl_router_reg.model import CurveRouter


def step(block,x,attend,capture):
    b,n,d=x.shape
    q,k,v=block.qkv(block.norm1(x)).view(b,n,3,block.heads,d//block.heads).permute(2,0,3,1,4)
    log_visual=None
    if capture:
        with torch.autocast(device_type=x.device.type,enabled=False):
            logits=(q[:,:,:1].float()@k.float().transpose(-1,-2))/math.sqrt(d//block.heads)
            logits=logits.masked_fill(~attend[:,None,None,:],float('-inf'))
            log_attention=logits.log_softmax(-1)[:,:,0,1:97]
            # Mean attention over heads, computed stably in log space.
            log_visual=torch.logsumexp(log_attention,dim=1)-math.log(block.heads)
    y=F.scaled_dot_product_attention(q,k,v,attn_mask=attend[:,None,None,:],
        dropout_p=block.attention_dropout if block.training else 0.)
    x=x+block.dropout(block.out(y.transpose(1,2).reshape(b,n,d)))
    x=x+block.dropout(block.down(F.gelu(block.up(block.norm2(x)))))
    return x,log_visual


class AttentionRouter(CurveRouter):
    def __init__(self,max_question=119,text_only=False):
        super().__init__(cells=16,max_question=max_question)
        self.text_only=text_only
        if text_only:
            for module in (self.visual_norm,self.visual_proj,self.camera,self.cell):
                module.requires_grad_(False)

    def forward(self,visual,question,mask,capture=False,drop_rate=0.,drop_mask=None):
        b=len(question)
        original_length=mask.sum(1)
        if drop_mask is None:
            dropped=(torch.rand(b,device=mask.device)<drop_rate) if self.training and drop_rate else torch.zeros(b,dtype=torch.bool,device=mask.device)
        else:
            dropped=drop_mask.bool()
        valid_question=mask.bool()&~dropped[:,None]
        q=self.question_proj(self.question_norm(question.float()))
        q=q+self.position.weight[:question.shape[1]]+self.kind.weight[2]
        cls=(self.cls+self.kind.weight[0]).expand(b,-1,-1)
        if self.text_only:
            x=torch.cat((cls,q),1)
            attend=torch.cat((torch.ones(b,1,dtype=torch.bool,device=mask.device),valid_question),1)
        else:
            if visual.shape[1:]!=(6,16,2048):
                raise ValueError('Attention supervision uses original MP4 [B,6,16,2048] only')
            v=self.visual_proj(self.visual_norm(visual.float()))
            v=v+self.camera.weight[None,:,None]+self.cell.weight[None,None]+self.kind.weight[1]
            x=torch.cat((cls,v.reshape(b,96,256),q),1)
            attend=torch.cat((torch.ones(b,97,dtype=torch.bool,device=mask.device),valid_question),1)
        captured=[]
        for block in self.blocks:
            x,row=step(block,x,attend,capture and not self.text_only)
            if row is not None: captured.append(row)
        z=self.head(x[:,0])
        if not capture: return z
        effective_length=valid_question.sum(1)
        if self.text_only:
            aux=dict(mass=z.new_zeros(b,2),normalized_mass=z.new_zeros(b,2),log_q=None)
        else:
            log_a=torch.stack(captured,1)  # [B,layer,96]; never detached on the loss path
            log_mass=torch.logsumexp(log_a,-1)
            mass=log_mass.exp()
            uniform=96/(97+effective_length.float())
            aux=dict(mass=mass,normalized_mass=mass/uniform[:,None],log_q=log_a-log_mass[:,:,None])
        aux.update(length=original_length,effective_length=effective_length,dropped=dropped)
        return z,aux


def regularization(aux, teacher, valid_teacher, thresholds, alpha,beta):
    mass=aux['normalized_mass']
    zero=mass.sum()*0
    mass_loss=zero
    align_loss=zero
    active=zero
    mass_layers=[zero,zero]
    align_layers=[zero,zero]
    if alpha:
        # Loss per sample and per layer first; average only afterwards.
        residual=(thresholds-mass).clamp_min(0)
        mass_loss=residual.square().mean()
        mass_layers=list(residual.square().mean(0).unbind())
        active=(residual>0).float().mean()
    retained=(~aux['dropped'])&valid_teacher
    if beta and aux['log_q'] is not None:
        p=teacher.float()
        kl=(p[:,None,:]*(p.clamp_min(1e-30).log()[:,None,:]-aux['log_q'])).sum(-1)
        weights=retained.float()[:,None].expand_as(kl)
        align_loss=(kl*weights).sum()/weights.sum().clamp_min(1)
        align_layers=list(((kl*weights).sum(0)/weights.sum(0).clamp_min(1)).unbind())
    loss=alpha*mass_loss+beta*align_loss
    stats=dict(mass_loss=mass_loss,align_loss=align_loss,weighted_mass=alpha*mass_loss,
        weighted_align=beta*align_loss,mass_active_fraction=active,text_drop_fraction=aux['dropped'].float().mean(),
        visual_mass_l0=aux['mass'][:,0].mean(),visual_mass_l1=aux['mass'][:,1].mean(),
        normalized_mass_l0=mass[:,0].mean(),normalized_mass_l1=mass[:,1].mean(),
        mass_loss_l0=mass_layers[0],mass_loss_l1=mass_layers[1],
        align_loss_l0=align_layers[0],align_loss_l1=align_layers[1])
    return loss,stats


def selfcheck():
    import numpy as np
    from .math import thresholds_for
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    model=AttentionRouter().cuda().eval()
    original=CurveRouter(cells=16,max_question=119).cuda().eval()
    original.load_state_dict(model.state_dict(),strict=True)
    v=torch.randn(2,6,16,2048,device='cuda')
    q=torch.randn(2,5,2048,device='cuda')
    mask=torch.tensor([[True,True,False,False,False],[True]*5],device='cuda')
    z,aux=model(v,q,mask,capture=True)
    torch.testing.assert_close(z,original(v,q,mask),atol=1e-6,rtol=1e-5)
    assert aux['log_q'].shape==(2,2,96) and aux['mass'].shape==(2,2)
    assert aux['log_q'].requires_grad and aux['mass'].requires_grad
    torch.testing.assert_close(aux['log_q'].exp().sum(-1),torch.ones(2,2,device='cuda'))
    p=torch.zeros(2,96,device='cuda');p[:,0]=1
    threshold=torch.full((2,2),5.,device='cuda')
    _,parts=regularization(aux,p,torch.ones(2,dtype=torch.bool,device='cuda'),threshold,1.,1.)
    for key in ('mass_loss','align_loss'):
        grad=torch.autograd.grad(parts[key],model.blocks[0].qkv.weight,retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum()>0
    dropped=torch.ones(2,dtype=torch.bool,device='cuda')
    with torch.inference_mode():
        a=model(v,q,mask,drop_mask=dropped)
        b=model(v,q*100+20,mask,drop_mask=dropped)
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
    del model,original,v,q,z,aux,parts,grad
    torch.cuda.empty_cache()
    return dict(native_logits='matched',layerwise_cls_attention='graph connected',
                mass_gradient='nonzero',alignment_gradient='nonzero',text_dropout='no question leakage')
