"""Mean-microbatch updates and full token-weighted validation."""
import math
import torch
from tqdm.auto import tqdm


def train_window(model, batches, optimizer, scheduler, *, loss_fn=None, clip=1.):
    if loss_fn is None:
        from .model import supervised_loss
        loss_fn = supervised_loss
    if not batches:
        raise ValueError('Empty accumulation window')
    model.train(); optimizer.zero_grad(set_to_none=True)
    losses=[]; tokens=0
    try:
        for batch in batches:
            loss, count = loss_fn(model,batch)
            if not torch.isfinite(loss.detach()).all():
                raise FloatingPointError('Nonfinite training loss; update was not committed')
            (loss/len(batches)).backward()
            losses.append(loss.detach()); tokens+=int(count)
        if clip is not None:
            norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                clip,error_if_nonfinite=True)
        else:
            norm=None
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError('Nonfinite gradients; update was not committed')
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        return dict(loss=float(torch.stack(losses).mean().cpu()),tokens=tokens,
                    microbatches=len(batches),grad_norm=None if norm is None else float(norm.detach().cpu()))
    finally:
        optimizer.zero_grad(set_to_none=True)


@torch.no_grad()
def validate(model, loader, *, loss_fn=None, progress=None):
    if loss_fn is None:
        from .model import supervised_loss
        loss_fn=supervised_loss
    was_training=model.training; model.eval()
    total=None; count=0
    try:
        for index,batch in enumerate(tqdm(loader,desc='Full validation',unit='batch')):
            loss,n=loss_fn(model,batch)
            if not torch.isfinite(loss).all() or n<=0:
                raise FloatingPointError('Invalid validation loss or empty supervision')
            weighted=loss.detach().double()*int(n)
            total=weighted if total is None else total+weighted
            count+=int(n)
            if progress is not None:
                progress(index+1,len(loader))
        if count==0:
            raise ValueError('Empty validation set')
        return float((total/count).cpu())
    finally:
        model.train(was_training)


def optimizer_and_scheduler(model, sample_count, *, epochs=2, effective_batch=64):
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=4e-5,
        betas=(.9,.999),eps=1e-8,weight_decay=.01)
    steps=math.ceil(sample_count/effective_batch)*epochs
    warmup=math.ceil(.03*steps)
    def scale(step):
        if step<warmup:
            return step/max(1,warmup)
        phase=(step-warmup)/max(1,steps-warmup)
        return .5*(1+math.cos(math.pi*min(phase,1.)))
    return optimizer,torch.optim.lr_scheduler.LambdaLR(optimizer,scale)
