"""MSE + layerwise auxiliaries; matching batches, seed, AMP and checkpoint recipe."""
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from internvl_benchmark.store import atomic_json,read_json,digest
from internvl_router_supervision.experiment import batches,save_state,evaluate
from internvl_router_supervision.targets import degradation
from .data import Inputs
from .math import thresholds_for,matched_shuffle
from .model import AttentionRouter,regularization


def predict(model,data,rows,batch=128,capture=False,visual_rows=None):
    # Match parent-side imported-E0/calibration with worker-side evaluation precision.
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    logits=[];masses=[];ratios=[]
    model.eval()
    with torch.inference_mode():
        for start in range(0,len(rows),batch):
            chunk=rows[start:start+batch]
            donor=None if visual_rows is None else visual_rows[start:start+batch]
            with torch.autocast('cuda',dtype=torch.float16):
                value=model(*data.batch(chunk,donor),capture=capture)
            if capture:
                z,aux=value
                masses.append(aux['mass'].cpu().numpy());ratios.append(aux['normalized_mass'].cpu().numpy())
            else: z=value
            logits.append(z.float().cpu().numpy())
    z=np.concatenate(logits)
    if not np.isfinite(z).all(): raise FloatingPointError('Nonfinite predictions')
    if not capture: return z
    return z,np.concatenate(masses),np.concatenate(ratios)


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-60,60)))


def load(folder,dataset,device='cuda:0'):
    folder=Path(folder)
    state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    job=read_json(folder/'job.json')
    if state['identity']['job']!=job or state['identity']['dataset']!=dataset:
        raise ValueError('Checkpoint job/dataset identity differs')
    model=AttentionRouter(text_only=job['config']['text_only'])
    model.load_state_dict(state['model'],strict=True)
    return model.eval().to(device),state


def metric_report(model,data,rows,budget,text_only=False):
    z=predict(model,data,rows)
    cost=sigmoid(z)
    metrics=evaluate(cost,degradation(data.a['delta'][rows]),data.a,rows,'E0' if text_only else 'E1',[budget],7)[0]
    target=degradation(data.a['delta'][rows])
    mse=float(np.square(cost-target).mean())
    variance=float(np.square(target-target.mean()).sum())
    metrics.update(mse=mse,r2=float(1-np.square(cost-target).sum()/variance) if variance else None)
    return metrics


def complete_report(work,output,job,model=None,data=None):
    work=Path(work);output=Path(output);folder=output/job['id']
    cfg=job['config'];dataset=read_json(work/'supervision_identity.json')
    if model is None: model,state=load(folder,dataset)
    else: state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    if data is None: data=Inputs(work,'cuda:0',cfg['text_only'])
    a=data.a;records=[];attention={}
    for split,index in (('val',1),('test',2)):
        rows=np.flatnonzero(a['split']==index)
        z,mass,ratio=predict(model,data,rows,capture=True)
        cost=sigmoid(z);truth=degradation(a['delta'][rows])
        np.savez_compressed(folder/f'{split}_predictions.npz',rows=rows,logits=z,cost=cost,
                            visual_mass=mass,normalized_mass=ratio)
        var=np.square(truth-truth.mean()).sum()
        for metric in evaluate(cost,truth,a,rows,'E0' if cfg['text_only'] else 'E1',cfg['eval_budgets'],7):
            metric.update(family=cfg['family'],job=job['id'],alpha=cfg['alpha'],beta=cfg['beta'],
                text_dropout=cfg['text_dropout'],split=split,best_epoch=state['epoch'],
                parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                mse=float(np.square(cost-truth).mean()),r2=float(1-np.square(cost-truth).sum()/var) if var else None)
            records.append(metric)
        attention[split]=dict(raw_mean=mass.mean(0).tolist(),normalized_mean=ratio.mean(0).tolist(),
                             raw_p25=np.percentile(mass,25,axis=0).tolist(),raw_p75=np.percentile(mass,75,axis=0).tolist())
        if split=='test':
            donor,changed=matched_shuffle(rows,a['template_id'],a['frame_row'],job['seed'])
            shuffled=sigmoid(predict(model,data,rows,visual_rows=donor))
            after=evaluate(shuffled,truth,a,rows,'E0' if cfg['text_only'] else 'E1',[cfg['budget']],7)[0]
            paired=dict(changed_frame_fraction=float(changed.mean()),paired_count=int(changed.sum()),
                prediction_change_mae=float(np.abs(shuffled-cost).mean()),after=after)
            if changed.any():
                paired.update(original_paired_mse=float(np.square(cost[changed]-truth[changed]).mean()),
                              shuffled_paired_mse=float(np.square(shuffled[changed]-truth[changed]).mean()))
            atomic_json(folder/'image_shuffle.json',paired)
    atomic_json(folder/'attention_diagnostics.json',attention)
    atomic_json(folder/'metrics.json',records)
    atomic_json(folder/'complete.json',dict(job=job,best_sha=digest(folder/'best.pt')))
    return records


def train_job(work,output,job):
    work=Path(work);output=Path(output);folder=output/job['id'];folder.mkdir(parents=True,exist_ok=True)
    cfg=job['config'];seed=job['seed']
    torch.set_num_threads(2);torch.cuda.set_device(0)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    dataset=read_json(work/'supervision_identity.json')
    identity=dict(job=job,dataset=dataset,teacher=digest(work/'importance96.npz'))
    if (folder/'complete.json').exists():
        receipt=read_json(folder/'complete.json')
        if receipt['job']!=job or receipt['best_sha']!=digest(folder/'best.pt'):
            raise ValueError('Completed experiment identity differs')
        return
    print(job['id'],'loading frozen MP4/text features',flush=True)
    data=Inputs(work,'cuda:0',cfg['text_only']);a=data.a
    extra=np.load(work/'supervision_meta.npz',allow_pickle=False)
    a.update({k:extra[k] for k in extra.files})
    tr,val=[np.flatnonzero(a['split']==i) for i in (0,1)]
    model=AttentionRouter(text_only=cfg['text_only']).cuda()
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=cfg['gamma'])
    scaler=torch.amp.GradScaler('cuda')
    calibration=read_json(output/'mass_calibration.json') if cfg['alpha'] else None
    if cfg['alpha'] and digest(output/'mass_calibration.json')!=cfg['calibration_sha']:
        raise ValueError('Mass calibration changed')
    if calibration:
        threshold,clipped=thresholds_for(calibration,np.diff(a['q_offsets']))
        threshold=torch.as_tensor(threshold,dtype=torch.float32,device='cuda')
        clipped=torch.as_tensor(clipped,dtype=torch.float32,device='cuda')
    else:
        threshold=torch.zeros(len(a['split']),2,device='cuda');clipped=threshold
    target=torch.as_tensor(degradation(a['delta']),dtype=torch.float32,device='cuda')
    latest=folder/'latest.pt';start=0;best=float('inf');history=[]
    if latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=False)
        if state['identity']!=identity: raise ValueError('Resume identity changed')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
        start=state['epoch'];best=state['best'];history=state['history']
        torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['gpu_rng'])
    for epoch in range(start,cfg['epochs']):
        model.train();begin=time.monotonic();last_print=begin;count=0;sums={}
        print(job['id'],f'epoch {epoch+1}/{cfg["epochs"]} started',flush=True)
        for step_index,rows in enumerate(batches(tr,a,seed,epoch,cfg['batch_size'],'template_id'),1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                z,aux=model(*data.batch(rows),capture=True,drop_rate=cfg['text_dropout'])
            mse=F.mse_loss(z.float().sigmoid(),target[rows])
            reg,parts=regularization(aux,data.teacher[rows],data.teacher_valid[rows],threshold[rows],cfg['alpha'],cfg['beta'])
            loss=mse+reg
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite regularized loss')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(optimizer);scaler.update()
            values=dict(mse=mse,total_loss=loss,threshold_clip_fraction=clipped[rows].mean(),**parts)
            for key,value in values.items(): sums[key]=sums.get(key,0)+value.detach()*len(rows)
            count+=len(rows)
            if step_index==1 or time.monotonic()-last_print>30:
                progress=dict(stage='train',epoch=epoch+1,step=step_index,exposures=count,elapsed_s=time.monotonic()-begin)
                atomic_json(folder/'progress.json',progress)
                print(job['id'],progress,flush=True);last_print=time.monotonic()
        atomic_json(folder/'progress.json',dict(stage='validation',epoch=epoch+1))
        stats=metric_report(model,data,val,cfg['budget'],cfg['text_only'])
        event=dict(epoch=epoch+1,seconds=time.monotonic()-begin,train_exposures=count,
                   **{key:float((value/count).cpu()) for key,value in sums.items()},**{'val_'+k:v for k,v in stats.items()})
        criterion=stats['deg_pct']
        if criterion<best:
            best=criterion
            save_state(folder/'best.pt',dict(model=model.state_dict(),epoch=epoch+1,identity=identity))
        scheduler.step();history.append(event)
        save_state(latest,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),epoch=epoch+1,best=best,history=history,identity=identity,
            cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state()))
        atomic_json(folder/'history.json',history)
        print(job['id'],event,flush=True)
    atomic_json(folder/'progress.json',dict(stage='best-checkpoint diagnostics'))
    state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(state['model'])
    complete_report(work,output,job,model,data)
    atomic_json(folder/'progress.json',dict(stage='complete',best_epoch=state['epoch']))


if __name__=='__main__':
    import sys
    train_job(Path(sys.argv[1]),Path(sys.argv[2]),read_json(sys.argv[3]))
