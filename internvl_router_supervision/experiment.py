"""Shared E0/E1 trainer. Imported only inside isolated Kaggle GPU workers."""
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .targets import K, degradation, fit_stats, targets, allocate, oracle, power_fit
from .calibration import (group_key, group_ids, fit_group_calibration, apply_group_calibration,
                          entropy_price, soft_policy, decision_cost)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def save_state(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)


def predictions(model, data, rows, batch_size, visual_rows=None):
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0,len(rows),batch_size):
            with torch.autocast('cuda',dtype=torch.float16):
                args = list(data.batch(rows[start:start+batch_size]))
                if visual_rows is not None:
                    args[0] = data.batch(visual_rows[start:start+batch_size])[0]
                z = model(*args)
            values.append(z.float().cpu().numpy())
    z = np.concatenate(values)
    if not np.isfinite(z).all():
        raise FloatingPointError('Nonfinite predictions')
    return z


def decode(z, spec, stats, calibration=None, groups=None):
    """Return common allocation costs; calibrated utility magnitudes for pure ranking."""
    name = spec['method']
    if name.startswith('T1'):
        if name == 'T1b':
            z = z*stats['std']+stats['mean']
        elif name == 'T1c':
            z = np.sign(z)*np.expm1(np.minimum(np.abs(z),40))*stats['scale']
        return degradation(z)
    if name == 'T2c':
        a = 1/(1+np.exp(-np.clip(z[:,0],-60,60)))
        b = np.logaddexp(0,z[:,1])
        return a[:,None]*(K[None,:]/8)**(-b[:,None])
    if name in ('T3a','T3b'):
        u = z*stats['utility_scale'] if name=='T3a' else z*stats['rank_temp']
        if name=='T3b' and calibration is not None:
            if groups is None:
                raise ValueError('T3b needs group IDs for train-only calibration')
            u=apply_group_calibration(z,groups,calibration)*stats['rank_temp']
        # Unknown d_512 is a row constant and does not change allocation.
        return np.c_[np.cumsum((u*np.diff(K))[:,::-1],axis=1)[:,::-1],np.zeros(len(u))]
    if name.startswith('T4'):
        if name=='T4d':
            return decision_cost(z,spec['temperature'],stats['decision_price'])
        if name == 'T4c':
            # -T log p approximates d+mu*K up to row constant. Undo training token price.
            return -spec['temperature']*z-spec['mu']*K
        return -z   # -log p up to row constant, then common global budget calibration
    return 1/(1+np.exp(-np.clip(z,-60,60)))


def rank_loss(pred, truth, rows, arrays, mode, stats, rng, pairs=4):
    """Same-transition comparisons with near ties and same-scene pairs excluded."""
    n = len(rows)
    eligible = arrays['frame_row'][rows,None] != arrays['frame_row'][rows][None,:]
    if mode != 'random':
        key = {'task':'task_id','template':'template_id','question':'question_id'}[mode]
        eligible &= arrays[key][rows,None] == arrays[key][rows][None,:]
    aa, bb = [], []
    for a in range(n):
        candidates = np.flatnonzero(eligible[a])
        if len(candidates):
            selected = rng.choice(candidates, min(pairs,len(candidates)), replace=False)
            aa.extend([a]*len(selected))
            bb.extend(selected.tolist())
    if not aa:
        return pred.sum()*0, 0
    aa = torch.as_tensor(aa,device=pred.device)
    bb = torch.as_tensor(bb,device=pred.device)
    diff = truth[aa]-truth[bb]
    mask = diff.abs() > torch.as_tensor(stats['rank_tie'], device=pred.device)
    temperature = torch.as_tensor(stats['rank_temp'],device=pred.device)
    value = F.softplus(-diff.sign()*(pred[aa]-pred[bb])/temperature)
    return value[mask].mean() if mask.any() else pred.sum()*0, int(mask.sum())


def decision_objective(z, truth, k, budget, scale, temperature, dual):
    """Entropy-regularized expected cost with a GLOBAL nonnegative dual price."""
    logp=F.log_softmax(z,dim=1)
    p=logp.exp()
    return ((p*truth).sum(1).mean()+temperature*(p*logp).sum(1).mean())/scale+dual*((p*k).sum(1).mean()/budget-1)


def batches(train, arrays, seed, epoch, batch_size, group_key):
    """Same batches for every target and E0/E1. Each train row anchors once/epoch.

    Half anchors + half same-template, different-frame partners. This ensures useful
    in-batch comparisons; added partner exposures are shared by every baseline.
    """
    rng = np.random.default_rng(seed+1009*epoch)
    groups = {}
    for i in train:
        groups.setdefault(int(arrays[group_key][i]),[]).append(int(i))
    shuffled = rng.permutation(train)
    half = batch_size//2
    for start in range(0,len(shuffled),half):
        anchor = shuffled[start:start+half]
        partners = []
        for a in anchor:
            pool = np.asarray(groups[int(arrays[group_key][a])])
            valid = pool[arrays['frame_row'][pool] != arrays['frame_row'][a]]
            partners.append(int(rng.choice(valid if len(valid) else train)))
        yield np.r_[anchor, partners]


def evaluate(cost, truth, arrays, rows, mode, budgets, head_width):
    from internvl_router_reg.policy import cost_matrix, calibrate_lambda
    from internvl_router_crb.metrics import router_cost
    prompt = arrays['prompt_length'][rows]
    llm = cost_matrix(prompt)
    router = router_cost(mode,np.diff(arrays['q_offsets'])[rows]).mean()
    router += 2*64*(head_width-7)
    report = []
    for budget in budgets:
        chosen, policy = allocate(cost,budget)
        legacy = calibrate_lambda(cost,llm,budget)
        legacy_y = truth[np.arange(len(rows)),legacy['classes']]
        reference, certificate = allocate(truth,budget)
        y = truth[np.arange(len(rows)),chosen]
        baseline = truth[:,np.flatnonzero(K==budget)[0]] if budget in K else None
        row = dict(budget=float(budget), mean_k=float(K[chosen].mean()),
                   deg_pct=float(100*y.mean()), cvar95_pct=float(100*np.sort(y)[-max(1,int(np.ceil(.05*len(y)))):].mean()),
                   oracle_feasible_pct=float(100*truth[np.arange(len(rows)),reference].mean()),
                   oracle_lower_bound_pct=float(100*certificate['dual_bound']/len(rows)),
                   gap_to_feasible_oracle_pp=float(100*(y.mean()-truth[np.arange(len(rows)),reference].mean())),
                   oracle_certified=certificate['optimal'],
                   router_tflops=float(router/1e12),
                   total_tflops=float(llm[np.arange(len(rows)),chosen].mean()+router/1e12),
                   original_policy_mean_k=float(legacy['mean_k']),
                   original_policy_reached=legacy['reached'],
                   original_policy_deg_pct=float(100*legacy_y.mean()),
                   original_policy_cvar95_pct=float(100*np.sort(legacy_y)[-max(1,int(np.ceil(.05*len(legacy_y)))):].mean()),
                   original_policy_tflops=float(llm[np.arange(len(rows)),legacy['classes']].mean()+router/1e12),
                   unused_tokens=policy['unused_tokens'],
                   fixed_deg_pct=float(100*baseline.mean()) if baseline is not None else None,
                   allocation=[int((chosen==j).sum()) for j in range(7)])
        report.append(row)
    return report


def train_job(work, output, job):
    from internvl_router_crb.training import Inputs
    from internvl_router_crb.model import make_model
    from internvl_router_crb.data import MAX_Q
    cfg, spec = job['config'],job['spec']
    seed, mode, name = job['seed'],job['mode'],spec['method']
    folder = Path(output)/job['id']
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = Inputs(Path(work),mode,'cuda:0')
    a = data.a
    extra = np.load(Path(work)/'supervision_meta.npz',allow_pickle=False)
    a.update({k:extra[k] for k in extra.files})
    tr, val, test = [np.flatnonzero(a['split']==j) for j in range(3)]
    stats = fit_stats(a['delta'],tr)
    original = degradation(a['delta'])
    quality = None
    if name.startswith('T5') or cfg.get('quality_cohort',False):
        with np.load(cfg['quality_input'],allow_pickle=False) as f:
            ids = f['row_ids'].astype(int)
            quality = {}
            for key in ('full_score','scores','full_correct','correct','consistency'):
                if key in f:
                    shape = (len(a['delta']),)+f[key].shape[1:]
                    quality[key] = np.zeros(shape,dtype=f[key].dtype)
                    quality[key][ids] = f[key]
        tr,val,test = [np.intersect1d(rows,ids) for rows in (tr,val,test)]
        if min(map(len,(tr,val,test))) == 0:
            raise ValueError('T5 quality subset must cover all three fixed splits')
        if name == 'T5c' or cfg.get('full_correct_cohort',False):
            if 'full_correct' not in quality or 'correct' not in quality:
                raise ValueError('T5c requires measured boolean correctness')
            tr = tr[quality['full_correct'][tr]]
            val = val[quality['full_correct'][val]]
            test = test[quality['full_correct'][test]]
            if min(map(len,(tr,val,test))) == 0:
                raise ValueError('T5c has empty full-correct split')
        q = np.maximum(quality['full_score'][tr,None]-quality['scores'][tr],0)
        stats['quality_scale'] = max(float(original[tr].mean()),1e-6)/max(float(q.mean()),1e-6)
    target = targets(spec,a['delta'],stats,quality).astype(np.float32)
    if name == 'T4b':
        # No val/test labels participate in the training oracle.
        labels, certificate = oracle(original[tr],cfg['budget'],cfg['oracle_seconds'])
        atomic_json(folder/'train_oracle.json',certificate)
        if not certificate['optimal'] and cfg['require_exact_oracle']:
            raise RuntimeError('T4b exact oracle not certified. Increase oracle_seconds or explicitly allow approximate labels.')
        target = np.zeros(len(original),np.int64)
        target[tr] = labels
    if name == 'T2c':
        pars = power_fit(original[tr])
        fitted = pars[:,:1]*(K/8.)**(-pars[:,1:])
        atomic_json(folder/'power_fit.json',dict(train_mse=float(np.square(fitted-original[tr]).mean()),
                                                train_mae=float(np.abs(fitted-original[tr]).mean())))
    width = 2 if name == 'T2c' else 6 if name in ('T3a','T3b') else 7
    model = make_model(mode,MAX_Q)
    if width != 7:
        model.head[-1] = nn.Linear(64,width)
    model.cuda()
    dual=0.
    if name=='T4d':
        stats['decision_scale']=max(float(original[tr].mean()),1e-4)
        stats['decision_price']=entropy_price(original[tr],cfg['budget'],spec['temperature'])
        dual=stats['decision_price']*cfg['budget']/stats['decision_scale']
        prior=soft_policy(original[tr],stats['decision_price'],spec['temperature']).mean(0)
        with torch.no_grad():
            model.head[-1].bias.copy_(torch.as_tensor(np.log(np.maximum(prior,1e-8)),device='cuda',dtype=torch.float32))
            model.head[-1].weight.mul_(0.01)
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=cfg['gamma'])
    scaler = torch.amp.GradScaler('cuda')
    start, best, history = 0,float('inf'),[]
    latest = folder/'latest.pt'
    identity = dict(job=job,dataset=json.loads((Path(work)/'supervision_identity.json').read_text()))
    if latest.exists():
        state = torch.load(latest,map_location='cpu',weights_only=False)  # own trusted output only
        if state['identity'] != identity:
            raise ValueError('Resume identity changed: use a fresh output folder')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        start,best,history = state['epoch'],state['best'],state['history']
        dual=state.get('next_dual',dual)
        torch.set_rng_state(state['cpu_rng'])
        torch.cuda.set_rng_state(state['gpu_rng'])
    ty = torch.as_tensor(target,device='cuda')
    truth = torch.as_tensor(original,dtype=torch.float32,device='cuda')
    k_tensor = torch.as_tensor(K,dtype=torch.float32,device='cuda')
    utility = (truth[:,:-1]-truth[:,1:])/torch.diff(k_tensor)
    rng = np.random.default_rng(seed)
    for epoch in range(start,cfg['epochs']):
        model.train()
        total, count, rank_pairs = 0.,0,0
        begin = time.monotonic()
        # Epoch-local RNG makes resume at epoch boundaries reproducible.
        rng = np.random.default_rng(seed+epoch*1009)
        if name=='T4d':
            stats['decision_price']=dual*stats['decision_scale']/cfg['budget']
        sampling_key=group_key(spec['pair_mode']) if name in ('T3b','T3c') else None
        sampling_key=sampling_key or cfg['batch_group']
        for rows in batches(tr,a,seed,epoch,cfg['batch_size'],sampling_key):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                z = model(*data.batch(rows))
            z = z.float()
            y = ty[rows]
            if name.startswith('T1') or name == 'T3a':
                loss = F.huber_loss(z,y)
            elif name == 'T3b':
                loss,n = rank_loss(z*torch.as_tensor(stats['rank_temp'],device=z.device),utility[rows],rows,a,spec['pair_mode'],stats,rng,cfg['pairs'])
                rank_pairs += n
            elif name in ('T4a','T4b'):
                loss = F.cross_entropy(z,y.long())
            elif name == 'T4c':
                loss = -(y*F.log_softmax(z,dim=1)).sum(1).mean()
            elif name == 'T4d':
                # Only uniform anchors contribute; sampled partners would bias the global constraint.
                anchor_count=len(rows)//2
                loss=decision_objective(z[:anchor_count],truth[rows[:anchor_count]],k_tensor,
                                        cfg['budget'],stats['decision_scale'],spec['temperature'],dual)
            elif name == 'T2c':
                curve = z[:,0:1].sigmoid()*(k_tensor[None,:]/8).pow(-F.softplus(z[:,1:2]))
                loss = F.binary_cross_entropy(curve.clamp(1e-6,1-1e-6),truth[rows])
            else:
                loss = F.mse_loss(z.sigmoid(),y) if spec.get('loss')=='mse' else F.binary_cross_entropy_with_logits(z,y)
                if name == 'T3c':
                    d = z.sigmoid()
                    u = (d[:,:-1]-d[:,1:])/torch.diff(k_tensor)
                    ranking,n = rank_loss(u,utility[rows],rows,a,spec['pair_mode'],stats,rng,cfg['pairs'])
                    rank_pairs += n
                    loss = loss+spec['rank_weight']*ranking
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite {job["id"]} loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())*len(rows)
            count += len(rows)
        z = predictions(model,data,val,cfg['eval_batch'])
        cal=None
        diagnostic={}
        if name=='T3b':
            ztrain=predictions(model,data,tr,cfg['eval_batch'])
            utrain=(original[tr,:-1]-original[tr,1:])/np.diff(K)/stats['rank_temp']
            cal=fit_group_calibration(ztrain,utrain,group_ids(a,tr,spec['pair_mode']))
            diagnostic['rank_score_std']=ztrain.std(0).tolist()
            diagnostic['calibration_slope']=cal['slope']
        cost = decode(z,spec,stats,cal,group_ids(a,val,spec.get('pair_mode','random')))
        metrics = evaluate(cost,original[val],a,val,mode,[cfg['budget']],width)[0]
        criterion = metrics['deg_pct'] # Same allocation decision criterion for all objectives.
        event = dict(epoch=epoch+1,loss=total/count,seconds=time.monotonic()-begin,
                     rank_comparisons=rank_pairs,train_exposures=count,**metrics)
        event.update(diagnostic)
        next_dual=dual
        if name=='T4d':
            train_z=predictions(model,data,tr,cfg['eval_batch'])
            logp=train_z-train_z.max(1,keepdims=True)
            p=np.exp(logp);p/=p.sum(1,keepdims=True)
            expected=float((p*K).sum(1).mean())
            next_dual=max(0.,dual+spec['dual_lr']*(expected/cfg['budget']-1))
            event.update(train_expected_mean_k=expected,dual=dual,next_dual=next_dual,
                         decision_price=stats['decision_price'],entropy=float(-(p*np.log(np.maximum(p,1e-30))).sum(1).mean()))
        history.append(event)
        if criterion < best:
            best = criterion
            save_state(folder/'best.pt',dict(model=model.state_dict(),epoch=epoch+1,identity=identity,
                                            calibration=cal,decision_price=stats.get('decision_price')))
        scheduler.step()
        state = dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
                     epoch=epoch+1,best=best,history=history,identity=identity,
                     next_dual=next_dual,
                     cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state())
        save_state(latest,state)
        atomic_json(folder/'history.json',history)
        print(job['id'],event,flush=True)
        dual=next_dual
    state = torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'])
    calibration = state.get('calibration')
    if name == 'T3b':
        atomic_json(folder/'calibration.json',calibration)
    if name=='T4d':
        stats['decision_price']=state['decision_price']
    atomic_json(folder/'target_stats.json',{k:np.asarray(v).tolist() for k,v in stats.items()})
    report = []
    for split, rows in (('val',val),('test',test)):
        z = predictions(model,data,rows,cfg['eval_batch'])
        cost = decode(z,spec,stats,calibration,group_ids(a,rows,spec.get('pair_mode','random')))
        np.savez_compressed(folder/f'{split}_predictions.npz',rows=rows,logits=z,cost=cost)
        for metric in evaluate(cost,original[rows],a,rows,mode,cfg['eval_budgets'],width):
            metric.update(job=job['id'],method=name,mode=mode,seed=seed,split=split,
                          n=len(rows),best_epoch=state['epoch'],
                          parameters=sum(p.numel() for p in model.parameters()))
            if not name.startswith('T4') and name != 'T3b':
                predicted, measured = cost,original[rows]
                if name == 'T3a':
                    predicted = z*stats['utility_scale']
                    measured = (original[rows,:-1]-original[rows,1:])/np.diff(K)
                residual = np.square(predicted-measured).sum()
                variance = np.square(measured-measured.mean()).sum()
                metric['r2'] = float(1-residual/variance) if variance else None
                metric['r2_space'] = 'utility' if name == 'T3a' else 'original_degradation'
            if name.startswith('T4'):
                p = np.exp(z-z.max(1,keepdims=True))
                p /= p.sum(1,keepdims=True)
                metric['raw_expected_mean_k'] = float((p*K).sum(1).mean())
                metric['raw_argmax_mean_k'] = float(K[z.argmax(1)].mean())
            report.append(metric)
        if quality is not None:
            qtruth = targets(dict(method='T5a'),a['delta'],stats,quality)[rows]
            # Also report NLL to keep the cross-method table comparable.
            qreport = evaluate(cost,qtruth,a,rows,mode,cfg['eval_budgets'],width)
            atomic_json(folder/f'{split}_quality_metrics.json',qreport)
        if split == 'test':
            diagnostic = {}
            pu = (cost[:,:-1]-cost[:,1:])/np.diff(K)
            tu = (original[rows,:-1]-original[rows,1:])/np.diff(K)
            for group in ('template_id','question_id'):
                # Predictions vs original measured utility, same text group, different frame.
                good,total_pairs = 0,0
                for g in np.unique(a[group][rows]):
                    local = np.flatnonzero(a[group][rows]==g)
                    for i in local:
                        eligible = local[a['frame_row'][rows[local]] != a['frame_row'][rows[i]]]
                        for j in eligible[:8]:
                            diff = tu[i]-tu[j]
                            mask = np.abs(diff)>stats['rank_tie']
                            good += int((np.sign(pu[i]-pu[j])[mask]==np.sign(diff)[mask]).sum())
                            total_pairs += int(mask.sum())
                diagnostic[group] = dict(accuracy=good/total_pairs if total_pairs else None,comparisons=total_pairs)
            atomic_json(folder/'within_group.json',diagnostic)
            if mode == 'E1' and cfg.get('vision_shuffle',True):
                shuffled = rows.copy()
                for g in np.unique(a['template_id'][rows]):
                    members = np.flatnonzero(a['template_id'][rows]==g)
                    shuffled[members] = np.random.default_rng(seed).permutation(rows[members])
                z_shuffle = predictions(model,data,rows,cfg['eval_batch'],shuffled)
                shuffled_cost = decode(z_shuffle,spec,stats,calibration,group_ids(a,rows,spec.get('pair_mode','random')))
                shuffle_report = evaluate(shuffled_cost,original[rows],a,rows,mode,cfg['eval_budgets'],width)
                for item in shuffle_report:
                    item['changed_frame_fraction'] = float((a['frame_row'][shuffled]!=a['frame_row'][rows]).mean())
                atomic_json(folder/'test_vision_shuffle.json',shuffle_report)
    atomic_json(folder/'metrics.json',report)


if __name__ == '__main__':
    import sys
    work,output,job_path = sys.argv[1:]
    train_job(Path(work),Path(output),json.loads(Path(job_path).read_text(encoding='utf8')))
