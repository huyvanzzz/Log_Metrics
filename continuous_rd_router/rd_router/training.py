"""FP32 E1 recipe; epoch resume; shared validation allocation selection and legacy MSE."""
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from internvl_benchmark.store import atomic_json, digest, identity, read_json
from internvl_router import checkpoint as store
from internvl_router.config import ARCH, RECIPE, validate_recipe
from internvl_router.training import precision, seed_everything
from . import EXPERIMENTS, K7, SCHEMA, TRAIN_TYPES
from .model import RDRouter, predict_curve
from .policy import cost_matrix, calibrate, choose
from .utility import fit_scales, objective
from .metrics import tail

RECIPE_E1 = dict(RECIPE, epochs=10)


def code_identity():
    from . import __file__ as package_file
    folder = Path(package_file).parent
    return identity({p.name:digest(p) for p in sorted(folder.glob('*.py'))})


def baseline_identity():
    import internvl_router_reg
    vendor=Path(internvl_router_reg.__file__).resolve().parents[1]
    return identity({p.relative_to(vendor).as_posix():digest(p) for p in sorted(vendor.rglob('*'))
        if p.is_file() and p.suffix in ('.py','.txt','.json','.jsonl') and '__pycache__' not in p.parts})


def predict_raw(model, data, rows, batch_size=64):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0,len(rows),batch_size):
            outputs.append(model.encode_and_predict(*data.batch(rows[start:start+batch_size])).float().cpu().numpy())
    raw = np.concatenate(outputs)
    if not np.isfinite(raw).all():
        raise ValueError('Nonfinite raw predictions')
    return raw


def validate_model(model, data, rows, cost, targets=(64,76), gamma=0., stats=None):
    raw = predict_raw(model,data,rows)
    pred = predict_curve(raw,model.head_type)
    truth = data.target[rows]
    bce = float(torch.nn.functional.binary_cross_entropy_with_logits(
        model.decode_logits(torch.from_numpy(raw)), torch.from_numpy(truth)))
    total,_,u=objective(model.decode_logits(torch.from_numpy(raw)),torch.from_numpy(truth),gamma,
                        torch.as_tensor(cost,dtype=torch.float32) if gamma else None,stats)
    points=[]
    for target in targets:
        cal=calibrate(pred,cost,target)
        idx=choose(pred,cost,cal['lam'])
        points.append(dict(target=target,mean_k=cal['mean_k'],**tail(truth[np.arange(len(rows)),idx])))
    return dict(mse=float(((pred-truth)**2).mean()), bce=bce,utility=float(u),total_loss=float(total),
                allocation=float(np.mean([p['deg_pct'] for p in points])), points=points)


def train(data, output, experiment, gamma=0., *, recipe=None, selection='allocation',
          smoke=False, stop_after=None):
    if experiment not in TRAIN_TYPES or selection not in ('allocation','legacy_mse'):
        raise ValueError('Train only E1/E2/E3/E5/E6; E4/E7 reuse checkpoints')
    head, utility, _, _ = EXPERIMENTS[experiment]
    if not np.isfinite(gamma) or gamma<0 or (not utility and gamma != 0):
        raise ValueError('Gamma incompatible with experiment')
    recipe = validate_recipe(dict(recipe or RECIPE_E1))
    if not smoke and recipe != dict(RECIPE_E1, seed=recipe['seed']):
        raise ValueError('Core runs keep E1 recipe; changed recipe must be marked smoke')
    precision()
    seed_everything(recipe['seed'])
    folder=Path(output)
    folder.mkdir(parents=True,exist_ok=True)
    tr,val,_=data.rows
    costs=cost_matrix(data.a['prompt_length']) if gamma else None
    stats=fit_scales(data.target[tr],costs[tr]) if gamma else None
    meta=dict(schema=SCHEMA,experiment=experiment,head_type=head,base_budgets=list(K7),
        loss_type='soft_bce_utility' if utility else 'soft_bce',gamma=float(gamma),
        utility=stats,recipe=recipe,backbone=dict(ARCH),cells=16,max_question=119,
        data_fingerprint=data.fingerprint,train_ids_sha=identity(data.ids[tr].tolist()),
        validation_ids_sha=identity(data.ids[val].tolist()),selection=selection,
        smoke=smoke,head_initialization='baseline_default_linear',code_sha=code_identity(),
        baseline_source_sha=baseline_identity(),
        baseline_revision='cc60b773698c4d95705acb7632256f105105967a',
        baseline_overlay='layer17_train_four_notebook')
    fingerprint=identity(meta)
    meta['fingerprint']=fingerprint
    config=folder/'config_resolved.json'
    if config.exists() and read_json(config)!=meta:
        raise ValueError('Existing run identity differs; choose another output')
    atomic_json(config,meta)
    if stats:
        atomic_json(folder/'utility_stats.json',dict(stats,train_ids_sha=meta['train_ids_sha'],cost_unit='tflops',
                    base_budgets=list(K7),data_fingerprint=data.fingerprint))
    model=RDRouter(head).to(data.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=recipe['lr'],weight_decay=recipe['weight_decay'])
    scheduler=torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=recipe['gamma'])
    checkpoints=folder/'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    latest=checkpoints/'latest.pt'
    history=[]
    best=None
    best_mse=None
    start_epoch=0
    if latest.exists():
        saved=store.load(latest)
        if saved['fingerprint']!=fingerprint:
            raise ValueError('Resume identity mismatch')
        model.load_state_dict(saved['model'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        start_epoch=saved['epochs_done']
        history,best,best_mse=saved['history'],saved['best'],saved['best_mse']
        store.restore_rng(saved['rng'])
    else:
        # Exactly the legacy training RNG reset after model initialization.
        seed_everything(recipe['seed'])
    valcost=cost_matrix(data.a['prompt_length'][val])
    for epoch in range(start_epoch,recipe['epochs']):
        started=time.monotonic()
        order=torch.randperm(len(tr),generator=torch.Generator().manual_seed(recipe['seed']+epoch)).numpy()
        model.train()
        totals=np.zeros(3)
        norms=[]
        for start in range(0,len(order),recipe['batch_size']):
            rows=tr[order[start:start+recipe['batch_size']]]
            z=model(*data.batch(rows))
            y=torch.as_tensor(data.target[rows],device=data.device)
            c=torch.as_tensor(costs[rows],dtype=torch.float32,device=data.device) if gamma else None
            loss,bce,u=objective(z,y,gamma,c,stats)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),recipe['clip'],error_if_nonfinite=True)
            optimizer.step()
            totals+=len(rows)*np.array([float(loss.detach()),float(bce.detach()),float(u.detach())])
            norms.append(float(norm))
        scheduler.step()
        metrics=validate_model(model,data,val,valcost,gamma=gamma,stats=stats)
        score=(metrics['allocation'],metrics['mse']) if selection=='allocation' else (metrics['mse'],metrics['bce'])
        improved=best is None or score<tuple(best['score'])
        mse_improved=best_mse is None or (metrics['mse'],metrics['bce'])<tuple(best_mse['score'])
        row=dict(epoch=epoch+1,train_loss=totals[0]/len(tr),train_bce=totals[1]/len(tr),train_utility=totals[2]/len(tr),
            weighted_utility=gamma*totals[2]/len(tr),utility_bce_ratio=gamma*totals[2]/max(totals[1],1e-30),
            grad_norm_mean=float(np.mean(norms)),val_mse=metrics['mse'],val_bce=metrics['bce'],
            val_utility=metrics['utility'],val_weighted_utility=gamma*metrics['utility'],val_loss=metrics['total_loss'],
            val_allocation_deg_pct=metrics['allocation'],lr=optimizer.param_groups[0]['lr'],seconds=time.monotonic()-started)
        history.append(row)
        state=dict(model=model.state_dict(),metadata=meta,epoch=epoch+1,metrics=metrics,fingerprint=fingerprint)
        if improved:
            best=dict(epoch=epoch+1,score=list(score))
            store.atomic_save(state,checkpoints/'best.pt')
        if mse_improved:
            best_mse=dict(epoch=epoch+1,score=[metrics['mse'],metrics['bce']])
            store.atomic_save(state,checkpoints/'best_mse.pt')
        store.atomic_save(dict(state,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            epochs_done=epoch+1,history=history,best=best,best_mse=best_mse,rng=store.rng_state()),latest)
        with (folder/'training_history.csv').open('w',newline='',encoding='utf8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader();writer.writerows(history)
        print(experiment,json.dumps(row),flush=True)
        if stop_after and epoch+1>=stop_after:
            break
    complete=len(history)==recipe['epochs']
    result=dict(complete=complete,best=best,best_mse=best_mse,fingerprint=fingerprint,
                checkpoint_sha=digest(checkpoints/'best.pt'),validation_only=True)
    atomic_json(folder/'training_complete.json',result)
    return result


def load_model(path, device='cpu'):
    """Legacy defaults to independent only after strict shape validation."""
    precision()
    saved=torch.load(path,map_location='cpu',weights_only=True)
    state=saved.get('model',saved)
    meta=saved.get('metadata')
    if meta is None:
        if ('head.3.weight' not in state or state['head.3.weight'].shape[0]!=7 or
                'cell.weight' not in state or 'position.weight' not in state):
            raise ValueError('Legacy checkpoint must be independent 7-head')
        cells=int(state['cell.weight'].shape[0])
        max_q=int(state['position.weight'].shape[0])
        model=RDRouter('independent_7',cells=cells,max_question=max_q)
    else:
        if meta['schema']!=SCHEMA or identity({k:v for k,v in meta.items() if k!='fingerprint'})!=meta['fingerprint']:
            raise ValueError('Checkpoint metadata integrity failure')
        if meta['code_sha']!=code_identity() or meta['baseline_source_sha']!=baseline_identity():
            raise ValueError('Checkpoint source differs; use the exact training notebook build')
        model=RDRouter(meta['head_type'],cells=meta['cells'],max_question=meta['max_question'],arch=meta['backbone'])
    model.load_state_dict(state,strict=True)
    return model.eval().to(device),meta
