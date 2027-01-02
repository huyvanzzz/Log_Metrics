"""Measured seven-point quality is never inferred from a dense predicted curve."""
import numpy as np
from scipy.stats import spearmanr
from . import K7
from .utility import differences


def tail(values):
    y = np.asarray(values, float)
    return dict(deg_pct=float(100*y.mean()), cvar95_pct=float(100*np.sort(y)[-max(1,int(np.ceil(.05*len(y)))):].mean()),
                **{f'p{q}_deg_pct':float(100*np.percentile(y,q)) for q in (50,95,99)})


def prediction_metrics(pred, target, costs, stats, logits=None):
    p, y = np.asarray(pred, float), np.asarray(target, float)
    error = p-y
    eps = np.finfo(float).eps
    bce = -(y*np.log(np.clip(p,eps,1-eps)) + (1-y)*np.log1p(-np.clip(p,eps,1-eps))).mean()
    if logits is not None:
        z=np.asarray(logits,float)
        bce=(np.logaddexp(0,z)-y*z).mean()
    denom = ((y-y.mean())**2).sum()
    g, valid = differences(y,costs)
    gh, _ = differences(p,costs)
    normalized = (gh-g)/np.asarray(stats['scale'])[None]
    intervals = []
    for j in range(6):
        v = valid[:,j]
        a, b = gh[v,j], g[v,j]
        tol = 1e-6*stats['scale'][j]
        signs = np.where(np.abs(a)<=tol,0,np.sign(a)) == np.where(np.abs(b)<=tol,0,np.sign(b))
        intervals.append(dict(mae=float(np.abs(a-b).mean()) if len(a) else None,
            rmse=float(np.sqrt(((a-b)**2).mean())) if len(a) else None,
            normalized_mae=float(np.abs(normalized[v,j]).mean()) if len(a) else None,
            normalized_rmse=float(np.sqrt((normalized[v,j]**2).mean())) if len(a) else None,
            sign_agreement=float(signs.mean()) if len(a) else None,
            spearman=float(spearmanr(a,b).statistic) if len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0 else None))
    return dict(mse=float((error**2).mean()), rmse=float(np.sqrt((error**2).mean())),
                mae=float(np.abs(error).mean()), soft_bce=float(bce),
                global_r2=float(1-(error**2).sum()/denom) if denom else None,
                per_budget_rmse=np.sqrt((error**2).mean(0)).tolist(), per_budget_mae=np.abs(error).mean(0).tolist(),
                monotonic_violation_rate=float((np.diff(p,axis=1)>1e-7).any(1).mean()), utility=intervals)


def observed_quality(target7, selected_k):
    if not np.isin(selected_k, K7).all():
        raise ValueError('Unknown selected K: teacher-forcing required; interpolation is not measured ground truth')
    y = np.asarray(target7)[np.arange(len(selected_k)), np.searchsorted(K7, selected_k)]
    return y


def allocation_metrics(pred, target7, costs, budgets, idx, lam):
    k = np.asarray(budgets)[idx]
    cp = costs[np.arange(len(k)), idx]
    result = dict(mean_k=float(k.mean()), std_k=float(k.std()), min_k=int(k.min()), max_k=int(k.max()),
                  mean_prefill_tflops=float(cp.mean()), off_grid_fraction=float((~np.isin(k,K7)).mean()),
                  histogram={str(int(v)):int((k==v).sum()) for v in np.unique(k)},
                  predicted_objective=float((pred[np.arange(len(k)),idx]+lam*cp).mean()))
    # Dense protocols stay prediction_only even if this particular allocation happens to hit K7.
    measured = tuple(np.asarray(budgets).tolist()) == K7
    result['evaluation_source'] = 'measured_7' if measured else 'prediction_only'
    if measured:
        true = observed_quality(target7,k)
        objective = target7 + lam*costs
        result.update(tail(true))
        result['fixed_lambda_regret'] = float((objective[np.arange(len(k)),idx]-objective.min(1)).mean())
    else:
        result.update(deg_pct=None,cvar95_pct=None)
    return result
