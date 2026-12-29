"""Train-only group calibration and entropy-constrained decision costs (NumPy)."""
import numpy as np
from .targets import K


def group_key(mode):
    return {'random':None,'task':'task_id','template':'template_id','question':'question_id'}[mode]


def group_ids(arrays, rows, mode):
    key = group_key(mode)
    return np.zeros(len(rows),dtype=np.int64) if key is None else np.asarray(arrays[key])[rows]


def fit_group_calibration(x, u, groups, ridge=0.05, shrinkage=16.):
    """Restore group offsets absent from within-group ranking; ridge avoids huge slopes.

    Inputs must be TRAIN predictions/labels only. Validation is reserved for selection.
    This is magnitude supervision in post-hoc calibration, not a pure ranking policy.
    """
    x,u=np.asarray(x,np.float64),np.asarray(u,np.float64)
    names, inverse, counts=np.unique(groups,return_inverse=True,return_counts=True)
    mx=np.zeros((len(names),6)); mu=np.zeros_like(mx)
    np.add.at(mx,inverse,x);np.add.at(mu,inverse,u)
    mx/=counts[:,None];mu/=counts[:,None]
    dx=x-mx[inverse];du=u-mu[inverse]
    # Dimensionless ridge in the standardized-score space.
    slope=np.maximum((dx*du).mean(0),0)/(np.square(dx).mean(0)+ridge)
    weight=counts[:,None]/(counts[:,None]+shrinkage)
    prior=weight*mu+(1-weight)*u.mean(0)
    return dict(groups=names.tolist(),mean_x=mx.tolist(),prior=prior.tolist(),slope=slope.tolist(),
                global_x=x.mean(0).tolist(),global_u=u.mean(0).tolist(),
                source='train_only',counts=counts.tolist())


def apply_group_calibration(x, groups, fit):
    names=np.asarray(fit['groups']); slots=np.searchsorted(names,groups)
    valid=(slots<len(names)) & (names[np.minimum(slots,len(names)-1)]==groups)
    mx=np.broadcast_to(fit['global_x'],x.shape).copy()
    prior=np.broadcast_to(fit['global_u'],x.shape).copy()
    mx[valid]=np.asarray(fit['mean_x'])[slots[valid]]
    prior[valid]=np.asarray(fit['prior'])[slots[valid]]
    return prior+(x-mx)*np.asarray(fit['slope'])


def soft_policy(d, price, temperature):
    z=-(np.asarray(d)+price*K)/temperature
    z-=z.max(1,keepdims=True)
    p=np.exp(z)
    return p/p.sum(1,keepdims=True)


def entropy_price(d, budget, temperature):
    """Train-label initialization of a nonnegative global token price."""
    if (soft_policy(d,0,temperature)*K).sum(1).mean()<=budget:
        return 0.
    lo,hi=0.,1.
    for _ in range(70):
        mid=(lo+hi)/2
        if (soft_policy(d,mid,temperature)*K).sum(1).mean()>budget:
            lo=mid
        else:
            hi=mid
    return hi


def decision_cost(logits, temperature, price):
    """If p ∝ exp(-(d+price*K)/T), this recovers d up to a row constant."""
    return -temperature*np.asarray(logits)-price*K
