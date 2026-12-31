"""Pure NumPy spatial supervision, train-only thresholds and matched shuffles."""
import numpy as np
from . import LENGTH_EDGES


def pool_importance(scores):
    values=np.asarray(scores,np.float64)
    if values.ndim!=2 or values.shape[1]!=1536 or not np.isfinite(values).all() or (values<0).any():
        raise ValueError('Expected finite nonnegative alpha07 scores [QA,1536]')
    pooled=values.reshape(-1,6,4,4,4,4).sum(axis=(3,5)).reshape(-1,96)
    total=pooled.sum(1,keepdims=True)
    valid=total[:,0]>0
    pooled=np.divide(pooled,total,out=np.full_like(pooled,1/96),where=total>0)
    return pooled.astype(np.float32),valid


def calibrate(lengths, normalized_mass, percentile=75., min_count=128, edges=LENGTH_EDGES):
    lengths=np.asarray(lengths)
    mass=np.asarray(normalized_mass,np.float64)
    if (mass.ndim!=2 or mass.shape[0]!=len(lengths) or not len(lengths)
            or not np.isfinite(mass).all() or (lengths<1).any() or (lengths>edges[-1]).any()):
        raise ValueError('Expected valid training question lengths and [QA,layer] normalized masses')
    bins=np.searchsorted(edges,lengths,side='left')
    thresholds=[];supports=[];counts=[]
    for index in range(len(edges)):
        radius=0
        selected=bins==index
        while selected.sum()<min_count and radius<len(edges):
            radius+=1
            selected=np.abs(bins-index)<=radius
        thresholds.append(np.percentile(mass[selected],percentile,axis=0).tolist())
        supports.append(np.unique(bins[selected]).tolist())
        counts.append(int((bins==index).sum()))
    return dict(edges=list(edges),thresholds=thresholds,counts=counts,support_bins=supports,
                percentile=float(percentile),min_count=int(min_count),fit_split='train',
                feasibility_margin=1e-4)


def thresholds_for(calibration, lengths):
    lengths=np.asarray(lengths)
    bins=np.searchsorted(calibration['edges'],lengths,side='left')
    if (bins>=len(calibration['edges'])).any() or (lengths<1).any():
        raise ValueError('Question length outside calibrated domain')
    raw=np.asarray(calibration['thresholds'])[bins]
    cap=((97+lengths)/96*(1-calibration.get('feasibility_margin',1e-4)))[:,None]
    return np.minimum(raw,cap),raw>cap


def matched_shuffle(rows, templates, frames, seed):
    """Permutation within template; mark the achievable different-frame subset."""
    rows=np.asarray(rows)
    donor=rows.copy()
    rng=np.random.default_rng(seed)
    for group in np.unique(templates[rows]):
        local=np.flatnonzero(templates[rows]==group)
        frame=frames[rows[local]]
        _,ids=np.unique(frame,return_inverse=True)
        order=local[np.argsort(rng.permutation(ids.max()+1)[ids],kind='stable')]
        width=np.bincount(ids).max()
        donor[order]=rows[np.roll(order,-int(width))]
    changed=frames[rows]!=frames[donor]
    return donor,changed
