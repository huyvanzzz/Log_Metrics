"""Reuse the supplied official baseline; compare measured offline Pareto curves."""
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from .capacity import ARCHITECTURES, BASELINE_ARCH, BASELINE_NAME, router_cost

K = np.array([8,16,32,64,128,256,512])
BASELINE_OFFICIAL = dict(method='T0',loss='mse',variant=BASELINE_NAME,
    layers=2,d_model=256,heads=4,ffn=512,parameters=2166023,
    mean_k=64.000000,total_tflops=0.532747,ACC=0.843987,
    **{'BLEU-1':0.657882,'BLEU-2':0.600323,'BLEU-3':0.550325,'BLEU-4':0.504554,
       'METEOR':0.349720,'ROUGE-L':0.367767,'CIDEr':0.765540},
    row_source='user-provided official result; no official rerun')


def baseline_job(job):
    return (job.get('mode')=='E1' and job.get('spec',{}).get('method')=='T0'
            and job['spec'].get('loss')=='mse'
            and job.get('config',{}).get('router_arch',BASELINE_ARCH)==BASELINE_ARCH)


def import_baseline(source, destination, root='/kaggle/input'):
    """Return False if absent; accept only original T0 MSE, never a larger T0 router."""
    destination = Path(destination)
    if (destination/'best.pt').exists():
        if not baseline_job(json.loads((destination/'job.json').read_text(encoding='utf8'))):
            raise ValueError('Existing baseline is not original T0 MSE')
        return True
    if not source:
        return False
    base = Path(root) if source=='auto' else Path(source)
    candidates = []
    if base.is_file() and base.suffix=='.pt':
        base = base.parent
    paths = [base] if base.is_file() else list(base.rglob('job.json'))+list(base.rglob('*.zip'))
    if base.is_dir() and (base/'job.json').exists() and base/'job.json' not in paths:
        paths.append(base/'job.json')
    for path in paths:
        if path.suffix=='.zip':
            with zipfile.ZipFile(path) as archive:
                names = set(archive.namelist())
                for name in names:
                    if name.endswith('/job.json') and baseline_job(json.loads(archive.read(name))):
                        prefix = name.rsplit('/',1)[0]
                        if prefix+'/best.pt' in names:
                            candidates.append((path,prefix))
        elif path.name=='job.json' and (path.parent/'best.pt').exists():
            if baseline_job(json.loads(path.read_text(encoding='utf8'))):
                candidates.append((path.parent,None))
    if len(candidates)>1:
        raise ValueError(f'Multiple T0 MSE baseline checkpoints; set BASELINE_INPUT explicitly: {candidates}')
    if not candidates:
        if source!='auto':
            raise ValueError('No original T0 MSE checkpoint at BASELINE_INPUT')
        return False
    path,prefix = candidates[0]
    destination.mkdir(parents=True,exist_ok=True)
    if prefix is None:
        for name in ('job.json','best.pt'):
            shutil.copyfile(path/name,destination/name)
    else:
        with zipfile.ZipFile(path) as archive:
            for name in ('job.json','best.pt'):
                (destination/name).write_bytes(archive.read(prefix+'/'+name))
    (destination/'baseline_source.json').write_text(json.dumps(dict(source=str(path),prefix=prefix)),encoding='utf8')
    return True


def baseline_predictions(work, output, expected_dataset):
    """Only offline inference; this function never prepares or generates official QA."""
    import torch
    from internvl_router_crb.training import Inputs
    from .official import load_router
    from .experiment import predictions,evaluate,atomic_json
    from .targets import degradation
    folder = Path(output)/'models'/BASELINE_NAME
    model,epoch = load_router(folder,expected_dataset,'mse',method='T0',expected_arch=BASELINE_ARCH)
    data = Inputs(Path(work),'E1','cuda:0')
    report = []
    for split,index in (('val',1),('test',2)):
        rows = np.flatnonzero(data.a['split']==index)
        z = predictions(model,data,rows,128)
        cost = 1/(1+np.exp(-np.clip(z,-60,60)))
        np.savez_compressed(folder/f'{split}_predictions.npz',rows=rows,logits=z,cost=cost)
        for metric in evaluate(cost,degradation(data.a['delta'][rows]),data.a,rows,'E1',[32,64,128],7,BASELINE_ARCH):
            report.append(dict(metric,method='T0',loss='mse',split=split,best_epoch=epoch,parameters=2166023))
    atomic_json(folder/'metrics.json',report)
    del model,data
    torch.cuda.empty_cache()
    return epoch


def sweep(predicted, truth, costs, overhead=0., lambdas=None):
    """Label-aware oracle is a lambda sweep, not a certified constrained optimum."""
    predicted,truth,costs = [np.asarray(x,np.float64) for x in (predicted,truth,costs)]
    if predicted.shape!=truth.shape or truth.shape!=costs.shape or truth.ndim!=2 or truth.shape[1]!=7:
        raise ValueError('Expected matching [N,7] predictions, truth and costs')
    if not len(truth) or not all(np.isfinite(x).all() for x in (predicted,truth,costs)):
        raise ValueError('Pareto inputs must be nonempty and finite')
    lambdas = np.r_[0.,np.geomspace(1e-6,1e3,80)] if lambdas is None else lambdas
    points = []
    for lam in lambdas:
        chosen = (predicted+float(lam)*costs).argmin(1)
        points.append(point(chosen,truth,costs,overhead,lam=float(lam)))
    return points


def point(chosen, truth, costs, overhead=0., **extra):
    rows = np.arange(len(truth))
    measured = truth[rows,chosen]
    return dict(mean_k=float(K[chosen].mean()),total_tflops=float(costs[rows,chosen].mean()+overhead),
                deg_pct=float(measured.mean()*100),**extra)


def pareto_points(arrays, split, predictions, architectures, budget=64):
    from internvl_router_reg.policy import cost_matrix,calibrate_lambda
    from .targets import degradation
    rows = np.flatnonzero(arrays['split']=={'val':1,'test':2}[split])
    truth = degradation(arrays['delta'][rows])
    costs = cost_matrix(arrays['prompt_length'][rows])
    lengths = np.diff(arrays['q_offsets'])[rows]
    result = []
    for name,predicted in predictions.items():
        overhead = float(router_cost(architectures[name],lengths).mean()/1e12)
        seq = sweep(predicted,truth,costs,overhead)
        fit = calibrate_lambda(predicted,costs,budget)
        seq.append(point(fit['classes'],truth,costs,overhead,lam=fit['lam'],highlight=True))
        result.extend(dict(split=split,variant=name,**p) for p in seq)
    for label,seq in (
        ('Hard top-K',[point(np.full(len(rows),j),truth,costs,lam=None) for j in range(7)]),
        ('Oracle (label-aware lambda sweep)',sweep(truth,truth,costs))):
        result.extend(dict(split=split,variant=label,**p) for p in seq)
    return result


def draw(points, prefix, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import csv
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True,exist_ok=True)
    fields = list(dict.fromkeys(key for row in points for key in row))
    with prefix.with_suffix('.csv').open('w',encoding='utf8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(points)
    splits = list(dict.fromkeys(row['split'] for row in points))
    fig,axes = plt.subplots(1,len(splits),figsize=(7*len(splits),5),squeeze=False,constrained_layout=True)
    for ax,split in zip(axes.flat,splits):
        rows = [row for row in points if row['split']==split]
        for label in dict.fromkeys(row['variant'] for row in rows):
            group = sorted((row for row in rows if row['variant']==label),key=lambda row:row['total_tflops'])
            line, = ax.plot([p['total_tflops'] for p in group],[p['deg_pct'] for p in group],'.-',label=label)
            marked = [row for row in group if row.get('highlight',False)]
            ax.scatter([p['total_tflops'] for p in marked],[p['deg_pct'] for p in marked],s=75,
                       color=line.get_color(),edgecolors='white',zorder=5)
        ax.set(title=f'{title} · {split}',xlabel='Mean TFLOPs (router + LLM prefill)',ylabel='Measured NLL degradation (%)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(prefix.with_suffix('.png'),dpi=150)
    plt.close(fig)
    return prefix.with_suffix('.png')


def plot_pareto(work, output, variants, budget=64):
    from internvl_router.data import load_dataset
    output = Path(output)
    arrays = load_dataset(Path(work))['arrays']
    arches = {BASELINE_NAME:BASELINE_ARCH,**{n:ARCHITECTURES[n] for n in variants}}
    points = []
    for split,index in (('val',1),('test',2)):
        expected = np.flatnonzero(arrays['split']==index)
        predictions = {}
        for name in arches:
            with np.load(output/'models'/name/f'{split}_predictions.npz',allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['rows'],expected)
                predictions[name] = saved['cost']
        points.extend(pareto_points(arrays,split,predictions,arches,budget))
    return draw(points,output/'pareto','Best checkpoints · dots at target budget')


def epoch_pareto(output, job, z, rows, arrays, epoch):
    """Atomic per-worker predictions let both workers plot the latest validation curves."""
    output = Path(output)
    folder = output/job['id']
    snapshot = folder/'val_latest_predictions.npz'
    tmp = snapshot.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream,rows=rows,cost=1/(1+np.exp(-np.clip(z,-60,60))),epoch=epoch)
    tmp.replace(snapshot)
    arches = {BASELINE_NAME:BASELINE_ARCH,**ARCHITECTURES}
    predictions = {}
    for name in arches:
        path = output/'models'/name/('val_predictions.npz' if name==BASELINE_NAME else 'val_latest_predictions.npz')
        if not path.exists():
            return  # The other worker has not completed its first validation yet.
        with np.load(path,allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['rows'],rows)
            predictions[name] = saved['cost']
    points = pareto_points(arrays,'val',predictions,arches,job['config']['budget'])
    draw(points,folder/f'pareto_epoch_{epoch:02d}','Latest completed epochs (baseline = best checkpoint)')
