"""Token-count-aware router cost and dense internal Pareto curves."""
from pathlib import Path
import numpy as np
from . import VARIANTS


def router_cost(variant, lengths):
    count = VARIANTS[variant][1]
    length = np.asarray(lengths,np.float64)
    n = length+count+1
    return (2*(length+count)*2048*256+2*(8*n*256**2+4*n*n*256+4*n*256*512)
            +2*(256*64+64*7))


def plot(work, output, variants, budget):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from internvl_router.data import load_dataset
    from internvl_router_reg.policy import cost_matrix,calibrate_lambda
    from internvl_router_supervision.targets import degradation
    from internvl_benchmark.store import read_json
    output = Path(output)
    arrays = load_dataset(Path(work))['arrays']
    k = np.array([8,16,32,64,128,256,512])
    colors = dict(zip(variants,plt.get_cmap('tab10').colors))
    records = []
    for split,index in (('val',1),('test',2)):
        rows = np.flatnonzero(arrays['split']==index)
        truth = degradation(arrays['delta'][rows])
        cost = cost_matrix(arrays['prompt_length'][rows])
        length = np.diff(arrays['q_offsets'])[rows]
        ri = np.arange(len(rows))
        predictions = {}
        for name in variants:
            with np.load(output/'models'/name/f'{split}_predictions.npz',allow_pickle=False) as saved:
                np.testing.assert_array_equal(rows,saved['rows'])
                predictions[name] = saved['cost']
        predictions['Oracle (label-aware)'] = truth
        for name,pred in predictions.items():
            overhead = 0. if name.startswith('Oracle') else float(router_cost(name,length).mean()/1e12)
            previous = None
            for lam in np.r_[0.,np.geomspace(1e-6,1e3,160)]:
                chosen = (pred+lam*cost).argmin(1)
                key = chosen.tobytes()
                if key==previous:
                    continue
                previous = key
                records.append(dict(split=split,variant=name,mean_k=float(k[chosen].mean()),
                    total_tflops=float(cost[ri,chosen].mean()+overhead),deg_pct=float(truth[ri,chosen].mean()*100),highlight=False))
            if name in variants:
                fit = calibrate_lambda(pred,cost,budget)
                cls = fit['classes']
                records.append(dict(split=split,variant=name,mean_k=float(k[cls].mean()),
                    total_tflops=float(cost[ri,cls].mean()+overhead),deg_pct=float(truth[ri,cls].mean()*100),highlight=True))
        for j,count in enumerate(k):
            records.append(dict(split=split,variant='Hard top-K',mean_k=int(count),
                total_tflops=float(cost[:,j].mean()),deg_pct=float(truth[:,j].mean()*100),highlight=False))
    with (output/'pareto.csv').open('w',encoding='utf8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    for key,xlabel in (('total_tflops','Mean TFLOPs / QA (router + LLM prefill)'),('mean_k','Actual mean visual tokens kept by LLM')):
        fig,axes = plt.subplots(1,2,figsize=(14,5.5),constrained_layout=True)
        for ax,split in zip(axes,('val','test')):
            for name in [*variants,'Hard top-K','Oracle (label-aware)']:
                points = sorted((r for r in records if r['split']==split and r['variant']==name),key=lambda r:r[key])
                color = colors.get(name,'#078b63' if name.startswith('Oracle') else '#475569')
                ax.plot([r[key] for r in points],[r['deg_pct'] for r in points],
                    '^--' if name=='Hard top-K' else '-',color=color,linewidth=1.6,label=name)
                marked = [r for r in points if r['highlight']]
                ax.scatter([r[key] for r in marked],[r['deg_pct'] for r in marked],color=color,s=40,edgecolors='white',zorder=4)
            if key=='mean_k':
                ax.set_xscale('log',base=2);ax.set_xticks(k,labels=[str(v) for v in k])
            ax.set(title=split,xlabel=xlabel,ylabel='Measured NLL degradation (%)')
            ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.suptitle('E3-E8 router-input compression · MSE · best checkpoints')
        fig.savefig(output/f'pareto_{key}.png',dpi=150)
        plt.close(fig)
    # The same training criterion for every variant; no official scores select checkpoints.
    fig,axes = plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for name in variants:
        history = read_json(output/'models'/name/'history.json')
        for ax,key in zip(axes,('loss','deg_pct')):
            ax.plot([r['epoch'] for r in history],[r[key] for r in history],color=colors[name],label=name)
    for ax,title in zip(axes,('Training MSE','Validation degradation at target budget')):
        ax.set(title=title,xlabel='Epoch');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(output/'learning_curves.png',dpi=150)
    plt.close(fig)
    return output/'pareto_total_tflops.png'
