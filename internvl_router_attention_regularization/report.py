"""Validation-only hyperparameter selection; Pareto and visual-reliance diagnostics."""
from pathlib import Path
import numpy as np


def select(jobs,output,budget):
    from internvl_benchmark.store import read_json,atomic_json
    output=Path(output);groups={}
    for job in jobs:
        rows=read_json(output/job['id']/'metrics.json')
        val=next(r for r in rows if r['split']=='val' and r['budget']==budget)
        groups.setdefault(job['config']['family'],[]).append((val['deg_pct'],val['mse'],job['id'],job))
    selected=[min(group,key=lambda x:x[:3])[3] for family,group in sorted(groups.items())]
    atomic_json(output/'validation_selected_jobs.json',selected)
    return selected


def collect(jobs,output):
    from internvl_benchmark.store import read_json
    records=[]
    for job in jobs:
        for row in read_json(Path(output)/job['id']/'metrics.json'):
            records.append(dict(row))
    return records


def plot(work,output,jobs,selected,budget):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from internvl_benchmark.store import read_json
    from internvl_router.data import load_dataset
    from internvl_router_crb.metrics import router_cost
    from internvl_router_reg.policy import cost_matrix
    from internvl_router_supervision.targets import degradation
    output=Path(output);a=load_dataset(Path(work))['arrays']
    k=np.array([8,16,32,64,128,256,512]);records=[]
    for split,index in (('val',1),('test',2)):
        rows=np.flatnonzero(a['split']==index);truth=degradation(a['delta'][rows]);cost=cost_matrix(a['prompt_length'][rows])
        ri=np.arange(len(rows));length=np.diff(a['q_offsets'])[rows]
        curves=[]
        for job in selected:
            with np.load(output/job['id']/f'{split}_predictions.npz',allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['rows'],rows)
                curves.append((job['config']['family'],saved['cost'],router_cost('E0' if job['config']['text_only'] else 'E1',length).mean()/1e12))
        curves.append(('Oracle (label-aware)',truth,0.))
        for name,pred,overhead in curves:
            last=None
            for lam in np.r_[0.,np.geomspace(1e-6,1e3,160)]:
                chosen=(pred+lam*cost).argmin(1);key=chosen.tobytes()
                if key==last: continue
                last=key
                records.append(dict(split=split,variant=name,mean_k=float(k[chosen].mean()),
                    total_tflops=float(cost[ri,chosen].mean()+overhead),deg_pct=float(truth[ri,chosen].mean()*100)))
        records.extend(dict(split=split,variant='Hard top-K',mean_k=int(count),total_tflops=float(cost[:,j].mean()),
            deg_pct=float(truth[:,j].mean()*100)) for j,count in enumerate(k))
    with (output/'pareto.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    for key in ('total_tflops','mean_k'):
        fig,axes=plt.subplots(1,2,figsize=(14,5.5),constrained_layout=True)
        for ax,split in zip(axes,('val','test')):
            for name in dict.fromkeys(row['variant'] for row in records):
                pts=sorted((r for r in records if r['split']==split and r['variant']==name),key=lambda r:r[key])
                ax.plot([r[key] for r in pts],[r['deg_pct'] for r in pts],'^--' if name=='Hard top-K' else '-',label=name)
            if key=='mean_k': ax.set_xscale('log',base=2);ax.set_xticks(k,labels=[str(v) for v in k])
            ax.set(title=split,xlabel='Mean TFLOPs / QA' if key=='total_tflops' else 'Actual mean visual tokens K',ylabel='NLL degradation (%)')
            ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.savefig(output/f'pareto_{key}.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for job in selected:
        if job['config']['text_only']: continue
        diagnostics=read_json(output/job['id']/'attention_diagnostics.json')['test']
        for ax,key in zip(axes,('raw_mean','normalized_mean')):
            ax.plot([1,2],diagnostics[key],'o-',label=job['config']['family'])
    for ax,title in zip(axes,('Test visual attention mass','Test mass / uniform baseline')):
        ax.set(title=title,xlabel='Router layer',xticks=[1,2]);ax.grid(alpha=.2);ax.legend()
    fig.savefig(output/'attention_layers.png',dpi=150);plt.close(fig)
    # A validation-only grid view; test scores never choose sweep winners.
    e3=[j for j in jobs if j['config']['family']=='E3']
    alphas=sorted(set(j['config']['alpha'] for j in e3));betas=sorted(set(j['config']['beta'] for j in e3))
    heat=np.full((len(alphas),len(betas)),np.nan)
    for job in e3:
        val=next(r for r in read_json(output/job['id']/'metrics.json') if r['split']=='val' and r['budget']==budget)
        heat[alphas.index(job['config']['alpha']),betas.index(job['config']['beta'])]=val['deg_pct']
    fig,ax=plt.subplots(figsize=(6,5),constrained_layout=True)
    im=ax.imshow(heat,origin='lower',cmap='viridis_r')
    ax.set(xticks=range(len(betas)),xticklabels=betas,yticks=range(len(alphas)),yticklabels=alphas,
           xlabel='beta (alignment)',ylabel='alpha (normalized mass)',title='E3 validation degradation (%)')
    for i in range(len(alphas)):
        for j in range(len(betas)): ax.text(j,i,f'{heat[i,j]:.4f}',ha='center',va='center',color='white')
    fig.colorbar(im,ax=ax);fig.savefig(output/'validation_grid.png',dpi=150);plt.close(fig)
