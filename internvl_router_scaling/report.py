"""Matched budget, full lambda sweeps and learning curves for E0 and E1."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from internvl_benchmark.store import read_json
from internvl_router.config import K_VALUES
from .sampling import RATES, MODELS

COLORS = {30:'#B45829', 50:'#8A56AC', 80:'#008477', 100:'#1756AF'}
NAMES = {'E0':'E0 · Text only', 'E1':'E1 · Text + vision'}
SPLITS = {'val':'Validation','test':'Internal test'}


def save(fig, out, name, pdf=None):
    fig.savefig(out/f'{name}.png', dpi=165, bbox_inches='tight')
    if pdf is not None:
        pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)


def distributions(output):
    root = output/'sampling'
    tasks = pd.read_csv(root/'question_types.csv')
    detail = pd.read_csv(root/'templates.csv',keep_default_na=False)
    summary = pd.read_csv(root/'coverage.csv')
    fig,axes = plt.subplots(2,2,figsize=(13.5,8.3),layout='constrained')
    ax = axes[0,0]
    share = tasks.pivot(index='rate', columns='qtype', values='share')
    share.plot.barh(stacked=True,ax=ax,color=['#A95828','#1957A5','#1D8878','#8D67AC'],width=.65)
    ax.set(title='Question types · fraction of selected QA',xlabel='QA (%)',ylabel='Train subset',
           xlim=(0,100),yticklabels=[f'{p}%' for p in share.index])
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.34),ncol=4,fontsize=9)
    ax = axes[0,1]
    profile = detail.pivot(index=['qtype','template'], columns='rate', values='count').sort_values(100,ascending=False)
    profile = profile.div(profile.sum(0),axis=1)*100
    for p in RATES:
        x = np.arange(1,len(profile)+1)
        ax.plot(x, profile[p].cumsum(),color=COLORS[p],ls='--' if p==100 else '-', label=f'{p}%')
    ax.set(xscale='log',title='Cumulative share · same template order', xlabel='Rank by frequency on full train',
           ylabel='Cumulative QA (%)')
    ax.legend()
    axes[1,0].bar([f'{p}%' for p in RATES],summary.templates,color=list(COLORS.values()))
    axes[1,0].set(title='Coverage of question type × template',ylabel='Strata represented',
                  ylim=(0,summary.templates.max()*1.16))
    axes[1,0].bar_label(axes[1,0].containers[0],padding=4)
    axes[1,1].bar([f'{p}%' for p in RATES],summary.joint_tv_pct,color=list(COLORS.values()))
    axes[1,1].set(title='Total variation from full train · lower is closer',ylabel='Type × template TV (%)',
                  ylim=(0,max(1,summary.joint_tv_pct.max()*1.2)))
    axes[1,1].bar_label(axes[1,1].containers[0],fmt='%.3f',padding=4)
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.16)
    fig.suptitle('Training set composition · QA-level nested subsets',weight='bold',fontsize=16)
    save(fig,root,'distribution')
    return summary, tasks.pivot(index='qtype', columns='rate', values='count')


def tables(output):
    curves, summary, learning, budgets, hist = [], [], [], [], []
    anchors = {}
    for p in RATES:
        for model in MODELS:
            root = output/f'p{p}'/model
            receipt = root/'offline.json'
            if not receipt.exists():
                continue
            result = read_json(receipt)
            common = dict(variant=model,rate=p,questions=len(np.load(output/'sampling'/f'train_{p}.npy')),
                          epoch=result['meta']['best']['epoch'])
            learning.extend(dict(**common,step=e['epoch'],**{k:v for k,v in e.items() if k!='epoch'})
                            for e in result['history'])
            for split in SPLITS:
                info = result[split]
                router = info['router']
                ref = info['fixed_k'], info['oracle_sweep']
                if anchors.setdefault(split,ref)!=ref:
                    raise ValueError('Reference curves differ between experiments')
                expected = np.load(output/'sampling'/f'{split}.npy')
                with np.load(root/f'offline_{split}.npz') as stored:
                    np.testing.assert_array_equal(stored['rows'],expected)
                    if stored['logits'].shape != (len(expected),7):
                        raise ValueError('Predictions do not cover the entire split')
                summary.append(dict(**common, split=split, rows=info['rows'], parameters=result['meta']['trainable'],
                                    mse=info['mse'], bce=info['soft_bce'], mae=info['mae'], global_r2=info['global_r2'],
                                    mean_r2=info['r2'], deg_pct=router['deg_pct'], cvar95_pct=router['cvar95_pct'],
                                    mean_k=router['mean_k'], reached=info['reached'], gain_pct=info['gain_vs_fixed_pct'],
                                    tflops=router['flops']['total']/1e12, router_gflops=router['flops']['router']/1e9,
                                    oracle_deg_pct=info['oracle']['deg_pct'], lam=info['lam']))
                for i,k in enumerate(K_VALUES):
                    budgets.append(dict(**common, split=split,k=k,r2=info['r2_per_k'][i],mse=info['mse_per_k'][i]))
                    hist.append(dict(**common, split=split,k=k,pct=100*info['histogram'][i]/info['rows']))
                def add(label, points, rate=None, source='grid'):
                    for x in points:
                        curves.append(dict(split=split,variant=label,rate=rate,source=source,lam=x.get('lam'),
                                           mean_k=x['mean_k'],tflops=x['flops']['total']/1e12,
                                           deg_pct=x['deg_pct'],cvar95_pct=x['cvar95_pct']))
                add(model,info['sweep'],p)
                add(model,[dict(router,lam=info['lam'])],p,'calibrated')
                if p==RATES[0] and model==MODELS[0]:
                    add('Fixed K',info['fixed_k'].values(),source='fixed')
                    add('Oracle',info['oracle_sweep'])
    result = pd.DataFrame(summary)
    if result.empty:
        raise ValueError('Train at least one E0/E1 pair')
    for records,key in ((curves,'pareto'),(learning,'epochs'),(budgets,'per_budget'),(hist,'allocation')):
        pd.DataFrame(records).to_csv(output/f'{key}.csv',index=False)
    result.to_csv(output/'metrics.csv',index=False)
    columns = ['mse','mae','global_r2','mean_r2','deg_pct','cvar95_pct','mean_k','gain_pct','tflops']
    index = result.set_index(['split','variant','rate'])
    paired = []
    for (split, model, p), row in index.iterrows():
        for control, rate in ((model,100), ('E0',p)):
            key = (split,control,rate)
            if key not in index.index or (control==model and rate==p):
                continue
            base = index.loc[key]
            hit = bool(row.reached and base.reached)
            delta = {c:row[c]-base[c] for c in columns}
            if not hit:
                for label in ('deg_pct','cvar95_pct','gain_pct'):
                    delta[label] = None
            paired.append(dict(split=split, model=model, rate=p, baseline=control, base_rate=rate,
                               matched=hit, **delta))
    paired = pd.DataFrame(paired)
    paired.to_csv(output/'paired.csv',index=False)
    return result,paired


def frontier(frame):
    """Retain only non-dominated measured allocations within this policy."""
    df = frame.sort_values(['tflops','deg_pct']).drop_duplicates('tflops')
    return df[df.deg_pct < df.deg_pct.cummin().shift(fill_value=float('inf'))]


def chart(output, budget=64):
    metrics, paired = tables(output)
    test = metrics[metrics.split=='test']
    data = pd.read_csv(output/'pareto.csv')
    per_k = pd.read_csv(output/'per_budget.csv')
    history = pd.read_csv(output/'epochs.csv')
    dist = pd.read_csv(output/'allocation.csv')
    labels = [f'{p}%' for p in RATES]
    with PdfPages(output/'comparison.pdf') as pdf:
        for split,title in SPLITS.items():
            grid = data[data.split==split]
            fig, axes = plt.subplots(1,2,figsize=(15,5.8),layout='constrained',sharey=True)
            for ax,model in zip(axes,MODELS):
                for ref,color,style in [('Fixed K','#444D58','--o'),('Oracle','#AA8100',':')]:
                    xy = grid[grid.variant==ref].sort_values('tflops')
                    ax.plot(xy.tflops,xy.deg_pct,style,color=color,label=ref,lw=1.7,markersize=4)
                for p in RATES:
                    group = grid[(grid.variant==model)&(grid.rate==p)]
                    if group.empty:
                        continue
                    line=frontier(group)
                    ax.plot(line.tflops,line.deg_pct,color=COLORS[p],marker='.',ms=4,label=f'{p}%',lw=1.75)
                    dot=group[group.source=='calibrated']
                    ax.scatter(dot.tflops,dot.deg_pct,s=80,c=COLORS[p],edgecolors='white',zorder=6)
                ax.set(title=NAMES[model], xlabel='Mean TFLOPs / QA (router + LLM prefill)')
                ax.grid(alpha=.22)
                ax.legend(fontsize=9,ncol=2)
            axes[0].set_ylabel('Mean degradation (%)')
            fig.suptitle(f'{title} · Large markers at calibrated mean K ≈ {budget}',fontsize=15,weight='bold')
            save(fig,output,'pareto_'+split,pdf)
        fig,axes = plt.subplots(2,3,figsize=(15,8),layout='constrained')
        indicators = [('mse','MSE ↓'),('global_r2','Global R² ↑'),('mae','MAE ↓'),
                      ('deg_pct','Mean degradation (%) ↓'),('cvar95_pct','CVaR95 (%) ↓'),
                      ('gain_pct','Gain vs. fixed K at equal cost (%) ↑')]
        for ax,(key,title) in zip(axes.flat,indicators):
            for model,col,marker in [('E0','#B45829','s'),('E1','#1756AF','o')]:
                g = test[test.variant==model].sort_values('rate')
                if key in ('deg_pct','cvar95_pct','gain_pct'):
                    g=g[g.reached]
                ax.plot(g.rate,g[key],color=col,marker=marker,lw=2,label=model)
            ax.grid(alpha=.2)
            ax.set(title=title,xticks=RATES,xticklabels=labels,xlabel='Fraction of training QA')
            ax.legend(fontsize=9)
        fig.suptitle(f'Internal test · prediction and allocation at target mean K = {budget}',weight='bold',fontsize=15)
        save(fig,output,'learning_curve',pdf)
        if len(paired) and (paired.model == paired.baseline).any():
            subset = paired.query("split=='test' and model==baseline")
            fig,axes=plt.subplots(1,2,figsize=(14,5.4),layout='constrained')
            for ax, key, label in zip(axes, ('mse','deg_pct'), ('MSE change', 'Mean degradation change (percentage points)')):
                ax.axhline(0,color='#444D58',lw=1)
                for shift,name,color in [(-.18,'E0','#B45829'),(.18,'E1','#1756AF')]:
                    change = subset[subset.model==name].set_index('rate')[key].reindex(RATES[:-1])
                    bars=ax.bar(np.arange(3)+shift,change,width=.34,color=color,label=name)
                    ax.bar_label(bars, labels=['' if pd.isna(v) else format(v,'+.5f' if key=='mse' else '+.3f')
                                               for v in change],fontsize=9,padding=4)
                ax.set(title=label,xticks=np.arange(3),xticklabels=labels[:-1],xlabel='Fraction of training QA')
                ax.margins(y=.24)
                ax.legend(fontsize=9)
                ax.grid(axis='y',alpha=.2)
            fig.suptitle('Internal test · change from the same router at 100% train (lower is better)',
                         weight='bold',fontsize=15)
            save(fig,output,'relative_to_full',pdf)
        fig,axes=plt.subplots(2,2,figsize=(14,8.5),layout='constrained')
        for row, (table, value, ylabel) in enumerate([(per_k,'r2','R² by K'),(dist,'pct','QA assigned to K (%)')]):
            for col, model in enumerate(MODELS):
                ax=axes[row,col]
                for pct in RATES:
                    group=table[(table.split=='test')&(table.variant==model)&(table.rate==pct)]
                    if group.empty:
                        continue
                    ax.plot(np.log2(group.k),group[value],color=COLORS[pct],lw=1.9,marker='o',ms=4,label=f'{pct}%')
                ax.set(title=NAMES[model],xlabel='K',ylabel=ylabel,xticks=np.log2(K_VALUES),xticklabels=K_VALUES)
                ax.grid(alpha=.2)
                ax.legend(fontsize=9,ncol=2)
        fig.suptitle('Internal test · prediction and selected budgets',fontsize=15,weight='bold')
        save(fig,output,'by_k',pdf)
        fig,axes=plt.subplots(2,2,figsize=(14,8.5),layout='constrained')
        for col, model in enumerate(MODELS):
            for row,key,label in [(0,'val_mse','Validation MSE'),(1,'train_loss','Train soft BCE')]:
                ax=axes[row,col]
                for pct in RATES:
                    group=history[(history.variant==model)&(history.rate==pct)]
                    if group.empty:
                        continue
                    ax.plot(group.step,group[key],marker='.',color=COLORS[pct],label=f'{pct}%')
                    if row==0:
                        best = group[group.step==group.epoch]
                        ax.scatter(best.step,best[key],s=72,color=COLORS[pct],edgecolors='white',zorder=5)
                ax.set(title=NAMES[model],xlabel='Epoch',ylabel=label)
                ax.legend(fontsize=9,ncol=2)
                ax.grid(alpha=.2)
        fig.suptitle('Training history · validation MSE selects checkpoints',weight='bold',fontsize=15)
        save(fig,output,'history',pdf)
    return metrics,paired
