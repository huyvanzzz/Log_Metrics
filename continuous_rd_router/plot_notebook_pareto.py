"""Notebook-style val/test Pareto, including retrospective K7 oracle."""
import argparse
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter
from plot_from_zip import load_predictions,recover_prompts,TARGETS
from rd_router import K7
from rd_router.policy import cost_matrix,calibrate,choose
from rd_router.metrics import tail

COLORS={'rd_e1':'#7955b8','rd_e2':'#018974','rd_e3':'#aa3666','rd_e5':'#d67b20','rd_e6':'#2964ae'}
LABELS={'rd_e1':'E1 · Independent','rd_e2':'E2 · Monotonic','rd_e3':'E3 · Log-Logistic',
        'rd_e5':'E5 · Independent + Utility','rd_e6':'E6 · Log-Logistic + Utility'}


def plot(table,output,*,x='mean_k',metric='deg_pct',name='pareto'):
    # Same structure as internvl_router_independent/report.py and CRB/report.py:
    # val/test panels, Fixed K, Oracle, colored model curves and a large K64 dot.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,
        'axes.spines.right':True,'axes.titleweight':'normal'})
    fig,axes=plt.subplots(1,2,figsize=(14,5.6),constrained_layout=True)
    for ax,split in zip(axes,('val','test')):
        panel=table[table.split==split]
        for experiment,label,style,color in [('fixed_k','Fixed K','--o','#343941'),
                ('oracle','Oracle (label-aware, K7)','-D','#d7a000')]+[
                (e,LABELS[e],'.-',COLORS[e]) for e in COLORS]:
            points=panel[panel.experiment==experiment].sort_values(x)
            ax.plot(points[x],points[metric],style,color=color,markersize=4,linewidth=1.65,label=label)
            if experiment in COLORS:
                point=points[points.target==64]
                ax.scatter(point[x],point[metric],s=80,color=color,edgecolors='white',linewidths=.8,zorder=6)
        ax.set_title(f'Internal {split} · large dots at target mean K = 64')
        if x=='mean_k':
            ax.set_xscale('log');ax.set_xticks(TARGETS);ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_xlabel('Actual mean VLM visual token budget')
            ax.minorticks_off()
        else:
            ax.set_xlabel('Mean TFLOPs (LLM prefill)')
        ax.set_ylabel('Mean degradation (%)' if metric=='deg_pct' else 'CVaR95 degradation (%)')
        ax.grid(alpha=.2);ax.legend(fontsize=8,loc='upper right')
    fig.suptitle('Continuous RD Router · targets K = 8, 32, 64, 128, 256, 512',fontsize=13)
    fig.supxlabel('Model λ: calibrated on validation, frozen on test. Oracle: hindsight labels, 7 budgets; not a deployable model.',fontsize=9)
    for ext in ('png','pdf','svg'):
        fig.savefig(output/f'{name}.{ext}',dpi=180)
    plt.close(fig)


def main(zip_path,output,seed=42):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    prefix=f'seed_{seed}'
    table=[]
    with zipfile.ZipFile(zip_path) as archive:
        packs={s:load_predictions(archive,prefix,'rd_e1',s) for s in ('val','test')}
        costs={s:cost_matrix(recover_prompts(archive,prefix,s,packs[s]['ids'])) for s in packs}
        selected=json.loads(archive.read(f'{prefix}/selection.json'))
        for experiment in COLORS:
            pred={s:load_predictions(archive,prefix,experiment,s) for s in packs}
            for split in packs:
                np.testing.assert_array_equal(pred[split]['ids'],packs[split]['ids'])
                np.testing.assert_array_equal(pred[split]['true_d'],packs[split]['true_d'])
            for target in TARGETS:
                cal=calibrate(pred['val']['pred_d'],costs['val'],target)
                for split in packs:
                    idx=choose(pred[split]['pred_d'],costs[split],cal['lam'])
                    rows=np.arange(len(idx));ks=np.asarray(K7)[idx]
                    table.append(dict(experiment=experiment,split=split,target=target,seed=seed,
                        mean_k=float(ks.mean()),mean_prefill_tflops=float(costs[split][rows,idx].mean()),
                        lam=cal['lam'],calibration_source='validation',validation_mean_k=cal['mean_k'],
                        gamma=selected['selected'][experiment]['gamma'],evaluation_source='measured_7',
                        **tail(packs[split]['true_d'][rows,idx])))
        for split,pack in packs.items():
            y=pack['true_d'];c=costs[split];rows=np.arange(len(y))
            for target in TARGETS:
                j=K7.index(target)
                table.append(dict(experiment='fixed_k',split=split,target=target,seed=seed,
                    mean_k=target,mean_prefill_tflops=float(c[:,j].mean()),
                    calibration_source='none',evaluation_source='measured_7',**tail(y[:,j])))
                # This is a label-aware Lagrangian allocation reference, matching
                # the existing notebooks. It is not a certified integer optimum.
                cal=calibrate(y,c,target)
                idx=choose(y,c,cal['lam'])
                table.append(dict(experiment='oracle',split=split,target=target,seed=seed,
                    mean_k=float(np.asarray(K7)[idx].mean()),mean_prefill_tflops=float(c[rows,idx].mean()),
                    lam=cal['lam'],calibration_source=f'{split}_labels_retrospective',
                    evaluation_source='measured_7',**tail(y[rows,idx])))
    frame=pd.DataFrame(table)
    frame.to_csv(output/'pareto_notebook_points.csv',index=False)
    plot(frame,output)
    plot(frame,output,x='mean_prefill_tflops',name='pareto_compute')
    plot(frame,output,metric='cvar95_pct',name='pareto_cvar95')
    (output/'oracle_protocol.json').write_text(json.dumps(dict(
        oracle='Label-aware K7 Lagrangian allocation, calibrated per split to largest sampled plateau <= target',
        candidate_budgets=list(K7),targets=list(TARGETS),seed=seed,
        not_claimed='Certified exact integer constrained optimum or dense-budget oracle',
        model_protocol='Selected checkpoints unchanged; calibrate validation prediction/cost only; freeze lambda on test',
        compute_axis='LLM prefill only; exact per-QA question token lengths/router FLOPs are absent from the ZIP',
        style_sources=['internvl_router_independent/report.py','internvl_router_crb/report.py']),indent=2)+'\n',encoding='utf8')
    print(frame[frame.experiment=='oracle'][['split','target','mean_k','deg_pct','cvar95_pct']].to_string(index=False))
    print('Saved',output/'pareto.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('zip');p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=42)
    args=p.parse_args();main(args.zip,args.output,args.seed)
