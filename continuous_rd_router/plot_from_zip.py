"""Recalibrate requested Pareto targets from cached predictions, without retraining.

Prompt lengths are recovered exactly from saved selected-K TFLOP receipts and
validated by a cost round trip. No intermediate ground-truth labels are created.
"""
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
from bootstrap import activate
activate()
from internvl_router.flops import llm_prefill_flops
from rd_router import K7,EXPERIMENTS
from rd_router.policy import grid,cost_matrix,calibrate,choose
from rd_router.model import predict_curve
from rd_router.metrics import tail

TARGETS=(8,32,64,128,256,512)
COLORS={'rd_e1':'#2563eb','rd_e2':'#d97706','rd_e3':'#16a34a','rd_e4':'#0d9488',
        'rd_e5':'#dc2626','rd_e6':'#9333ea','rd_e7':'#db2777','rd_c1':'#64748b'}
LABELS={'rd_e1':'E1 · Independent','rd_e2':'E2 · Monotonic','rd_e3':'E3 · Log-Logistic',
        'rd_e4':'E4 · Log-Logistic, dense','rd_e5':'E5 · Independent + utility',
        'rd_e6':'E6 · Log-Logistic + utility','rd_e7':'E7 · Log-Logistic + utility, dense',
        'rd_c1':'C1 · E1 interpolation, dense'}


def load_predictions(z,prefix,experiment,split):
    with np.load(io.BytesIO(z.read(f'{prefix}/offline/{experiment}/predictions_7_{split}.npz'))) as a:
        return {key:a[key] for key in a.files}


def recover_prompts(z,prefix,split,ids):
    rows=pd.read_csv(io.BytesIO(z.read(f'{prefix}/offline/rd_e1/allocation_{split}_k64_mean_k.csv')))
    if rows.qa_id.duplicated().any() or set(rows.qa_id)!=set(ids):
        raise ValueError('QA IDs differ between predictions and cost receipts')
    rows=rows.set_index('qa_id').loc[ids]
    f0=float(llm_prefill_flops(0))
    f1=float(llm_prefill_flops(1))
    f2=float(llm_prefill_flops(2))
    a=(f2-2*f1+f0)/2
    b=f1-f0-a
    value=rows.cost_tflops.to_numpy()*1e12-f0
    n=2*value/(b+np.sqrt(b*b+4*a*value))
    if np.max(np.abs(n-n.round()))>1e-6:
        raise ValueError('Cannot recover exact physical token counts from receipts')
    prompt=n.round().astype('int64')+1536-rows.selected_k.to_numpy()
    rebuilt=llm_prefill_flops(prompt-1536+rows.selected_k.to_numpy())/1e12
    np.testing.assert_allclose(rebuilt,rows.cost_tflops.to_numpy(),rtol=0,atol=1e-12)
    return prompt.astype('int64')


def draw(table,output,seed):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
        'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white'})
    measured=table[table.evaluation_source=='measured_7']
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for row,metric in enumerate(('deg_pct','cvar95_pct')):
        for col,x in enumerate(('mean_k','mean_prefill_tflops')):
            ax=axes[row,col]
            for experiment,values in measured.groupby('experiment',sort=False):
                values=values.sort_values(x)
                if experiment=='fixed_k':
                    ax.plot(values[x],values[metric],color='#111827',ls='--',marker='s',ms=5,
                            lw=1.7,label='Fixed K · same budget for all QA',zorder=2)
                else:
                    ax.plot(values[x],values[metric],color=COLORS[experiment],marker='o',ms=5,
                            lw=1.9,label=LABELS[experiment],zorder=3)
            ax.grid(alpha=.18)
            ax.set_ylabel('Mean degradation (%) ↓' if row==0 else 'CVaR95 degradation (%) ↓')
            ax.set_xlabel('Realized test mean visual tokens K' if col==0 else 'Realized test mean prefill TFLOPs')
            if col==0:
                ax.set_xticks(TARGETS);ax.tick_params(axis='x',labelsize=10)
            ax.set_title(('Mean quality' if row==0 else 'Tail risk')+' vs '+('tokens' if col==0 else 'compute'),loc='left')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.045),ncol=3,frameon=False,fontsize=10)
    fig.suptitle(f'Continuous RD Router · measured test Pareto · seed {seed}',fontsize=18,fontweight='bold',y=.985)
    fig.text(.5,.94,'Validation targets: 8, 32, 64, 128, 256, 512 · frozen validation λ · lower is better',ha='center',color='#475569')
    fig.text(.5,.014,'Markers use actual test budgets; target ≠ realized budget. E4/E7/C1 have no measured dense-K quality in this ZIP.',ha='center',fontsize=10,color='#475569')
    fig.tight_layout(rect=(0,.13,1,.925))
    for ext in ('png','pdf','svg'):
        fig.savefig(output/f'pareto_measured_seed{seed}.{ext}',dpi=190)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,5.6))
    for experiment in ('rd_e3','rd_e4','rd_e6','rd_e7','rd_c1'):
        values=table[table.experiment==experiment]
        for ax,x in zip(axes,('mean_k','mean_prefill_tflops')):
            values=values.sort_values(x)
            ax.plot(values[x],values.predicted_deg_pct,color=COLORS[experiment],marker='o',
                    ls='--' if experiment in ('rd_e4','rd_e7','rd_c1') else '-',label=LABELS[experiment])
    for i,ax in enumerate(axes):
        ax.grid(alpha=.18);ax.set_ylabel('Model-predicted degradation (%) ↓')
        ax.set_xlabel('Realized test mean K' if i==0 else 'Realized test mean prefill TFLOPs')
        if i==0:ax.set_xticks(TARGETS)
    fig.suptitle('Dense allocation diagnostic · PREDICTIONS ONLY',fontweight='bold',fontsize=16)
    fig.text(.5,.9,'E4 / E7 / C1 quality is not measured; this figure does not establish dense-policy gains.',ha='center',color='#b45309')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,0),fontsize=10)
    fig.tight_layout(rect=(0,.16,1,.88))
    fig.savefig(output/f'pareto_dense_predicted_only_seed{seed}.png',dpi=180)
    plt.close(fig)


def main(zip_path,output,seed=42):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    prefix=f'seed_{seed}'
    results=[]
    with zipfile.ZipFile(zip_path) as z:
        datasets={split:load_predictions(z,prefix,'rd_e1',split) for split in ('val','test')}
        prompts={split:recover_prompts(z,prefix,split,datasets[split]['ids']) for split in datasets}
        selected=json.loads(z.read(f'{prefix}/selection.json'))
        old=pd.read_csv(io.BytesIO(z.read('summary_all_seeds.csv')))
        old=old[(old.seed==seed)&(old.split=='test')&(old['mode']=='mean_k')&(old.target==64)]
        for experiment,(head,_,checkpoint,policy) in EXPERIMENTS.items():
            bundles={s:load_predictions(z,prefix,experiment,s) for s in datasets}
            for split,bundle in bundles.items():
                np.testing.assert_array_equal(bundle['ids'],datasets[split]['ids'])
                np.testing.assert_array_equal(bundle['true_d'],datasets[split]['true_d'])
                if str(bundle['checkpoint_sha'])!=selected['selected'][checkpoint]['checkpoint_sha']:
                    raise ValueError('Checkpoint identity mismatch')
            k=grid(policy)
            cost={s:cost_matrix(prompts[s],k) for s in datasets}
            pred={s:predict_curve(bundles[s]['raw'],head,k,interpolation=policy=='log_k_linear') for s in datasets}
            for target in TARGETS:
                cal=calibrate(pred['val'],cost['val'],target,k)
                idx=choose(pred['test'],cost['test'],cal['lam'],k)
                ks=k[idx];row=np.arange(len(ks))
                result=dict(experiment=experiment,seed=seed,target=target,lam=cal['lam'],
                    validation_mean_k=cal['mean_k'],mean_k=float(ks.mean()),
                    mean_prefill_tflops=float(cost['test'][row,idx].mean()),
                    predicted_deg_pct=float(100*pred['test'][row,idx].mean()),
                    off_grid_fraction=float((~np.isin(ks,K7)).mean()),
                    gamma=selected['selected'][checkpoint]['gamma'],checkpoint_sha=str(bundles['test']['checkpoint_sha']),
                    evaluation_source='measured_7' if policy=='discrete_7' else 'prediction_only')
                if policy=='discrete_7':
                    result.update(tail(bundles['test']['true_d'][row,idx]))
                else:
                    result.update(deg_pct=None,cvar95_pct=None)
                # The original 64-budget report must reproduce before extending the grid.
                if target==64:
                    previous=old[old.experiment==experiment].iloc[0]
                    np.testing.assert_allclose(result['mean_k'],previous.mean_k,rtol=0,atol=1e-8)
                    if policy=='discrete_7':
                        np.testing.assert_allclose(result['deg_pct'],previous.deg_pct,rtol=0,atol=2e-6)
                results.append(result)
        for k in TARGETS:
            col=K7.index(k)
            results.append(dict(experiment='fixed_k',seed=seed,target=k,mean_k=k,
                mean_prefill_tflops=float(cost_matrix(prompts['test'],[k]).mean()),
                evaluation_source='measured_7',**tail(datasets['test']['true_d'][:,col])))
    table=pd.DataFrame(results)
    table.to_csv(output/'pareto_points.csv',index=False)
    draw(table,output,seed)
    receipt=dict(input_zip=str(Path(zip_path).resolve()),seed=seed,targets=TARGETS,
        calibration='validation predictions/costs only; lambda frozen on test',
        prompt_reconstruction='Exact integer physical-token inversion of saved analytic TFLOPs; round-trip atol1e-12',
        verified='Reproduced original test mean K and measured degradation at target64',
        dense_quality='Unavailable: no new measured intermediate-K labels fabricated')
    (output/'provenance.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(table[['experiment','target','mean_k','deg_pct','cvar95_pct']].to_string(index=False))
    print('Saved:',output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('zip');p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=42)
    args=p.parse_args();main(args.zip,args.output,args.seed)
