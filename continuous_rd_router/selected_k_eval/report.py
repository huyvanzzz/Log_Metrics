"""Aggregate measured selected-K NLL and produce a common internal-test Pareto."""
from pathlib import Path
import numpy as np
import pandas as pd
from internvl_benchmark.store import read_json,atomic_json,identity,digest
from rd_router import K7
from rd_router.policy import cost_matrix,calibrate,choose
from rd_router.metrics import tail
from . import EXPERIMENTS
from .plan import validate_plan
from .runtime import batch_jobs

COLORS={'rd_e1':'#7955b8','rd_e2':'#018974','rd_e3':'#aa3666','rd_e4':'#c35c8c',
        'rd_e5':'#d67b20','rd_e6':'#2964ae','rd_e7':'#00a6bf'}
LABELS={'rd_e1':'E1 · Independent','rd_e2':'E2 · Monotonic','rd_e3':'E3 · Log-Logistic',
        'rd_e4':'E4 · Log-Logistic, dense','rd_e5':'E5 · Independent + Utility',
        'rd_e6':'E6 · Log-Logistic + Utility','rd_e7':'E7 · Log-Logistic + Utility, dense'}


def read_measurements(output,plan):
    output=Path(output);spec=read_json(output/'execution_spec.json')
    if spec['fingerprint']!=plan['fingerprint']:raise ValueError('Execution fingerprint differs')
    result={};seconds=0.
    for rank,part in enumerate(spec['partitions']):
        folder=output/f'gpu_{rank}'
        complete=read_json(folder/'complete.json');preflight=read_json(folder/'preflight.json')
        if complete['fingerprint']!=plan['fingerprint'] or complete['jobs']!=len(part) or not preflight['passed'] or preflight['fingerprint']!=plan['fingerprint']:
            raise ValueError('Incomplete or failed worker/preflight')
        batches=batch_jobs(part,spec['batch_size'])
        for b,expected in enumerate(batches):
            payload=read_json(folder/'batches'/f'{b:06d}.json')
            values=payload['nll']
            if payload['fingerprint']!=plan['fingerprint'] or payload['jobs']!=expected or payload['payload_sha']!=identity(values) or len(values)!=len(expected):
                raise ValueError('Measurement journal mismatch')
            for job,value in zip(expected,values):
                key=tuple(job)
                if key in result or not np.isfinite(value) or value<0:raise ValueError('Duplicate/invalid measured NLL')
                result[key]=float(value)
            seconds+=payload['seconds']
    if set(result)!=set(map(tuple,read_json(output/'jobs.json'))):raise ValueError('Some required (QA,K) pairs were not measured')
    return result,seconds


def degradation(nll,ref):
    return -np.expm1(-np.maximum(np.asarray(nll)-np.asarray(ref),0.))


def measured_lookup(ks,nll7,measured):
    nll=[];source=[]
    for row,k in enumerate(ks):
        k=int(k)
        if k in K7:
            nll.append(nll7[row,K7.index(k)]);source.append('measured_7_reused')
        else:
            key=(row,k)
            if key not in measured:raise ValueError(f'No teacher-forced label at QA={row},K={k}')
            nll.append(measured[key]);source.append('measured_selected_k')
    return np.asarray(nll),source


def plot_pareto(frame,output,metric='deg_pct',filename='pareto'):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import ScalarFormatter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True})
    fig,axes=plt.subplots(1,2,figsize=(15,5.8),constrained_layout=True)
    for ax,x in zip(axes,('mean_k','mean_prefill_tflops')):
        for experiment,label,style,color in [('fixed_k','Fixed K','--o','#343941'),
            ('oracle','Oracle (label-aware, K7)','-D','#d7a000')]+[
            (e,LABELS[e],'--o' if e in ('rd_e4','rd_e7') else '.-',COLORS[e]) for e in EXPERIMENTS]:
            points=frame[frame.experiment==experiment].sort_values(x)
            ax.plot(points[x],points[metric],style,color=color,markersize=4,linewidth=1.65,label=label)
            if experiment in COLORS:
                point=points[points.target==64]
                ax.scatter(point[x],point[metric],s=70,color=color,edgecolors='white',linewidths=.7,zorder=6)
        ax.grid(alpha=.2)
        ax.set_title('Internal test · 3,413 QA · large dots at target K = 64')
        ax.set_ylabel('Mean degradation (%)' if metric=='deg_pct' else 'CVaR95 degradation (%)')
        if x=='mean_k':
            ax.set_xscale('log');ax.set_xticks(sorted(frame.target.unique()));ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.tick_params(axis='x',rotation=45);ax.minorticks_off();ax.set_xlabel('Actual mean VLM visual token budget')
        else:ax.set_xlabel('Mean TFLOPs (LLM prefill)')
        ax.legend(fontsize=8,loc='upper right')
    fig.suptitle('Continuous RD Router · measured selected-K teacher-forcing · seed '+str(int(frame.seed.iloc[0])),fontsize=13)
    reference='New baseline generated IDs; every NLL remeasured.' if 'reference_protocol' in frame and (frame.reference_protocol=='fresh_references_all_nll_remeasured').all() else 'Shared original baseline-generated tokens.'
    fig.supxlabel('Model λ frozen from validation. '+reference+' Oracle: retrospective K7, not dense/global optimum.',fontsize=9)
    for ext in ('png','pdf','svg'):fig.savefig(output/f'{filename}.{ext}',dpi=180)
    plt.close(fig)


def finalize(output):
    output=Path(output);plan=validate_plan(output)
    execution=read_json(output/'execution_spec.json') if (output/'execution_spec.json').exists() else {}
    fresh=execution.get('reference_mode')=='regenerate_internal'
    if fresh:
        from .fresh import read_measurements as read_fresh
        measured,seconds,fresh_ref,fresh_nll7=read_fresh(output,plan)
    else:measured,seconds=read_measurements(output,plan)
    with np.load(output/'labels.npz') as labels:
        ref=labels['nll_ref'];nll7=labels['nll7'];prompt=labels['prompt_length'];ids=labels['ids']
    if fresh:
        ref,nll7=fresh_ref,fresh_nll7
        np.savez_compressed(output/'labels_fresh.npz',ids=ids,nll_ref=ref,nll7=nll7,prompt_length=prompt,
                            reference_protocol='fresh_references_all_nll_remeasured')
    with np.load(output/'allocations.npz') as a:allocations={k:a[k] for k in a.files}
    with np.load(output/'predicted_degradation.npz') as a:predictions={k:a[k] for k in a.files}
    cals=read_json(output/'calibration.json');rows=np.arange(len(ref));summary=[]
    long=[]
    def add(experiment,target,ks,cal=None,pred=None):
        values,sources=measured_lookup(ks,nll7,measured)
        fresh_k7=sum(s=='measured_7_reused' for s in sources)
        if fresh:sources=['measured_fresh_k7' if s=='measured_7_reused' else 'measured_fresh_selected_k' for s in sources]
        truth=degradation(values,ref)
        from internvl_router.flops import llm_prefill_flops,physical_tokens
        costs=llm_prefill_flops(physical_tokens(prompt,ks))/1e12
        item=dict(experiment=experiment,split='internal_test',qa_count=len(ref),seed=plan['seed'],target=target,
            mean_k=float(np.mean(ks)),deviation=float(np.mean(ks)-target),mean_prefill_tflops=float(costs.mean()),
            evaluation_source='measured_fresh_reference' if fresh else ('measured_selected_k' if 'measured_selected_k' in sources else 'measured_7'),
            measured_new_count=len(sources) if fresh else sources.count('measured_selected_k'),
            reused_7_count=0 if fresh else sources.count('measured_7_reused'),shared_fresh_k7_count=fresh_k7 if fresh else 0,
            reference_protocol='fresh_references_all_nll_remeasured' if fresh else 'original_references',
            lam=cal['lam'] if cal else None,calibration_source=cal['source'] if cal else 'none',
            **tail(truth))
        if cal and cal['source']=='validation':item['validation_mean_k']=cal['mean_k']
        summary.append(item)
        for i,k in enumerate(ks):
            long.append(dict(qa_id=ids[i],experiment=experiment,target=target,selected_k=int(k),
                nll_ref=float(ref[i]),nll_selected=float(values[i]),true_degradation=float(truth[i]),
                predicted_degradation=float(pred[i]) if pred is not None else None,
                evaluation_source=sources[i],cost_tflops=float(costs[i])))
    for experiment in EXPERIMENTS:
        for t,target in enumerate(plan['targets']):
            add(experiment,target,allocations[experiment][t],cals[experiment][t],predictions[experiment][t])
    y=degradation(nll7,ref[:,None]);c=cost_matrix(prompt)
    for target in plan['targets']:
        add('fixed_k',target,np.full(len(ref),target))
        oracle=calibrate(y,c,target)
        idx=choose(y,c,oracle['lam'])
        add('oracle',target,np.asarray(K7)[idx],dict(oracle,source='internal_test_labels_retrospective'))
    frame=pd.DataFrame(summary);frame.to_csv(output/'summary.csv',index=False)
    pd.DataFrame(long).to_csv(output/'allocation.csv',index=False)
    pd.DataFrame([dict(qa_index=i,qa_id=ids[i],selected_k=k,nll=value,evaluation_source='measured_selected_k')
                  for (i,k),value in sorted(measured.items())]).to_csv(output/'measurements.csv',index=False)
    plot_pareto(frame,output)
    plot_pareto(frame,output,metric='cvar95_pct',filename='pareto_cvar95')
    atomic_json(output/'evaluation_complete.json',dict(fingerprint=plan['fingerprint'],qa_count=len(ref),
        measured_unique_jobs=len(measured),gpu_compute_seconds_sum=seconds,targets=plan['targets'],
        training=False,official=False,baseline_generations=len(ref) if fresh else 0,
        quality='fresh baseline references; every NLL remeasured' if fresh else 'measured original K7 labels and selected-K teacher forcing; no interpolated truth',
        oracle='Retrospective K7 Lagrangian reference; not a certified global integer or dense oracle',
        refs_sha=digest(output/'full_answers'/'predictions.jsonl') if fresh else plan['policy']['references_sha256']))
    print(frame[['experiment','target','mean_k','deg_pct','cvar95_pct']].to_string(index=False))
    return frame
