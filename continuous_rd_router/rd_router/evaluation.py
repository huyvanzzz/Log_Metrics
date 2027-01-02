"""Validation selection precedes test evaluation. E4/E7 reuse exact checkpoint bytes."""
import csv
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, digest, identity, read_json
from . import EXPERIMENTS, K7, TRAIN_TYPES
from .model import predict_curve,decode
from .training import load_model, predict_raw
from .utility import fit_scales
from .policy import cost_matrix, calibrate, choose, grid
from .metrics import prediction_metrics, allocation_metrics, tail


def select_runs(runs, destination):
    """Reads saved validation-only training receipts, never a test result."""
    candidates={name:[] for name in TRAIN_TYPES}
    for folder in map(Path,runs):
        done=read_json(folder/'training_complete.json')
        meta=read_json(folder/'config_resolved.json')
        if not done['complete'] or done['fingerprint']!=meta['fingerprint']:
            raise ValueError('Run incomplete or identity mismatch')
        path=folder/'checkpoints/best.pt'
        if digest(path)!=done['checkpoint_sha']:
            raise ValueError('Checkpoint checksum mismatch')
        candidates[meta['experiment']].append((done['best']['score'],folder,meta))
    if any(not value for value in candidates.values()):
        raise ValueError('Need five checkpoint types including E5')
    metas=[item[2] for values in candidates.values() for item in values]
    for key in ('data_fingerprint','selection','recipe','smoke'):
        if any(m[key]!=metas[0][key] for m in metas):
            raise ValueError('Mixed training protocols/seeds: '+key)
    # Same gamma sweep budget for E5 and E6, including a common-gamma diagnostic.
    if sorted(x[2]['gamma'] for x in candidates['rd_e5'])!=sorted(x[2]['gamma'] for x in candidates['rd_e6']):
        raise ValueError('E5/E6 require equal validation gamma sweep budgets')
    selected={}
    for name,values in candidates.items():
        _,folder,meta=min(values,key=lambda x:(x[0],str(x[1])))
        selected[name]=dict(folder=str(folder.resolve()),checkpoint_sha=digest(folder/'checkpoints/best.pt'),
            gamma=meta['gamma'],validation_score=read_json(folder/'training_complete.json')['best']['score'])
    receipt=dict(source='validation',selected=selected,data_fingerprint=metas[0]['data_fingerprint'],
                 selection=metas[0]['selection'],seed=metas[0]['recipe']['seed'],smoke=metas[0]['smoke'])
    atomic_json(destination,receipt)
    return receipt


def evaluate(data, selection_path, output, targets=(64,76,153), *, include_c1=True, cost_matched=True):
    receipt=read_json(selection_path)
    if receipt['source']!='validation' or receipt['data_fingerprint']!=data.fingerprint:
        raise ValueError('Selection not bound to validation and dataset')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    tr,val,test=data.rows
    cost7=cost_matrix(data.a['prompt_length'])
    stats=fit_scales(data.target[tr],cost7[tr])
    cached={}
    for checkpoint,item in receipt['selected'].items():
        path=Path(item['folder'])/'checkpoints/best.pt'
        if digest(path)!=item['checkpoint_sha']:
            raise ValueError('Selected checkpoint changed')
        model,meta=load_model(path,data.device)
        if meta is None or meta['data_fingerprint']!=data.fingerprint or meta['experiment']!=checkpoint:
            raise ValueError('Unverified legacy/foreign checkpoint cannot enter core evaluation')
        cached[checkpoint]=(meta,{name:predict_raw(model,data,rows) for name,rows in [('val',val),('test',test)]})
        del model
    summaries=[]
    cost_targets={}
    p_e1=predict_curve(cached['rd_e1'][1]['val'],'independent_7')
    for target in targets:
        cost_targets[target]=calibrate(p_e1,cost7[val],target)['mean_cost']
    for experiment,(head,_,checkpoint,policy) in EXPERIMENTS.items():
        if experiment=='rd_c1' and not include_c1:
            continue
        folder=output/experiment;folder.mkdir(exist_ok=True)
        meta,raw=cached[checkpoint]
        k=grid(policy)
        item=receipt['selected'][checkpoint]
        prediction={}
        for split,rows in [('val',val),('test',test)]:
            p7=predict_curve(raw[split],head)
            import torch
            z7=decode(torch.from_numpy(raw[split]),head).numpy()
            prediction[split]=prediction_metrics(p7,data.target[rows],cost7[rows],stats,z7)
            if head=='log_logistic_2p':
                import torch
                beta=torch.nn.functional.softplus(torch.from_numpy(raw[split][:,1])).numpy()
                prediction[split]['beta_percentiles']=np.percentile(beta,[0,5,50,95,100]).tolist()
            np.savez_compressed(folder/f'predictions_7_{split}.npz',ids=data.ids[rows],raw=raw[split],
                pred_d=p7,true_d=data.target[rows],checkpoint_sha=item['checkpoint_sha'],head_type=head,
                data_fingerprint=data.fingerprint)
        atomic_json(folder/'prediction_metrics.json',prediction)
        calibrations=[]
        for target in targets:
            vp=predict_curve(raw['val'],head,k,interpolation=policy=='log_k_linear')
            vc=cost_matrix(data.a['prompt_length'][val],k)
            modes=['mean_k','mean_prefill_tflops'] if cost_matched else ['mean_k']
            for mode in modes:
                desired=target if mode=='mean_k' else cost_targets[target]
                cal=calibrate(vp,vc,desired,k,mode=mode)
                cal.update(checkpoint_sha=item['checkpoint_sha'],experiment=experiment,candidate_grid=k.tolist(),
                    nominal_k_target=target,validation_ids_sha=identity(data.ids[val].tolist()),
                    selection_sha=digest(selection_path),data_fingerprint=data.fingerprint,cost_unit='tflops',
                    seed=meta['recipe']['seed'],ranking='unchanged_layer17_stable_global_prefix')
                calibrations.append(cal)
                for split,rows in [('val',val),('test',test)]:
                    p=vp if split=='val' else predict_curve(raw[split],head,k,interpolation=policy=='log_k_linear')
                    c=vc if split=='val' else cost_matrix(data.a['prompt_length'][rows],k)
                    idx=choose(p,c,cal['lam'],k)
                    result=allocation_metrics(p,data.target[rows],c,k,idx,cal['lam'])
                    result.update(experiment=experiment,checkpoint=checkpoint,checkpoint_sha=item['checkpoint_sha'],
                        seed=meta['recipe']['seed'],gamma=meta['gamma'],split=split,target=target,mode=mode,
                        validation_mean_k=cal['mean_k'],validation_mean_cost=cal['mean_cost'],lam=cal['lam'],
                        deviation=result['mean_k']-target,smoke=meta['smoke'])
                    summaries.append(result)
                    name=f'allocation_{split}_k{target}_{mode}.csv'
                    with (folder/name).open('w',newline='',encoding='utf8') as stream:
                        fields=['qa_id','selected_k','predicted_degradation','true_degradation','evaluation_source','cost_tflops']
                        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
                        for i,j in enumerate(idx):
                            writer.writerow(dict(qa_id=data.ids[rows[i]],selected_k=int(k[j]),predicted_degradation=float(p[i,j]),
                                true_degradation=float(data.target[rows[i],j]) if policy=='discrete_7' else None,
                                evaluation_source=result['evaluation_source'],cost_tflops=float(c[i,j])))
        atomic_json(folder/'calibration.json',dict(points=calibrations))
    # Measured fixed-K and retrospective Lagrangian oracle references only.
    refs={}
    for split,rows in [('val',val),('test',test)]:
        refs[split]={'fixed':{str(k):tail(data.target[rows,j]) for j,k in enumerate(K7)},'oracle':[]}
        for target in targets:
            cal=calibrate(data.target[rows],cost7[rows],target)
            idx=choose(data.target[rows],cost7[rows],cal['lam'])
            refs[split]['oracle'].append(dict(target=target,mean_k=cal['mean_k'],retrospective=True,
                **tail(data.target[rows][np.arange(len(rows)),idx])))
    atomic_json(output/'references.json',refs)
    atomic_json(output/'summary.json',summaries)
    scalar=[{k:v for k,v in row.items() if not isinstance(v,dict)} for row in summaries]
    fields=sorted({k for row in scalar for k in row})
    with (output/'summary.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(scalar)
    return summaries
