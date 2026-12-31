"""Optional exact-recipe E4_pool96 reuse, followed by train-only attention calibration."""
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np
from .math import calibrate


def matches(job,expected):
    cfg=job.get('config',{});target=expected['config']
    compatible=((cfg.get('compression')=='E4_pool96' or cfg.get('family')=='E0')
        and not cfg.get('text_only',False) and cfg.get('alpha',0)==0 and cfg.get('beta',0)==0
        and cfg.get('text_dropout',0)==0)
    return (compatible and job.get('mode')=='E1' and job.get('seed')==expected['seed']
        and job.get('spec',{}).get('method')=='T0' and job['spec'].get('loss')=='mse'
        and all(cfg.get(k)==target[k] for k in ('epochs','batch_size','lr','weight_decay','gamma','budget')))


def import_e0(source,work,output,job,root='/kaggle/input'):
    import torch
    from internvl_benchmark.store import read_json,atomic_json,digest
    from internvl_router_supervision.experiment import save_state
    from .runtime import complete_report
    work=Path(work);output=Path(output);folder=output/job['id']
    if (folder/'complete.json').exists(): return True
    if (folder/'latest.pt').exists(): return False  # resume this E0 rather than overwrite its lineage
    if not source: return False
    base=Path(root) if source=='auto' else Path(source)
    if base.is_file() and base.suffix=='.pt': base=base.parent
    paths=[base] if base.is_file() else list(base.rglob('job.json'))+list(base.rglob('*.zip'))
    candidates=[]
    for path in paths:
        if path.suffix=='.zip':
            with zipfile.ZipFile(path) as archive:
                entries=set(archive.namelist())
                for name in entries:
                    if name.endswith('/job.json') and matches(json.loads(archive.read(name)),job):
                        prefix=name.rsplit('/',1)[0]
                        if prefix+'/best.pt' in entries: candidates.append((path,prefix))
        elif (path.parent/'best.pt').exists() and matches(read_json(path),job):
            candidates.append((path.parent,None))
    if len(candidates)>1:
        raise ValueError(f'Multiple compatible E0 checkpoints; set E0_INPUT explicitly: {candidates}')
    if not candidates:
        if source!='auto': raise ValueError('No compatible pooling-96 MSE baseline at E0_INPUT')
        return False
    folder.mkdir(parents=True,exist_ok=True)
    path,prefix=candidates[0]
    checkpoint=folder/'source_best.pt'
    if prefix is None:
        shutil.copyfile(path/'best.pt',checkpoint)
    else:
        with zipfile.ZipFile(path) as archive:
            with archive.open(prefix+'/best.pt') as src,checkpoint.open('wb') as dst:
                shutil.copyfileobj(src,dst)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if not matches(state['identity']['job'],job): raise ValueError('Source checkpoint job differs')
    recorded=state['identity']['dataset'];dataset=read_json(work/'supervision_identity.json')
    for key in ('nll','pool','split_sha'):
        if recorded[key]!=dataset[key]: raise ValueError('Baseline dataset differs: '+key)
    for name in ('embedding.npy','vocab.npy','pooled.npy'):
        if recorded['files'][name]!=dataset['files'][name]: raise ValueError('Baseline frozen features differ: '+name)
    atomic_json(folder/'job.json',job)
    identity=dict(job=job,dataset=dataset,teacher=digest(work/'importance96.npz'))
    save_state(folder/'best.pt',dict(model=state['model'],epoch=state['epoch'],identity=identity))
    atomic_json(folder/'import.json',dict(source=str(path),prefix=prefix,sha256=digest(checkpoint),
        original_job=state['identity']['job'],note='weights reused; metrics recomputed by the instrumented E0'))
    atomic_json(folder/'history.json',[])
    complete_report(work,output,job)
    return True


def calibrate_e0(work,output,e0job,min_count=128):
    import torch
    from internvl_benchmark.store import read_json,atomic_json,digest
    from .data import Inputs
    from .runtime import load,predict
    work=Path(work);output=Path(output);folder=output/e0job['id']
    identity=dict(baseline_sha=digest(folder/'best.pt'),dataset=read_json(work/'supervision_identity.json'),
                  percentile=75.,min_count=min_count)
    path=output/'mass_calibration.json'
    if path.exists():
        result=read_json(path)
        if result['identity']!=identity: raise ValueError('Baseline or mass calibration recipe changed')
        return result
    model,_=load(folder,identity['dataset'])
    data=Inputs(work,'cuda:0');rows=np.flatnonzero(data.a['split']==0)
    _,raw,ratio=predict(model,data,rows,capture=True)
    lengths=np.diff(data.a['q_offsets'])[rows]
    result=calibrate(lengths,ratio,min_count=min_count)
    result.update(identity=identity,train_rows=len(rows),raw_mean=raw.mean(0).tolist(),
                  normalized_mean=ratio.mean(0).tolist())
    atomic_json(path,result)
    np.savez_compressed(output/'e0_train_attention.npz',rows=rows,lengths=lengths,raw_mass=raw,normalized_mass=ratio)
    del model,data
    torch.cuda.empty_cache()
    return result
