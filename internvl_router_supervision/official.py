"""T2a E1 checkpoint import, official routing, and pinned DriveVQA scoring."""
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np


def matches_job(job, method, loss):
    return (job.get('mode')=='E1' and job.get('spec',{}).get('method')==method
            and job['spec'].get('loss','soft_bce')==loss)


def find_checkpoint(method, loss, root='/kaggle/input'):
    """Find exact method/loss metadata; never mistake E0 or T2a for the original E1."""
    root=Path(root)
    found=[]
    for p in root.rglob('job.json'):
        try:
            job=json.loads(p.read_text(encoding='utf8'))
            if matches_job(job,method,loss):
                found.append(p.parent)
        except (KeyError,ValueError,TypeError):
            continue
    for p in root.rglob('supervision_layer17.zip'):
        with zipfile.ZipFile(p) as archive:
            count=sum(matches_job(json.loads(archive.read(n)),method,loss)
                      for n in archive.namelist() if n.endswith('/job.json'))
        if count==1:
            found.append(p)
        elif count>1:
            raise ValueError(f'Multiple {method} {loss} checkpoints in {p}; select a model folder')
    if len(found)>1:
        raise ValueError(f'Multiple {method} {loss} candidates; set an explicit path: {found}')
    return str(found[0]) if found else ''


def import_router(source, destination, loss='soft_bce', method='T2a'):
    """Copy only the selected checkpoint and its JSON metadata, never extract a ZIP tree."""
    source,destination=Path(source),Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    if source.is_file() and source.suffix=='.zip':
        with zipfile.ZipFile(source) as archive:
            candidates=[]
            for name in archive.namelist():
                if name.endswith('/job.json'):
                    job=json.loads(archive.read(name))
                    if matches_job(job,method,loss):
                        candidates.append((name.rsplit('/',1)[0],job))
            if len(candidates)!=1:
                raise ValueError(f'Expected one {loss} {method} E1 checkpoint, found {len(candidates)}')
            prefix,job=candidates[0]
            for name in ('best.pt','job.json','target_stats.json','history.json'):
                (destination/name).write_bytes(archive.read(prefix+'/'+name))
    else:
        folders=[source.parent if source.name=='best.pt' else source]
        folders.extend(p.parent for p in source.rglob('job.json') if source.is_dir())
        candidates=[]
        for folder in dict.fromkeys(folders):
            if (folder/'job.json').is_file():
                job=json.loads((folder/'job.json').read_text(encoding='utf8'))
                if matches_job(job,method,loss):
                    candidates.append(folder)
        if len(candidates)!=1:
            raise ValueError(f'Select a single {method} E1 {loss} output folder')
        for name in ('best.pt','job.json','target_stats.json','history.json'):
            if (candidates[0]/name).resolve()!=(destination/name).resolve():
                shutil.copyfile(candidates[0]/name,destination/name)
    from internvl_benchmark.store import atomic_json, digest
    atomic_json(destination/'import.json',dict(source=str(source),method=method,loss=loss,sha256=digest(destination/'best.pt')))


def import_t2a(source, destination, loss='soft_bce'):
    return import_router(source,destination,loss,method='T2a')


def load_router(folder, expected_dataset, loss, device='cuda:0', method='T2a'):
    import torch
    from internvl_router_crb.model import make_model
    from internvl_router_crb.data import MAX_Q
    state=torch.load(Path(folder)/'best.pt',map_location='cpu',weights_only=True)
    job=state['identity']['job']
    if not matches_job(job,method,loss):
        raise ValueError(f'Checkpoint is not the requested {method} E1 loss variant')
    recorded=state['identity']['dataset']
    for key in ('nll','pool','split_sha'):
        if recorded[key]!=expected_dataset[key]:
            raise ValueError('Checkpoint training identity differs: '+key)
    for name in ('embedding.npy','vocab.npy','pooled.npy'):
        if recorded['files'][name]!=expected_dataset['files'][name]:
            raise ValueError('Checkpoint frozen training features differ: '+name)
    model=make_model('E1',MAX_Q)
    model.load_state_dict(state['model'],strict=True)
    return model.eval().to(device),state['epoch']


def load_t2a(folder, expected_dataset, loss, device='cuda:0'):
    return load_router(folder,expected_dataset,loss,device,method='T2a')


def route(work, trained, output, loss, budget, expected_dataset, method='T2a'):
    import torch
    from internvl_router_crb.training import Inputs
    from internvl_router_reg.policy import calibrate_lambda,cost_matrix
    from internvl_benchmark.store import atomic_json,digest
    from .experiment import predictions
    work,trained,output=Path(work),Path(trained),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    data=Inputs(work,'E1','cuda:0')
    model,epoch=load_router(trained,expected_dataset,loss,method=method)
    logits=predictions(model,data,np.arange(len(data.a['prompt_length'])),128)
    d=1/(1+np.exp(-np.clip(logits,-60,60)))
    fit=calibrate_lambda(d,cost_matrix(data.a['prompt_length']),budget)
    classes=fit.pop('classes')
    if not fit['reached']:
        raise ValueError(f'Official mean K not reached: {fit}')
    np.savez_compressed(output/'router_predictions.npz',logits=logits,d_hat=d,classes=classes)
    atomic_json(output/'lambda.json',dict(fit,method=method,loss=loss,best_epoch=epoch,checkpoint_sha256=digest(trained/'best.pt')))
    del model,data
    torch.cuda.empty_cache()
    return classes


def score(work, output, name, checkpoint):
    from internvl_benchmark.store import read_json,atomic_json,digest
    from internvl_router.bench_worker import configuration_plan
    from internvl_router.state import BenchmarkStore
    from internvl_router.data import load_dataset
    from internvl_router_reg.policy import cost_matrix
    from internvl_router_crb.metrics import router_cost
    from drivevqa_eval.score import score_rows
    root=Path(output)/name
    run=read_json(root/'config.json')
    _,_,ks,batches=configuration_plan(root,run,name)
    store=BenchmarkStore(root,run,name,batches)
    records=store.finalized_rows()
    if len(records)!=16817 or [r['eval_id'] for r in records]!=list(range(16817)) or not np.array_equal([r['k'] for r in records],ks):
        raise ValueError('Official output order, count or K mismatch')
    if any(r['stop_reason'] not in ('eos','length') or r['generated_length']!=len(r['generated_ids']) or r['generated_length']>512 for r in records):
        raise ValueError('Invalid natural generation')
    scores=score_rows(records)
    if scores['acc']['overall']['count']!=7525:
        raise ValueError('Official ACC key coverage differs')
    a=load_dataset(work)['arrays']
    classes=np.searchsorted(np.array([8,16,32,64,128,256,512]),ks)
    tflops=cost_matrix(a['prompt_length'])[np.arange(len(ks)),classes].mean()+router_cost('E1',np.diff(a['q_offsets'])).mean()/1e12
    scores.update(allocation=read_json(root/'lambda.json'),mean_k=float(ks.mean()),total_tflops=float(tflops),
                  checkpoint_sha256=digest(checkpoint),predictions_sha256=digest(store.folder/'predictions.jsonl'))
    atomic_json(root/'scores.json',scores)
    return scores
