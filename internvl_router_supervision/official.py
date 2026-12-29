"""T2a E1 checkpoint import, official routing, and pinned DriveVQA scoring."""
import json
import shutil
import zipfile
from pathlib import Path
import numpy as np


def import_t2a(source, destination, loss='soft_bce'):
    """Copy only the selected checkpoint and its JSON metadata, never extract a ZIP tree."""
    source,destination=Path(source),Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    if source.is_file() and source.suffix=='.zip':
        with zipfile.ZipFile(source) as archive:
            candidates=[]
            for name in archive.namelist():
                if name.endswith('/job.json'):
                    job=json.loads(archive.read(name))
                    if job['mode']=='E1' and job['spec']['method']=='T2a' and job['spec'].get('loss','soft_bce')==loss:
                        candidates.append((name.rsplit('/',1)[0],job))
            if len(candidates)!=1:
                raise ValueError(f'Expected one {loss} T2a E1 checkpoint, found {len(candidates)}')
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
                if job['mode']=='E1' and job['spec']['method']=='T2a' and job['spec'].get('loss','soft_bce')==loss:
                    candidates.append(folder)
        if len(candidates)!=1:
            raise ValueError(f'Select a single T2a E1 {loss} output folder')
        for name in ('best.pt','job.json','target_stats.json','history.json'):
            if (candidates[0]/name).resolve()!=(destination/name).resolve():
                shutil.copyfile(candidates[0]/name,destination/name)
    from internvl_benchmark.store import atomic_json, digest
    atomic_json(destination/'import.json',dict(source=str(source),loss=loss,sha256=digest(destination/'best.pt')))


def load_t2a(folder, expected_dataset, loss, device='cuda:0'):
    import torch
    from internvl_router_crb.model import make_model
    from internvl_router_crb.data import MAX_Q
    state=torch.load(Path(folder)/'best.pt',map_location='cpu',weights_only=True)
    job=state['identity']['job']
    if job['mode']!='E1' or job['spec']['method']!='T2a' or job['spec'].get('loss','soft_bce')!=loss:
        raise ValueError('Checkpoint is not the requested T2a E1 loss variant')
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


def route(work, trained, output, loss, budget, expected_dataset):
    import torch
    from internvl_router_crb.training import Inputs
    from internvl_router_reg.policy import calibrate_lambda,cost_matrix
    from internvl_benchmark.store import atomic_json,digest
    from .experiment import predictions
    work,trained,output=Path(work),Path(trained),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    data=Inputs(work,'E1','cuda:0')
    model,epoch=load_t2a(trained,expected_dataset,loss)
    logits=predictions(model,data,np.arange(len(data.a['prompt_length'])),128)
    d=1/(1+np.exp(-np.clip(logits,-60,60)))
    fit=calibrate_lambda(d,cost_matrix(data.a['prompt_length']),budget)
    classes=fit.pop('classes')
    if not fit['reached']:
        raise ValueError(f'Official mean K not reached: {fit}')
    np.savez_compressed(output/'router_predictions.npz',logits=logits,d_hat=d,classes=classes)
    atomic_json(output/'lambda.json',dict(fit,loss=loss,best_epoch=epoch,checkpoint_sha256=digest(trained/'best.pt')))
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
