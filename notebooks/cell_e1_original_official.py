# E1 original official: self-contained helpers for existing notebook kernels
import json, shutil, zipfile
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

def route(work, trained, output, loss, budget, expected_dataset, method='T2a'):
    import torch
    from internvl_router_crb.training import Inputs
    from internvl_router_reg.policy import calibrate_lambda,cost_matrix
    from internvl_benchmark.store import atomic_json,digest
    from internvl_router_supervision.experiment import predictions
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

# 6. E1 gốc (T0, KHÔNG isotonic smoothing): Soft-BCE + MSE, official test
# Chạy sau setup, cấu hình và cell chuẩn bị training inputs của notebook cập nhật này.
RUN_T0_BASELINE = True
T0_RUN_OFFICIAL = True
T0_LOSSES = ('soft_bce','mse')
T0_CHECKPOINT_INPUTS = {'soft_bce':'auto', 'mse':'auto'}  # ZIP/model folder, 'auto', or '' to retrain

if RUN_T0_BASELINE:
    from internvl_router_supervision.official import score
    from internvl_router_supervision.runner import launch
    from internvl_router_supervision.selfcheck import run
    if not (TRAIN/'supervision_identity.json').exists():
        raise RuntimeError('Run setup, configuration and frozen training input cells first')
    if not T0_LOSSES or len(set(T0_LOSSES))!=len(T0_LOSSES) or not set(T0_LOSSES)<={'soft_bce','mse'}:
        raise ValueError('Choose soft_bce and/or mse for the T0 baseline')
    expected_dataset=read_json(TRAIN/'supervision_identity.json')
    baseline_jobs=[]
    for loss in T0_LOSSES:
        folder=OUTPUT_ROOT/'models'/('T0_'+loss)
        source=T0_CHECKPOINT_INPUTS.get(loss,'')
        if source=='auto':
            source=find_checkpoint('T0',loss)
        if source and not (folder/'best.pt').exists():
            import_router(source,folder,loss,method='T0')
        if (folder/'import.json').exists():
            probe,epoch=load_router(folder,expected_dataset,loss,device='cpu',method='T0')
            del probe
            imported_job=read_json(folder/'job.json')
            if imported_job['seed']!=SEED:
                raise ValueError('Imported T0 seed differs from SEED')
            print('Verified imported original E1',loss,'best epoch',epoch)
            continue
        cfg=dict(epochs=EPOCHS,batch_size=BATCH_SIZE,eval_batch=128,lr=1e-4,weight_decay=.05,gamma=.9,
                 budget=TARGET_MEAN_K,eval_budgets=[32,64,128],oracle_seconds=180,require_exact_oracle=True,
                 batch_group='template_id',pairs=4,quality_input='',quality_cohort=False,
                 full_correct_cohort=False,vision_shuffle=False,implementation_revision='supervision-v2')
        baseline_jobs.append(dict(id='models/T0_'+loss,spec=dict(stage=1,method='T0',loss=loss),
                                  seed=SEED,mode='E1',config=cfg))
    atomic_json(OUTPUT_ROOT/'baseline_jobs.json',baseline_jobs)
    run()
    gc.collect()
    torch.cuda.empty_cache()
    launch(baseline_jobs,TRAIN,OUTPUT_ROOT,SOURCE,2)
    # Two independent training jobs use one GPU each. Generation below uses both GPUs per loss.
    if T0_RUN_OFFICIAL:
        from drivevqa_eval.score import load_key, scoring_identity
        from internvl_topk_benchmark.config import GENERATION
        from internvl_router.config import ARCH, K_VALUES
        if shutil.which('java') is None:
            subprocess.run(['apt-get', 'update', '-qq'], check=True)
            subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
        key = load_key()
        assert len(key) == 16817 and sum(bool(r['acc_type']) for r in key) == 7525
        del key
        assert tuple(K_VALUES) == (8,16,32,64,128,256,512)
        assert (ARCH['layers'], ARCH['heads'], ARCH['d_model']) == (2,4,256)
        assert all(GENERATION[k] == v for k,v in dict(do_sample=False, num_beams=1,
                   max_new_tokens=512, eos_token_id=92542).items())
        print('Scorer', scoring_identity()['pycocoevalcap_version'], 'Architecture', ARCH)
        from internvl_router_crb.benchmark import plan
        from internvl_router_crb.parallel import parallel_generate
        reader=prepare_test(TEST,OUTPUT_ROOT,PROJECTED_CACHE_INPUT,PROMPT_ATTENTION_INPUT,BASE_INPUT,
                            PREPARED_INPUT,str(TRAIN/'merged') if (TRAIN/'merged').exists() else '')
        for loss in T0_LOSSES:
            name='T0_'+loss
            checkpoint=OUTPUT_ROOT/'models'/name/'best.pt'
            classes=route(TEST,checkpoint.parent,OFFICIAL/name,loss,TARGET_MEAN_K,expected_dataset,method='T0')
            plan(TEST,OFFICIAL,reader,name,classes,BENCH_BATCH,digest(checkpoint))
            parallel_generate(TEST,OFFICIAL,SOURCE,max_gpus=2,name=name)
            score(TEST,OFFICIAL,name,checkpoint)
        comparison=[]
        for method in ('T0','T2a'):
            for loss in ('soft_bce','mse'):
                path=OFFICIAL/(method+'_'+loss)/'scores.json'
                if path.exists():
                    result=read_json(path)
                    comparison.append(dict(method=method,loss=loss,mean_k=result['mean_k'],
                        total_tflops=result['total_tflops'],ACC=result['acc']['overall']['acc'],
                        **result['metrics_display']))
        comparison=pd.DataFrame(comparison)
        comparison.to_csv(OUTPUT_ROOT/'official_comparison_t0_t2a.csv',index=False)
        display(comparison)
        from internvl_router_crb.runner import bundle
        display(FileLink(str(OUTPUT_ROOT/'official_comparison_t0_t2a.csv')))
        display(FileLink(str(bundle(OUTPUT_ROOT,'test'))))
