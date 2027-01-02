"""Build a validation-frozen plan from ZIP caches and bind exact internal QA IDs."""
import hashlib
import io
from pathlib import Path
import zipfile
import numpy as np
from internvl_benchmark.store import atomic_json,identity,read_json,digest
from internvl_router.labels import read_table,degradation,delta_matrix
from internvl_router_crb.data import NLL_SHA
from internvl_router_crb.reference import SPLIT
from rd_router import K7,EXPERIMENTS as SPECS
from rd_router.model import predict_curve
from rd_router.policy import grid,cost_matrix,calibrate,choose
from plot_from_zip import recover_prompts
from . import TARGETS,EXPERIMENTS


def source_id():
    here=Path(__file__).parent
    return identity({p.name:digest(p) for p in sorted(here.glob('*.py'))})


def read_pack(archive,prefix,experiment,split):
    with np.load(io.BytesIO(archive.read(f'{prefix}/offline/{experiment}/predictions_7_{split}.npz')),allow_pickle=False) as a:
        return {k:a[k] for k in a.files}


def read_json_zip(archive,name):
    import json
    return json.loads(archive.read(name))


def unique_jobs(selected,targets,base_budgets=K7):
    """One (QA index,K) per actual forward; also measure Fixed K76/K153."""
    jobs=set()
    for experiment in ('rd_e4','rd_e7'):
        ks=np.asarray(selected[experiment])
        for row in range(ks.shape[1]):
            jobs.update((row,int(k)) for k in ks[:,row] if int(k) not in base_budgets)
    for k in targets:
        if k not in base_budgets:
            jobs.update((i,int(k)) for i in range(next(iter(selected.values())).shape[1]))
    return [list(j) for j in sorted(jobs)]


def make_plan(zip_path,nll_path,output,*,seed=42,targets=TARGETS):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    targets=tuple(targets)
    if not targets or len(set(targets))!=len(targets) or any(type(k) is not int or not 8<=k<=512 for k in targets):
        raise ValueError('Targets must be unique integers in [8,512]')
    table=read_table(nll_path,expected_sha=NLL_SHA)
    records=table['records']
    policy=read_json(Path(nll_path).with_name('manifest.json'))['policy']
    if policy.get('reference_source')!='full_generation' or policy['target_layers']!=[17]:
        raise ValueError('Require original full-generation Layer17 NLL')
    indices={s:np.flatnonzero(SPLIT==code) for s,code in [('val',1),('test',2)]}
    if [len(indices[s]) for s in ('val','test')]!=[3412,3413]:
        raise ValueError('Expected original internal split')
    expected_ids={s:np.asarray([identity(dict(frame=records[i]['frame_key'],question=records[i]['question'],
                    answer=records[i]['answer'],row=int(i))) for i in indices[s]]) for s in indices}
    prefix=f'seed_{seed}'
    allocations={};calibrations={};predictions={};checkpoint_receipts={}
    with zipfile.ZipFile(zip_path) as archive:
        selection=read_json_zip(archive,f'{prefix}/selection.json')
        if selection.get('source')!='validation' or selection.get('smoke') or selection['seed']!=seed:
            raise ValueError('Only validation-selected, real-data checkpoints are allowed')
        anchor={s:read_pack(archive,prefix,'rd_e1',s) for s in indices}
        for s,pack in anchor.items():
            np.testing.assert_array_equal(pack['ids'],expected_ids[s])
            if str(pack['data_fingerprint'])!=selection['data_fingerprint']:
                raise ValueError('Dataset fingerprint mismatch')
            truth=degradation(delta_matrix([records[i] for i in indices[s]])).astype('float32')
            np.testing.assert_allclose(pack['true_d'],truth,rtol=0,atol=2e-7)
        prompt={s:recover_prompts(archive,prefix,s,expected_ids[s]) for s in indices}
        for checkpoint,item in selection['selected'].items():
            folder=Path(item['folder']).name
            name=f'{prefix}/{folder}/checkpoints/best.pt'
            sha=hashlib.sha256()
            with archive.open(name) as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):sha.update(block)
            if sha.hexdigest()!=item['checkpoint_sha']:
                raise ValueError('Archived selected checkpoint checksum mismatch')
            checkpoint_receipts[checkpoint]=dict(checkpoint_sha=item['checkpoint_sha'],gamma=item['gamma'])
        for experiment in EXPERIMENTS:
            head,_,checkpoint,policy_grid=SPECS[experiment]
            # Decode E4 from the original E3 cache and E7 from E6: never fit new parameters.
            packs={s:read_pack(archive,prefix,checkpoint,s) for s in indices}
            for s,pack in packs.items():
                np.testing.assert_array_equal(pack['ids'],expected_ids[s])
                np.testing.assert_array_equal(pack['true_d'],anchor[s]['true_d'])
                if str(pack['head_type'])!=head or str(pack['checkpoint_sha'])!=checkpoint_receipts[checkpoint]['checkpoint_sha']:
                    raise ValueError('Raw parameter/checkpoint mismatch')
                if str(pack['data_fingerprint'])!=selection['data_fingerprint']:
                    raise ValueError('Dataset fingerprint mismatch')
                np.testing.assert_allclose(predict_curve(pack['raw'],head),pack['pred_d'],rtol=2e-6,atol=2e-7)
            k=grid(policy_grid)
            costs={s:cost_matrix(prompt[s],k) for s in indices}
            pred={s:predict_curve(packs[s]['raw'],head,k) for s in indices}
            chosen=[];pchosen=[];cals=[]
            for target in targets:
                cal=calibrate(pred['val'],costs['val'],target,k)
                idx=choose(pred['test'],costs['test'],cal['lam'],k)
                chosen.append(k[idx]);pchosen.append(pred['test'][np.arange(len(idx)),idx])
                cals.append(dict(cal,target=target,candidate_grid=policy_grid,source='validation',
                    checkpoint_sha=checkpoint_receipts[checkpoint]['checkpoint_sha']))
            allocations[experiment]=np.asarray(chosen,dtype='int16')
            predictions[experiment]=np.asarray(pchosen,dtype='float32')
            calibrations[experiment]=cals
    jobs=unique_jobs(allocations,targets)
    refs=np.asarray([records[i]['ref'] for i in indices['test']],dtype='float64')
    nll7=np.stack([records[i]['nll'] for i in indices['test']])
    internal=[dict(qa_id=str(expected_ids['test'][j]),global_row=int(i),frame_key=records[i]['frame_key'],
                   question=records[i]['question'],answer=records[i]['answer'],task=records[i]['qtype'],
                   prompt_length=int(prompt['test'][j])) for j,i in enumerate(indices['test'])]
    fingerprint=identity(dict(schema='selected-k-internal-v1',seed=seed,targets=targets,
        internal_ids=expected_ids['test'].tolist(),nll_sha=NLL_SHA,checkpoints=checkpoint_receipts,
        allocations={e:a.tolist() for e,a in allocations.items()},source_sha=source_id()))
    plan_path=output/'plan.json'
    if plan_path.exists():
        if read_json(plan_path)['fingerprint']!=fingerprint:
            raise ValueError('Existing plan differs; choose another output')
        return validate_plan(output)
    np.savez_compressed(output/'allocations.npz',**allocations)
    np.savez_compressed(output/'predicted_degradation.npz',**predictions)
    np.savez_compressed(output/'labels.npz',nll_ref=refs,nll7=nll7,prompt_length=prompt['test'],ids=expected_ids['test'])
    atomic_json(output/'qa.json',internal)
    atomic_json(output/'calibration.json',calibrations)
    atomic_json(output/'jobs.json',jobs)
    manifest=dict(schema='selected-k-internal-v1',fingerprint=fingerprint,source_sha=source_id(),seed=seed,
        targets=list(targets),qa_count=3413,split='internal_test_only',nll_sha=NLL_SHA,
        nll_path=str(Path(nll_path).resolve()),policy=policy,checkpoints=checkpoint_receipts,
        unique_forward_jobs=len(jobs),naive_dense_requests=2*len(targets)*3413,
        fresh_baseline_generations=3413,fresh_nll_jobs=len(jobs)+3413*(len(K7)+1),
        fixed_k_new_targets=[k for k in targets if k not in K7],
        files={name:digest(output/name) for name in ('allocations.npz','predicted_degradation.npz','labels.npz','qa.json','calibration.json','jobs.json')},
        training=False,official=False)
    atomic_json(plan_path,manifest)
    print('Internal QA:',3413,'Targets:',targets,'Unique off-grid jobs including Fixed K:',len(jobs),flush=True)
    return manifest


def validate_plan(output):
    output=Path(output);plan=read_json(output/'plan.json')
    if plan['source_sha']!=source_id():
        raise ValueError('Use the same selected-K notebook source build when resuming')
    for name,sha in plan['files'].items():
        if digest(output/name)!=sha:raise ValueError('Plan payload changed: '+name)
    if plan['qa_count']!=3413 or plan['official'] or plan['training']:
        raise ValueError('Only 3413 internal QA; training/official not supported')
    return plan
