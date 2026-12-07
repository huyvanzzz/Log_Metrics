"""Portable, checksummed compact task finalization and allowlisted reporting."""
from collections import Counter
from pathlib import Path
import zipfile
import numpy as np
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,digest,identity
from internvl_analysis.storage import atomic_npz
from internvl_analysis.localization import PARTITIONS,evaluate_targets

def _context(path):
    from .state import read_run
    path=Path(path).resolve();root=path if path.is_dir() else path.parent
    return root,read_run(root,check_execution=False)

def requested_tasks(root,run):
    path=Path(root)/'requested.json'
    request=read_json(path) if path.is_file() else {}
    tasks=request.get('tasks',run['tasks']) if request.get('mode')=='report' else run['tasks']
    if not tasks or len(tasks)!=len(set(tasks)) or any(t not in run['tasks'] for t in tasks):
        raise ValueError('Report request must select distinct tasks from the saved run')
    return list(tasks)


def _safe(root,name):
    path=(root/name).resolve()
    if not path.is_relative_to(root.resolve()):raise ValueError('Unsafe result path')
    return path

def _task_identity(run,task):
    return identity(dict(task=task,identities=run['identities'],top_k=run['top_k']))

def verify_task(root,run,task):
    folder=Path(root)/'results'/task;receipt=read_json(folder/'complete.json')
    if not receipt.get('complete') or receipt['fingerprint']!=_task_identity(run,task):raise ValueError('Task result identity mismatch')
    for name,checksum in receipt['files'].items():
        if digest(_safe(Path(root),name))!=checksum:raise ValueError('Task result checksum mismatch: '+name)
    return receipt

def _load(root,run,sid,stage):
    from .state import load_record
    record=load_record(root,run,sid,stage)
    if record is None:raise ValueError(f'Missing {stage} for {sid}; run shared/task cell first')
    return record

def _scalar(arrays,key):return np.asarray(arrays[key]).item()

def aggregate_localization(records,layer):
    output={}
    pairs=[(r['partition'],r['sample_id']) for r in records]
    if len(pairs)!=len(set(pairs)) or any(p not in PARTITIONS for p,_ in pairs):raise ValueError('Duplicate or invalid localization partition')
    for partition in PARTITIONS:
        targets=[t for r in records if r['partition']==partition for t in r['targets']]
        eligible=[t for t in targets if t['status']=='eligible']
        correct=sum(bool(t['group_results'][0]['correct']) for t in eligible)
        output[partition]=dict(total_targets=len(targets),eligible_targets=len(eligible),coverage=len(eligible)/len(targets) if targets else None,
            reasons=dict(Counter(t['status'] for t in targets)),groups=[dict(layers=[layer,layer],correct=correct,total=len(eligible),accuracy=correct/len(eligible) if eligible else None)],
            unreachable_total=sum(not t['bbox_contains_grid_center'] for t in targets),unreachable_eligible=sum(not t['bbox_contains_grid_center'] for t in eligible))
    return output

def finalize_task(path,task):
    root,run=_context(path)
    if task not in requested_tasks(root,run):raise ValueError('Task is not requested')
    folder=root/'results'/task
    if (folder/'complete.json').exists():verify_task(root,run,task);return read_json(folder/'summary.json')
    rows={r['sample_id']:r for r in read_jsonl(root/'inputs.jsonl')};responses=[];scores=[];audit=[];maps=[];ranking_maps=[]
    causal=task.startswith('causal_');suffix=task.split('_',1)[1]
    ids=run['work_ids']
    if isinstance(ids,dict):ids=ids.get(task,ids.get('causal' if causal else 'localization',[]))
    for sid in tqdm(ids,desc='Finalize '+task):
        row=rows[sid]
        if not causal and not any(row.get('localization_targets',{}).values()):continue
        gm,_=_load(root,run,sid,'generation');response=gm.get('record',gm)
        responses.append(dict(response,sample_id=sid))
        if causal:
            _,base=_load(root,run,sid,'baseline');valid=bool(_scalar(base,'valid'))
            _,ranking=_load(root,run,sid,'ranking_'+suffix);ranking_maps.append(ranking['map'])
            if bool(_scalar(ranking,'valid'))!=valid:raise ValueError('Ranking validity differs from baseline')
            if 'content_mask' in response and int(_scalar(base,'count'))!=sum(bool(v) for v in response['content_mask']):raise ValueError('Baseline token count differs from generated content')
            item=dict(sample_id=sid,eval_id=row['eval_id'],eligible=valid,baseline_score=float(_scalar(base,'score')) if valid else None,content_count=int(_scalar(base,'count')),conditions={})
            for key in [f'{s}_{suffix}_{action}' for s in ('top','bottom') for action in ('remove','keep')]+[f'random_{r}_{action}' for r in range(3) for action in ('remove','keep')]:
                meta,arrays=_load(root,run,sid,'condition_'+key)
                if bool(_scalar(arrays,'valid'))!=valid:raise ValueError('Condition validity differs from baseline')
                if valid and not np.isfinite([_scalar(arrays,'score'),_scalar(arrays,'drop')]).all():raise ValueError('Nonfinite condition result')
                item['conditions'][key]=dict(score=float(_scalar(arrays,'score')) if valid else None,drop=float(_scalar(arrays,'drop')) if valid else None,indices=meta['selected_indices'])
            if valid:item['random']=dict(comp=float(np.mean([item['conditions'][f'random_{r}_remove']['drop'] for r in range(3)])),sgap=float(np.mean([item['conditions'][f'random_{r}_keep']['drop'] for r in range(3)])))
            scores.append(item)
        else:
            meta,arrays=_load(root,run,sid,'phrase_'+suffix)
            for entry in meta['localization']:
                indices=entry.get('map_indices',[]);values=np.asarray(arrays['maps'])[indices]
                evaluated=evaluate_targets(entry['decisions'],values[:,None,:],layer_groups=((int(suffix),int(suffix)),))
                value_index=0
                for target in evaluated:
                    if target['status']=='eligible':
                        target['map_index']=len(maps);maps.append(values[value_index]);value_index+=1
                audit.append(dict(sample_id=sid,partition=entry['partition'],camera_paths=row['camera_paths'],targets=evaluated))
    folder.mkdir(parents=True,exist_ok=True);atomic_jsonl(folder/'responses.jsonl',responses)
    names=['responses.jsonl']
    if causal:
        atomic_jsonl(folder/'scores.jsonl',scores);atomic_npz(folder/'rankings.npz',dict(maps=np.asarray(ranking_maps,dtype='f4').reshape(-1,1536)));names+=['scores.jsonl','rankings.npz']
        summary=dict(task=task,top_k=run['top_k'],questions=len(scores),eligible=sum(r['eligible'] for r in scores),intervention='compact_before_decoder0',random_repeats=3)
    else:
        _check_eligibility(root,run,task,audit)
        atomic_jsonl(folder/'audit.jsonl',audit);atomic_npz(folder/'maps.npz',dict(maps=np.asarray(maps,dtype='f4').reshape(-1,1536)))
        names+=['audit.jsonl','maps.npz'];summary=aggregate_localization(audit,int(suffix))
    atomic_json(folder/'summary.json',summary);names.append('summary.json')
    files={str((folder/name).relative_to(root)).replace('\\','/'):digest(folder/name) for name in names}
    atomic_json(folder/'complete.json',dict(complete=True,task=task,fingerprint=_task_identity(run,task),files=files))
    return summary

def _eligibility_signature(audit):
    return {(r['partition'],r['sample_id']):[(t['object_tag'],t['status'],t.get('token_indices',[]),t.get('matched_span')) for t in r['targets']] for r in audit}

def _check_eligibility(root,run,task,audit):
    expected=_eligibility_signature(audit)
    for other in run['tasks']:
        if other==task or not other.startswith('localization_'):continue
        folder=root/'results'/other
        if not (folder/'complete.json').is_file():continue
        verify_task(root,run,other)
        if _eligibility_signature(read_jsonl(folder/'audit.jsonl'))!=expected:
            raise ValueError('Localization eligibility differs between layers')


def _points(records,task):
    suffix=task.split('_',1)[1];points=[]
    for r in records:
        if not r['eligible']:continue
        for strategy in ('top','bottom'):points.append(dict(strategy=strategy,comp=r['conditions'][f'{strategy}_{suffix}_remove']['drop'],sgap=r['conditions'][f'{strategy}_{suffix}_keep']['drop']))
        points.append(dict(strategy='random',**r['random']))
    return points

def plot_task(path,task,*,dpi=300):
    root,run=_context(path);verify_task(root,run,task)
    from . import plotting
    folder=root/'results'/task;out=root/'figures'
    if task.startswith('causal_'):return plotting.plot_causal({task:_points(read_jsonl(folder/'scores.jsonl'),task)},out,top_k=run['top_k'],dpi=dpi)
    return plotting.plot_localization({task:read_json(folder/'summary.json')},out/task,dpi=dpi)

def plot_results(path,*,montage=False,image_input='',dpi=300):
    root,run=_context(path);causal={};local={};files=[];tasks=requested_tasks(root,run)
    from . import plotting
    for task in tasks:
        verify_task(root,run,task);folder=root/'results'/task
        if task.startswith('causal_'):causal[task]=_points(read_jsonl(folder/'scores.jsonl'),task)
        else:local[task]=read_json(folder/'summary.json')
    if causal:files+=plotting.plot_causal(causal,root/'figures',top_k=run['top_k'],dpi=dpi)
    if local:files+=plotting.plot_localization(local,root/'figures',dpi=dpi)
    if montage and local:
        from internvl_analysis.localization import resolve_montage_images
        for partition in PARTITIONS:
            eligible=[(s[partition]['groups'][0]['accuracy'],int(t.split('_')[1]),t) for t,s in local.items() if s[partition]['groups'][0]['accuracy'] is not None]
            if not eligible:continue
            _,layer,task=min(eligible,key=lambda item:(-item[0],item[1]));folder=root/'results'/task
            with np.load(folder/'maps.npz',allow_pickle=False) as data:maps=data['maps']
            candidates=[]
            for record in sorted(read_jsonl(folder/'audit.jsonl'),key=lambda r:r['sample_id']):
                if record['partition']!=partition:continue
                for t in record['targets']:
                    if t['status']=='eligible':candidates.append(dict(sample_id=record['sample_id'],target=t['target'],matched_span=t['matched_span'],group_result=t['group_results'][0],camera_paths=record['camera_paths'],group_map=maps[t['map_index']]))
            chosen=[]
            for hit in (True,False):
                item=next((e for e in candidates if e['group_result']['correct']==hit),None)
                if item is not None:chosen.append(item)
            chosen += [e for e in candidates if not any(e is old for old in chosen)][:3-len(chosen)]
            images=resolve_montage_images(chosen,root/'montage_images',image_input=image_input or None)
            files+=plotting.plot_montage(chosen,images,root/'figures',partition=partition,layer=layer,dpi=dpi)
    out=root/'figures';out.mkdir(exist_ok=True)
    caption=f'Compact causal K={run["top_k"]}; Top/Bottom/Random remove/keep before decoder0, original RoPE positions; original generated answer fixed. Random averages three repeats. Sum24 sums layers 0-23; individual layer indices are decoder blocks. Localization uses full context and exact generated phrases; no image-only normalization. Montage layer chosen post hoc.' 
    (out/'caption.txt').write_text(caption+'\n',encoding='utf-8')
    atomic_json(out/'metadata.json',dict(tasks=tasks,top_k=run['top_k'],caption=caption,identities=run['identities'],sources={n:digest(Path(__file__).parent/n) for n in ('reporting.py','plotting.py')},measurement_provenance=read_json(root/'provenance.json') if (root/'provenance.json').is_file() else {},files={p.relative_to(root).as_posix():digest(p) for p in files}))
    return files

def bundle_results(path):
    root,run=_context(path);names=set();tasks=requested_tasks(root,run)
    for task in tasks:
        receipt=verify_task(root,run,task);names.update(receipt['files']);names.add(f'results/{task}/complete.json')
    if run.get('inputs_sha256') and digest(root/'inputs.jsonl')!=run['inputs_sha256']:raise ValueError('Input mapping checksum mismatch')
    if not (root/'run.json').is_file():raise ValueError('Saved run metadata is required for portable ZIP')
    for name in ('run.json','inputs.jsonl','provenance.json','requested.json'):
        if (root/name).is_file():names.add(name)
    # Public snapshot excludes external paths and mutable worker journals.
    atomic_json(root/'results_manifest.json',dict(complete=True,tasks=tasks,top_k=run['top_k'],batch_size=run['batch_size'],identities=run['identities']))
    names.add('results_manifest.json')
    if (root/'figures/metadata.json').is_file():
        meta=read_json(root/'figures/metadata.json')
        if meta['tasks']!=tasks or meta['top_k']!=run['top_k']:raise ValueError('Figure identity mismatch')
        for name,checksum in meta['files'].items():
            file=_safe(root,name)
            if not file.is_relative_to(root/'figures') or file.suffix not in ('.png','.pdf') or digest(file)!=checksum:raise ValueError('Figure checksum mismatch')
            names.add(name)
        names.update(('figures/metadata.json','figures/caption.txt'))
    archive=root/'internvl_compact_checks_results.zip';temporary=archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as output,tqdm(total=sum(_safe(root,n).stat().st_size for n in names),desc='ZIP results',unit='B',unit_scale=True) as bar:
        for name in sorted(names):
            with _safe(root,name).open('rb') as source,output.open(name,'w',force_zip64=True) as target:
                while chunk:=source.read(4*1024*1024):target.write(chunk);bar.update(len(chunk))
    temporary.replace(archive);atomic_json(archive.with_suffix('.sha256.json'),dict(file=archive.name,sha256=digest(archive)));return archive
