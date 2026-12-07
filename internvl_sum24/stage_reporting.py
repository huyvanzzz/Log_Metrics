"""Independent, portable CPU reports for the Sum24 v2 stages."""
from pathlib import Path
from collections import Counter
import csv
import io
import time
import zipfile
import numpy as np
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,digest,identity,_atomic
from internvl_analysis.storage import atomic_npz
from .reporting import (_receipt,_verify,_safe,_finalize_prompt,_finalize_benchmark,
                        aggregate_localization,causal_item,inference_statistics,_examples)


def _context(path):
    from .stages import read_run
    path=Path(path).resolve();root=path if path.is_dir() else path.parent
    return root,read_run(root)



def _prompt_context(path):
    path=Path(path).resolve();root=path if path.is_dir() else path.parent
    if (root/'run.json').exists():return _context(path)
    _idle(root)
    from .data import SumReader
    reader=SumReader(root/'prompt')
    return root,dict(identities={'prompt':reader.manifest['fingerprint']},policy={'test_count':len(reader.samples)})


def _idle(root):
    from .stages import ensure_idle
    ensure_idle(root)


def _load(root,run,sample_id,stage):
    from .stage_probing import load_sample
    value=load_sample(root,run,sample_id,stage)
    if value is None:raise ValueError('Incomplete '+stage+' for '+str(sample_id))
    return value


def _task_rows(root,task):
    from .stages import probe_rows
    rows=probe_rows(root)
    if task=='localization':rows=[r for r in rows if any(r.get('localization_targets',{}).values())]
    if len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('Duplicate probing IDs')
    return rows


def _fingerprint(run,stage):
    return identity({n:run['identities'][n] for n in ('top_k','base')}) if stage=='benchmark' else run['identities'][stage]


def verify_stage(path,stage,*,tasks=None):
    root,run=_prompt_context(path) if stage=='prompt' else _context(path)
    if stage=='probing':return all(verify_stage(path,task) for task in (tasks or ('causal','localization')))
    receipt=root/(stage+'_complete.json')
    if not receipt.exists():return False
    _verify(root,receipt,_fingerprint(run,stage));return True


def finalize_stage(path,stage,*,tasks=None):
    root,run=_prompt_context(path) if stage=='prompt' else _context(path)
    _idle(root)
    if stage=='probing':
        return {task:finalize_stage(path,task) for task in (tasks or ('causal','localization'))}
    if stage not in ('prompt','benchmark','causal','localization'):raise ValueError('Unknown report stage')
    began=time.monotonic()
    summary=root/stage/'summary.json'
    if stage=='prompt':
        _finalize_prompt(root,run);return dict(questions=run['policy']['test_count'])
    if verify_stage(path,stage):return read_json(summary)
    if stage=='benchmark':
        names=[]
        for name in ('top_k','base'):names+=_finalize_benchmark(root,run,name)
        value=dict(questions_per_config=run['policy']['test_count'],configurations=['top_k','base'])
    else:
        rows=_task_rows(root,stage);responses=[];names=[];folder=root/stage
        if stage=='causal':
            from .probing import condition_specs
            records=[];rankings=[];counts=[];valids=[];excluded=Counter()
            for row in tqdm(rows,desc='Finalize causal',unit='question'):
                sid=row['sample_id'];generation,_=_load(root,run,sid,'generation');record=generation['record']
                meta,arrays=_load(root,run,sid,'causal_baseline')
                from .data import validate_sum
                ranking=np.asarray(arrays['ranking'],dtype='f4');validate_sum(ranking)
                valid=bool(arrays['valid']);conditions={}
                if valid != (record['generation_status']=='valid'):raise ValueError('Generation/baseline eligibility mismatch')
                if valid and (not np.isfinite(arrays['score']).all() or int(arrays['count'])<=0):raise ValueError('Invalid baseline score/count')
                for spec in condition_specs():
                    cm,ca=_load(root,run,sid,'condition_'+spec['key'])
                    if bool(ca['valid'])!=valid:raise ValueError('Causal validity mismatch')
                    if valid and any(not np.isfinite(ca[n]).all() for n in ('scores','drops')):raise ValueError('Nonfinite causal score')
                    conditions[spec['key']]=(dict(selected_indices=[cm['selected_indices']]),{n:np.asarray(ca[n]).reshape(1) for n in ('scores','drops')})
                records.append(causal_item(row,record,valid,0,float(arrays['score']),conditions))
                responses.append(dict(row,**record,generation_batch=generation.get('batch')));rankings.append(ranking);counts.append(int(arrays['count']));valids.append(valid)
                if not valid:excluded[record['generation_status']]+=1
            atomic_jsonl(folder/'causal.jsonl',records)
            atomic_npz(folder/'original_ranking.npz',dict(ranking=np.stack(rankings) if rankings else np.empty((0,1536),dtype='f4'),counts=np.asarray(counts),valid=np.asarray(valids)))
            value=dict(questions=len(rows),valid_questions=sum(valids),excluded=dict(excluded))
            names=['causal/causal.jsonl','causal/original_ranking.npz']
        else:
            from internvl_analysis.localization import evaluate_targets
            audits=[];maps=[]
            for row in tqdm(rows,desc='Finalize localization',unit='question'):
                sid=row['sample_id'];generation,_=_load(root,run,sid,'generation');responses.append(dict(row,**generation['record'],generation_batch=generation.get('batch')))
                meta,arrays=_load(root,run,sid,'phrase_maps')
                from .data import validate_sum
                validate_sum(np.asarray(arrays['targetmaps'],dtype='f4'))
                for loc in meta['localization']:
                    selected=arrays['targetmaps'][loc['map_indices']][:,None,:]
                    evaluated=evaluate_targets(loc['decisions'],selected,layer_groups=((0,23),));cursor=0
                    for target in evaluated:
                        if target['status']=='eligible':target['map_index']=len(maps);maps.append(selected[cursor,0]);cursor+=1
                    audits.append(dict(sample_id=sid,partition=loc['partition'],camera_paths=row['camera_paths'],targets=evaluated))
            atomic_jsonl(folder/'localization_audit.jsonl',audits)
            atomic_npz(folder/'localization_maps.npz',dict(maps=np.stack(maps).astype('f4') if maps else np.empty((0,1536),dtype='f4')))
            value=dict(questions=len(rows),localization=aggregate_localization(audits));names=['localization/localization_audit.jsonl','localization/localization_maps.npz']
        atomic_jsonl(folder/'responses.jsonl',responses);names.append(stage+'/responses.jsonl')
    if stage=='causal':value['top_k']=run['policy'].get('causal_top_k',32)
    value['cpu_finalization_seconds']=time.monotonic()-began
    if stage in ('causal','localization'):
        value['shared_timing_report']='probing_timing.json'
        report_probing_timing(root,run)
    atomic_json(summary,value);names.append(stage+'/summary.json')
    _receipt(root,root/(stage+'_complete.json'),_fingerprint(run,stage),names)
    return value



def report_probing_timing(root,run):
    """Keep each GPU/attempt wall time separate and shared work in one report."""
    root=Path(root);records=[];sources=[]
    for file in sorted((root/'stages/probing/attempts').glob('*/work_timing*.json')):
        value=read_json(file);result=value.get('result',value);timing=result['timing']
        seconds=float(value['seconds'])
        if not np.isfinite(seconds) or seconds<0:raise ValueError('Invalid probing wall time')
        values={name:float(timing[name]) for name in ('generation_seconds','replay_seconds','causal_seconds')}
        if any(not np.isfinite(v) or v<0 for v in values.values()):raise ValueError('Invalid probing work timing')
        rank=int(file.stem.removeprefix('work_timing'));attempt=file.parent.name
        records.append(dict(attempt=attempt,gpu=rank,tasks=result['tasks'],processed=result['processed'],wall_seconds=seconds,
            shared_generation_seconds=values['generation_seconds'],shared_replay_seconds=values['replay_seconds'],causal_seconds=values['causal_seconds']))
        sources.append(file.relative_to(root).as_posix())
        schedule=file.parent/'schedule.json'
        if schedule.exists():sources.append(schedule.relative_to(root).as_posix())
    value=dict(records=records,note='Shared generation/replay reported once. GPU wall times and attempts are not summed into continuous elapsed.',
               sources={name:digest(_safe(root,name)) for name in sorted(set(sources))})
    atomic_json(root/'probing_timing.json',value);return value


def report_benchmark(path,*,scorer=None):
    root,run=_context(path);_idle(root);finalize_stage(path,'benchmark')
    receipt=root/'benchmark_scores_complete.json';fp=_fingerprint(run,'benchmark')
    if receipt.exists():_verify(root,receipt,fp)
    if scorer is None:
        from internvl_benchmark.scoring import score_rows,_identity
        scorer=score_rows;scorer_id=_identity()
    else:scorer_id={'fixture':True}
    from .state import benchmark_store
    results=[];names=[]
    for name in ('top_k','base'):
        store=benchmark_store(root,run,name);folder=store.folder;rows=store.finalized_rows()
        policy=dict(predictions=digest(folder/'predictions.jsonl'),scorer=scorer_id,code=digest(Path(__file__)))
        file=folder/'metrics.json'
        if file.exists() and read_json(file).get('policy')==policy:value=read_json(file)
        else:
            start=time.monotonic();value=dict(policy=policy,result=scorer(rows,expected_count=run['policy']['test_count']),seconds=time.monotonic()-start);atomic_json(file,value)
        inference=folder/'inference.json';timing=read_json(folder/'timing.json') if (folder/'timing.json').exists() else None
        if timing and timing.get('fingerprint')!=store.fingerprint:raise ValueError('Timing identity mismatch')
        if (folder/'batches').exists():
            stats=inference_statistics(rows,[store.load(start) for start in range(0,len(rows),run['policy']['batch_size'])],timing)
            atomic_json(inference,dict(fingerprint=store.fingerprint,predictions=policy['predictions'],statistics=stats))
        elif inference.exists():
            old=read_json(inference)
            if old['fingerprint']!=store.fingerprint or old['predictions']!=policy['predictions']:raise ValueError('Inference identity mismatch')
            stats=old['statistics']
        else:stats=inference_statistics(rows,[],timing)
        results.append(dict(configuration=name,**stats,**value['result']['metrics']))
        names += [(folder/'metrics.json').relative_to(root).as_posix()]
        if inference.exists():names.append(inference.relative_to(root).as_posix())
    value=dict(results=results);atomic_json(root/'benchmark_scores.json',value)
    output=io.StringIO();fields=list(dict.fromkeys(k for row in results for k in row));writer=csv.DictWriter(output,fieldnames=fields);writer.writeheader();writer.writerows(results)
    _atomic(root/'benchmark_summary.csv',lambda stream:stream.write(output.getvalue()))
    _receipt(root,receipt,fp,names+['benchmark_scores.json','benchmark_summary.csv']);return value


def plot_stage(path,stage,*,image_input='',dpi=300):
    root,run=_prompt_context(path) if stage=='prompt' else _context(path)
    _idle(root);from . import plotting
    if stage=='montage':finalize_stage(path,'localization')
    else:finalize_stage(path,stage)
    out=root/'figures';files=[]
    if stage=='prompt':
        with np.load(root/'prompt/summary.npz',allow_pickle=False) as data:files=plotting.plot_prompt(data['visual_mean'],out,dpi=dpi)
    elif stage=='causal':
        points=[]
        for row in read_jsonl(root/'causal/causal.jsonl'):
            if row['eligible']:
                for strategy in ('top','bottom'):points.append(dict(strategy=strategy,comp=row['conditions'][strategy+'_remove']['drop'],sgap=row['conditions'][strategy+'_keep']['drop']))
                points.append(dict(strategy='random',**row['random']))
        files=plotting.plot_causal_scatter(points,out,dpi=dpi)
    elif stage=='localization':files=plotting.plot_localization_bars(read_json(root/'localization/summary.json')['localization'],out,dpi=dpi)
    elif stage=='montage':
        from internvl_analysis.localization import resolve_montage_images
        with np.load(root/'localization/localization_maps.npz',allow_pickle=False) as data:examples=_examples(read_jsonl(root/'localization/localization_audit.jsonl'),data['maps'])
        images=resolve_montage_images([e for group in examples.values() for e in group],root/'montage_images',image_input=image_input or None)
        for partition,items in examples.items():files+=plotting.plot_montage(items,images,out,partition=partition,dpi=dpi)
    else:raise ValueError('Unknown figure stage')
    out.mkdir(exist_ok=True);caption=out/(stage+'_caption.txt');caption.write_text((f"Causal Top/Bottom/Random K={run['policy'].get('causal_top_k',32)}. " if stage=='causal' else '')+'Sum24, layers 0–23; mean heads and appropriate query tokens before summing layers. No image-only normalization.\n',encoding='utf-8')
    fingerprint=run['identities']['localization' if stage=='montage' else stage]
    _receipt(root,out/(stage+'_complete.json'),fingerprint,[p.relative_to(root).as_posix() for p in files]+[caption.relative_to(root).as_posix()]);return files


def bundle_results(path,*,tasks=('benchmark','causal','localization')):
    root,run=_context(path);_idle(root);tasks=tuple(tasks)
    if not tasks or len(set(tasks))!=len(tasks) or any(t not in ('benchmark','causal','localization') for t in tasks):raise ValueError('Choose valid unique tasks')
    names={'run.json','inputs.jsonl'}
    for task in tasks:
        finalize_stage(path,task)
        receipt=task+'_complete.json';names.update(_verify(root,root/receipt,_fingerprint(run,task))['files']);names.add(receipt)
        if task=='benchmark':
            score='benchmark_scores_complete.json'
            if not (root/score).exists():raise ValueError('Benchmark scores are incomplete')
            names.update(_verify(root,root/score,_fingerprint(run,task))['files']);names.add(score)
        else:
            figure='figures/'+task+'_complete.json'
            if not (root/figure).exists():raise ValueError('Required '+task+' figures are incomplete')
            names.update(_verify(root,root/figure,run['identities'][task])['files']);names.add(figure)
    # The prompt is already reduced for all runs and has no GPU dependency.
    finalize_stage(path,'prompt');names.update(_verify(root,root/'prompt_complete.json',run['identities']['prompt'])['files']);names.add('prompt_complete.json')
    figure=root/'figures/prompt_complete.json'
    if not figure.exists():raise ValueError('Prompt figures are incomplete')
    names.update(_verify(root,figure,run['identities']['prompt'])['files']);names.add('figures/prompt_complete.json')
    montage=root/'figures/montage_complete.json'
    if 'localization' in tasks and montage.exists():names.update(_verify(root,montage,run['identities']['localization'])['files']);names.add('figures/montage_complete.json')
    if any(t in tasks for t in ('causal','localization')):
        timing=report_probing_timing(root,run);names.add('probing_timing.json');names.update(timing['sources'])
    if (root/'provenance.json').exists():names.add('provenance.json')
    atomic_json(root/'bundle_manifest.json',dict(tasks=tasks,complete=True,files={n:digest(_safe(root,n)) for n in sorted(names)}));names.add('bundle_manifest.json')
    archive=root/'internvl_sum24_results.zip';temporary=archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as output,tqdm(total=sum(_safe(root,n).stat().st_size for n in names),desc='ZIP results',unit='B',unit_scale=True) as bar:
        for name in sorted(names):
            with _safe(root,name).open('rb') as source,output.open(name,'w',force_zip64=True) as destination:
                while chunk:=source.read(4*1024*1024):destination.write(chunk);bar.update(len(chunk))
    temporary.replace(archive);atomic_json(archive.with_suffix('.sha256.json'),dict(file=archive.name,sha256=digest(archive)));return archive
