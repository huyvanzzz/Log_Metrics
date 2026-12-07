"""Portable CPU finalization, scoring, figures, and allowlisted Sum24 archives."""
from collections import Counter
from pathlib import Path
import time
import zipfile
import numpy as np
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,digest,identity
from internvl_analysis.storage import Journal,shard_indices,atomic_npz
from internvl_analysis.localization import PARTITIONS


def _context(path):
    from .state import read_run
    path=Path(path).resolve();root=path if path.is_dir() else path.parent
    return root,read_run(root,check_execution=False)


def _safe(root,name):
    file=(root/name).resolve()
    if not file.is_relative_to(root.resolve()):raise ValueError('Unsafe report path')
    return file


def _receipt(root,path,fingerprint,names):
    names={str(n).replace('\\','/') for n in names}
    atomic_json(path,dict(complete=True,fingerprint=fingerprint,files={n:digest(_safe(root,n)) for n in sorted(names)}))


def _verify(root,path,fingerprint):
    receipt=read_json(path)
    if not receipt.get('complete') or receipt.get('fingerprint')!=fingerprint:raise ValueError('Numeric result identity mismatch')
    for name,checksum in receipt['files'].items():
        if digest(_safe(root,name))!=checksum:raise ValueError('Numeric result checksum mismatch: '+name)
    return receipt


def verify_numeric(root,run):
    root=Path(root)
    if not (root/'numeric_complete.json').exists():return False
    _verify(root,root/'numeric_complete.json',identity(run['identities']))
    return True


def verify_probing(root,run):
    root=Path(root)
    if not (root/'probing_complete.json').exists():return False
    _verify(root,root/'probing_complete.json',run['identities']['probing'])
    return True


def aggregate_localization(records):
    output={}
    for partition in PARTITIONS:
        selected=[r for r in records if r['partition']==partition]
        if len({r['sample_id'] for r in selected})!=len(selected):raise ValueError('Duplicate localization sample')
        targets=[t for r in selected for t in r['targets']];eligible=[t for t in targets if t['status']=='eligible']
        for t in eligible:
            if len(t['group_results'])!=1 or (t['group_results'][0]['layer_start'],t['group_results'][0]['layer_end'])!=(0,23):raise ValueError('Expected single Sum24 localization group')
        correct=sum(bool(t['group_results'][0]['correct']) for t in eligible)
        output[partition]=dict(total_targets=len(targets),eligible_targets=len(eligible),coverage=len(eligible)/len(targets) if targets else None,
            reasons=dict(sorted(Counter(t['status'] for t in targets).items())),groups=[dict(layers=[0,23],correct=correct,total=len(eligible),accuracy=correct/len(eligible) if eligible else None)],
            unreachable_total=sum(not t['bbox_contains_grid_center'] for t in targets),unreachable_eligible=sum(not t['bbox_contains_grid_center'] for t in eligible))
    return output


def causal_item(row,record,valid,slot,baseline_score,conditions):
    item=dict(sample_id=row['sample_id'],eval_id=row['eval_id'],eligible=bool(valid),generation_status=record['generation_status'],baseline_score=float(baseline_score) if valid else None,conditions={})
    if valid:
        for key,(meta,arrays) in conditions.items():item['conditions'][key]=dict(score=float(arrays['scores'][slot]),drop=float(arrays['drops'][slot]),indices=meta['selected_indices'][slot])
        item['random']=dict(comp=float(np.mean([conditions[f'random_{r}_remove'][1]['drops'][slot] for r in range(3)])),sgap=float(np.mean([conditions[f'random_{r}_keep'][1]['drops'][slot] for r in range(3)])))
    return item


def _finalize_prompt(root,run):
    fingerprint=run['identities']['prompt'];receipt=root/'prompt_complete.json'
    if receipt.exists():return _verify(root,receipt,fingerprint)['files']
    from .data import SumReader
    reader=SumReader(root/'prompt');values=reader.array
    if values.shape!=(run['policy']['test_count'],1536):raise ValueError('Prompt coverage mismatch')
    total=np.zeros(1536,dtype='f8')
    for start in range(0,len(values),64):total+=values[start:start+64].sum(0,dtype='f8')
    atomic_npz(root/'prompt'/'summary.npz',dict(visual_mean=(total/len(values)).astype('f4'),count=np.array(len(values))))
    names=['prompt/'+name for name in ('attention.npy','samples.jsonl','metadata.json','manifest.json','README.md','reduction_identity.json','summary.npz') if (root/'prompt'/name).is_file()]
    _receipt(root,receipt,fingerprint,names)
    return names


def _finalize_probing(root,run):
    folder=root/'probing';receipt=root/'probing_complete.json';fingerprint=run['identities']['probing']
    if receipt.exists():return _verify(root,receipt,fingerprint)['files']
    from .probing import condition_specs
    from .data import validate_sum
    from internvl_analysis.localization import evaluate_targets
    rows=read_jsonl(folder/'inputs.jsonl');count=run['policy']['probing_count'];batch_size=run['policy']['batch_size']
    if len(rows)!=count or len({r['sample_id'] for r in rows})!=count:raise ValueError('Probing input coverage mismatch')
    journal=Journal(folder/'state',fingerprint);responses=[];causal=[];audits=[];maps=[];seen=set();excluded=Counter()
    ranking=np.zeros((count,1536),dtype='f4');counts=np.zeros(count,dtype='i8');valid_all=np.zeros(count,dtype=bool)
    specs=list(condition_specs())
    for rank in range(2):
        indices=shard_indices(count,rank)
        for start in range(0,len(indices),batch_size):
            ids=indices[start:start+batch_size];key=f'batch-{ids[0]:06d}'
            generated=journal.load('generation',key);baseline=journal.load('baseline',key)
            if generated is None or baseline is None:raise ValueError('Incomplete probing generation/baseline coverage')
            meta,arrays=baseline;records=generated[0]['records']
            if generated[0]['ids']!=ids or meta['ids']!=ids or len(records)!=len(ids):raise ValueError('Probing batch IDs mismatch')
            valid=np.asarray(arrays['valid'],dtype=bool)
            if valid.shape!=(len(ids),) or not np.array_equal(valid,[r['generation_status']=='valid' for r in records]):raise ValueError('Probing eligibility mismatch')
            if arrays['ranking'].shape!=(len(ids),1536) or not np.isfinite(arrays['ranking']).all() or (arrays['ranking']<0).any():raise ValueError('Invalid original ranking')
            validate_sum(arrays['ranking']);validate_sum(arrays['targetmaps'])
            ranking[ids]=arrays['ranking'];counts[ids]=arrays['counts'];valid_all[ids]=valid;conditions={}
            for spec in specs:
                saved=journal.load('condition_'+spec['key'],key)
                if saved is None or saved[0]['ids']!=ids:raise ValueError('Incomplete causal conditions')
                if not np.array_equal(saved[1]['valid'],valid) or any(saved[1][n].shape!=(len(ids),) or not np.isfinite(saved[1][n][valid]).all() for n in ('scores','drops')):raise ValueError('Causal eligibility/numerical mismatch')
                conditions[spec['key']]=saved
            for slot,(index,record) in enumerate(zip(ids,records)):
                row=rows[index]
                if index in seen or record['sample_id']!=row['sample_id']:raise ValueError('Duplicate/wrong probing sample')
                seen.add(index);responses.append(dict(row,**record));excluded.update([] if valid[slot] else [record['generation_status']])
                causal.append(causal_item(row,record,valid[slot],slot,arrays['scores'][slot],conditions))
                decision_record=meta['records'][slot]
                if decision_record['sample_id']!=row['sample_id']:raise ValueError('Localization identity mismatch')
                for loc in decision_record['localization']:
                    targetmaps=arrays['targetmaps'][loc['map_indices']]
                    if targetmaps.ndim==2:targetmaps=targetmaps[:,None,:]
                    evaluated=evaluate_targets(loc['decisions'],targetmaps,layer_groups=((0,23),));cursor=0
                    for target in evaluated:
                        if target['status']=='eligible':target['map_index']=len(maps);maps.append(targetmaps[cursor,0]);cursor+=1
                    audits.append(dict(sample_id=row['sample_id'],partition=loc['partition'],camera_paths=row['camera_paths'],targets=evaluated))
    if seen!=set(range(count)):raise ValueError('Incomplete probing coverage')
    atomic_jsonl(folder/'responses.jsonl',sorted(responses,key=lambda r:r['eval_id']));atomic_jsonl(folder/'causal.jsonl',sorted(causal,key=lambda r:r['eval_id']));atomic_jsonl(folder/'localization_audit.jsonl',audits)
    atomic_npz(folder/'localization_maps.npz',dict(maps=np.stack(maps).astype('f4') if maps else np.empty((0,1536),dtype='f4')))
    atomic_npz(folder/'original_ranking.npz',dict(ranking=ranking,counts=counts,valid=valid_all))
    summary=dict(top_k=run['policy'].get('causal_top_k',32),questions=count,valid_questions=int(valid_all.sum()),excluded=dict(excluded),localization=aggregate_localization(audits))
    atomic_json(folder/'summary.json',summary)
    names=['probing/'+n for n in ('inputs.jsonl','responses.jsonl','causal.jsonl','localization_audit.jsonl','localization_maps.npz','original_ranking.npz','summary.json')]
    _receipt(root,receipt,fingerprint,names);return names


def _finalize_benchmark(root,run,name):
    from .state import benchmark_store
    store=benchmark_store(root,run,name);receipt=store.folder/'complete.json';file=store.folder/'predictions.jsonl'
    rows=store.finalized_rows() if receipt.exists() else store.complete_rows()
    if len(rows)!=run['policy']['test_count'] or len({r['eval_id'] for r in rows})!=len(rows):raise ValueError('Benchmark prediction coverage mismatch')
    if any(not isinstance(r.get('prediction'),str) or not isinstance(r.get('reference'),str) for r in rows):raise ValueError('Malformed benchmark prediction')
    if receipt.exists():
        value=read_json(receipt)
        if value['fingerprint']!=store.fingerprint or value['predictions_sha256']!=digest(file) or rows!=read_jsonl(file):raise ValueError('Final benchmark predictions corrupt')
    else:
        atomic_jsonl(file,rows);atomic_json(receipt,dict(fingerprint=store.fingerprint,count=len(rows),predictions_sha256=digest(file)))
    return [str(p.relative_to(root)) for p in store.folder.iterdir() if p.is_file() and p.name in ('complete.json','predictions.jsonl','selection.npy','selection.json','timing.json')]


def finalize_results(path):
    root,run=_context(path)
    if verify_numeric(root,run):return read_json(root/'summary.json')
    names=['run.json','inputs.jsonl'];names+=list(_finalize_prompt(root,run));names+=list(_finalize_probing(root,run));names+=['prompt_complete.json','probing_complete.json']
    for name in ('top_k','base'):names+=_finalize_benchmark(root,run,name)
    summary=dict(schema='internvl-sum24-report-v1',policy=run['policy'],identities=run['identities'],measurement='original',probing=read_json(root/'probing'/'summary.json'),benchmark_questions=run['policy']['test_count'])
    atomic_json(root/'summary.json',summary);names.append('summary.json')
    _receipt(root,root/'numeric_complete.json',identity(run['identities']),names);return summary


def inference_statistics(rows,batches,timing=None):
    attempts=sorted({b['timing']['attempt'] for b in batches})
    seconds=sum(b['timing']['seconds'] for b in batches)
    timing=timing or {};continuous=bool(timing.get('continuous'));wall=timing.get('seconds') if continuous else None
    return dict(questions=len(rows),attempts=attempts,committed_batch_seconds=seconds,
        inference_wall_seconds=wall,questions_per_second=len(rows)/wall if wall else None,
        continuous_attempt=continuous,resumed=timing.get('resumed'),peak_vram_bytes=timing.get('peak_vram_bytes'),
        timing_note='Committed batch timings exclude setup and attention production; resumed batches do not define continuous wall time.',
        generated_tokens=sum(r.get('generated_length',0) for r in rows),
        mean_generated_length=sum(r.get('generated_length',0) for r in rows)/len(rows) if rows else None,
        eos_count=sum(r.get('stop_reason')=='eos' for r in rows))


def score_results(path,*,scorer=None):
    root,run=_context(path)
    from .runtime import ensure_idle
    ensure_idle(root);finalize_results(path)
    if (root/'scores_complete.json').exists():_verify(root,root/'scores_complete.json',identity(run['identities']))
    from .state import benchmark_store
    if scorer is None:
        from internvl_benchmark.scoring import score_rows,_identity
        scorer=score_rows;scorer_identity=_identity()
    else:scorer_identity=dict(fixture_scorer=True)
    results=[]
    for name in ('top_k','base'):
        store=benchmark_store(root,run,name);folder=store.folder;policy=dict(predictions_sha256=digest(folder/'predictions.jsonl'),scorer=scorer_identity,report_code=digest(Path(__file__)))
        file=folder/'metrics.json'
        if file.exists() and read_json(file).get('policy')==policy:value=read_json(file)
        else:
            started=time.monotonic();value=dict(policy=policy,result=scorer(read_jsonl(folder/'predictions.jsonl'),expected_count=run['policy']['test_count']),seconds=time.monotonic()-started);atomic_json(file,value)
        inference_file=folder/'inference.json'
        if (folder/'batches').exists():
            batches=[store.load(start) for start in range(0,run['policy']['test_count'],run['policy']['batch_size'])]
            timing=read_json(folder/'timing.json') if (folder/'timing.json').exists() else None
            if timing and timing.get('fingerprint')!=store.fingerprint:raise ValueError('Benchmark timing identity mismatch')
            stats=inference_statistics(read_jsonl(folder/'predictions.jsonl'),batches,timing)
            atomic_json(inference_file,dict(fingerprint=store.fingerprint,predictions_sha256=policy['predictions_sha256'],statistics=stats))
        elif inference_file.exists():
            inference=read_json(inference_file)
            if inference['fingerprint']!=store.fingerprint or inference['predictions_sha256']!=policy['predictions_sha256']:raise ValueError('Inference receipt identity mismatch')
            stats=inference['statistics']
        else:stats=dict(questions=run['policy']['test_count'])
        results.append(dict(configuration=name,**stats,**value['result']['metrics']))
    value=dict(identities=run['identities'],results=results);atomic_json(root/'scores.json',value)
    import csv,io
    from internvl_benchmark.store import _atomic
    output=io.StringIO();fields=list(dict.fromkeys(k for row in results for k in row));writer=csv.DictWriter(output,fieldnames=fields);writer.writeheader();writer.writerows(results)
    _atomic(root/'summary.csv',lambda stream:stream.write(output.getvalue()))
    names=['scores.json','summary.csv']
    for name in ('top_k','base'):
        folder=benchmark_store(root,run,name).folder
        names.extend(str((folder/n).relative_to(root)) for n in ('metrics.json','inference.json') if (folder/n).exists())
    _receipt(root,root/'scores_complete.json',identity(run['identities']),names)
    return value


def _examples(audits,maps):
    output={}
    for partition in PARTITIONS:
        candidates=[]
        for record in sorted(audits,key=lambda r:str(r['sample_id'])):
            if record['partition']!=partition:continue
            for audit in record['targets']:
                if audit['status']=='eligible':candidates.append(dict(sample_id=record['sample_id'],target=audit['target'],matched_span=audit['matched_span'],group_result=audit['group_results'][0],camera_paths=record['camera_paths'],group_map=maps[audit['map_index']]))
        chosen=[]
        for hit in (True,False):
            index=next((i for i,e in enumerate(candidates) if bool(e['group_result']['correct'])==hit),None)
            if index is not None:chosen.append(index)
        chosen += [i for i in range(len(candidates)) if i not in chosen][:3-len(chosen)]
        output[partition]=[candidates[i] for i in chosen]
    return output


def plot_results(path,*,part='all',image_input='',dpi=300):
    if part not in ('prompt','probing','montage','all'):raise ValueError('Unknown plot part')
    root,run=_context(path)
    from .runtime import ensure_idle
    ensure_idle(root);finalize_results(path);from . import plotting
    out=root/'figures';files=[]
    if part in ('prompt','all'):
        with np.load(root/'prompt'/'summary.npz',allow_pickle=False) as data:files+=plotting.plot_prompt(data['visual_mean'],out,dpi=dpi)
    if part in ('probing','all'):
        points=[]
        for r in read_jsonl(root/'probing'/'causal.jsonl'):
            if not r['eligible']:continue
            for s in ('top','bottom'):points.append(dict(strategy=s,comp=r['conditions'][s+'_remove']['drop'],sgap=r['conditions'][s+'_keep']['drop']))
            points.append(dict(strategy='random',**r['random']))
        files+=plotting.plot_causal_scatter(points,out,dpi=dpi);files+=plotting.plot_localization_bars(read_json(root/'probing'/'summary.json')['localization'],out,dpi=dpi)
    if part in ('montage','all'):
        from internvl_analysis.localization import resolve_montage_images
        with np.load(root/'probing'/'localization_maps.npz',allow_pickle=False) as data:examples=_examples(read_jsonl(root/'probing'/'localization_audit.jsonl'),data['maps'])
        images=resolve_montage_images([e for items in examples.values() for e in items],root/'montage_images',image_input=image_input or None)
        for partition,items in examples.items():files+=plotting.plot_montage(items,images,out,partition=partition,dpi=dpi)
    caption=f"Causal Top/Bottom/Random K={run['policy'].get('causal_top_k',32)}. "+'Original FP32 sum across layers 0–23. Mean heads and queries before sum; no image-only renormalization. Causal fixed original answer; negative drops retained; Random averages three repeats. Localization uses one global 1536-token peak and literal phrase binding. Examples are deterministic hit/miss illustrations.'
    out.mkdir(exist_ok=True);(out/'caption.txt').write_text(caption+'\n',encoding='utf-8')
    atomic_json(out/'metadata.json',dict(identities=run['identities'],measurement='original',caption=caption,sources={n:digest(Path(__file__).parent/n) for n in ('reporting.py','plotting.py')},files={p.relative_to(root).as_posix():digest(p) for p in sorted(out.iterdir()) if p.suffix in ('.png','.pdf')}))
    return files


def bundle_results(path):
    root,run=_context(path)
    from .runtime import ensure_idle
    ensure_idle(root);finalize_results(path);receipt=_verify(root,root/'numeric_complete.json',identity(run['identities']));names=set(receipt['files'])|{'numeric_complete.json'}
    if not (root/'scores_complete.json').exists():raise ValueError('Complete corpus scores are required for the final ZIP; run Cell 8 first')
    names.update(_verify(root,root/'scores_complete.json',identity(run['identities']))['files']);names.add('scores_complete.json')
    required={'figures/'+stem+suffix for stem in ('prompt_tokens','prompt_spatial','prompt_histogram','causal_scatter','localization_with_coordinates','localization_without_coordinates') for suffix in ('.png','.pdf')}
    if not (root/'figures'/'metadata.json').exists():raise ValueError('Numeric figures are required for the final ZIP; run Cells 9–10 first (montage is optional)')
    if (root/'provenance.json').exists():names.add('provenance.json')
    if (root/'figures'/'metadata.json').exists():
        meta=read_json(root/'figures'/'metadata.json')
        if meta['identities']!=run['identities']:raise ValueError('Figure identity mismatch')
        if not required.issubset(meta['files']):raise ValueError('Numeric figure pairs are missing; run Cells 9–10 before creating the final ZIP (montage is optional)')
        for name,checksum in meta['files'].items():
            file=_safe(root,name)
            if not file.is_relative_to(root/'figures') or file.suffix not in ('.png','.pdf') or digest(file)!=checksum:raise ValueError('Figure checksum mismatch')
            names.add(name)
        names.update(('figures/metadata.json','figures/caption.txt'))
    archive=root/'internvl_sum24_results.zip';temporary=archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as output,tqdm(total=sum(_safe(root,n).stat().st_size for n in names),desc='ZIP results',unit='B',unit_scale=True) as bar:
        for name in sorted(names):
            with _safe(root,name).open('rb') as source,output.open(name,'w',force_zip64=True) as destination:
                while chunk:=source.read(4*1024*1024):destination.write(chunk);bar.update(len(chunk))
    temporary.replace(archive);atomic_json(archive.with_suffix('.sha256.json'),dict(file=archive.name,sha256=digest(archive)));return archive
