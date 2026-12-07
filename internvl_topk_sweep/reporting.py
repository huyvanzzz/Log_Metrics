"""CPU-only reports and archives, independent of external model/cache paths."""
import csv
from collections import Counter
import io
import math
from pathlib import Path
import time
import zipfile
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,digest,identity
from .state import read_run,BatchStore,safe_path


def _read_receipt(path, label):
    value=read_json(path)
    if not isinstance(value,dict):raise ValueError(f'{label} checksum receipt malformed')
    payload={k:v for k,v in value.items() if k!='sha256'}
    try:actual=identity(payload)
    except (TypeError,ValueError) as exc:raise ValueError(f'{label} checksum payload invalid') from exc
    if value.get('sha256')!=actual:raise ValueError(f'{label} checksum mismatch')
    return value


def _write_receipt(path, payload):
    atomic_json(path,dict(payload,sha256=identity(payload)))


def _number(value):
    return type(value) in (int,float) and math.isfinite(value)


def _scorer_identity():
    from internvl_benchmark.scoring import _identity
    root=Path(__file__).resolve().parents[1]
    return dict(_identity(),implementation={name:digest(root/name) for name in
                ('internvl_benchmark/report.py','internvl_benchmark/scoring.py')})


def _validate_metrics(value):
    if not isinstance(value,dict) or not isinstance(value.get('policy'),dict) or not _number(value.get('seconds')) or value['seconds']<0:
        raise ValueError('Malformed metric receipt')
    result=value.get('result')
    metrics=result.get('metrics') if isinstance(result,dict) else None
    if not isinstance(metrics,dict) or not metrics or any(not isinstance(k,str) or not k or not _number(v) or v<0 for k,v in metrics.items()):
        raise ValueError('Malformed or nonfinite metric values')
    policy=value['policy']
    if set(policy)!={'predictions_sha256','scorer','report_code'} or not isinstance(policy['scorer'],dict):raise ValueError('Malformed metric policy')
    if not policy['scorer'].get('fixture_scorer'):
        from internvl_benchmark.scoring import METRICS
        if set(metrics)!=set(METRICS):raise ValueError('Incomplete corpus metric schema')
    reserved={'name','layer','k','batch_size','questions','inference_wall_seconds','committed_batch_seconds','attempts','continuous_attempt','questions_per_second','generated_tokens','mean_generated_length','eos_count','peak_vram_bytes','stop_reason_counts','known_peak_vram_bytes','missing_timing_attempts'}
    if reserved & metrics.keys():raise ValueError('Metric names conflict with inference statistics')


def _validate_inference(value,store,predictions_sha256):
    if value.get('fingerprint')!=store.fingerprint or value.get('predictions_sha256')!=predictions_sha256:raise ValueError('Saved timing identity differs')
    stats=value.get('statistics')
    if not isinstance(stats,dict) or stats.get('name')!=store.name or stats.get('layer')!=store.layer or stats.get('k')!=store.k or stats.get('questions')!=store.count or stats.get('batch_size')!=store.batch:
        raise ValueError('Malformed inference statistics identity')
    for key in ('committed_batch_seconds','generated_tokens','mean_generated_length','eos_count'):
        if not _number(stats.get(key)) or stats[key]<0:raise ValueError('Malformed or nonfinite inference statistics')
    for key in ('inference_wall_seconds','questions_per_second','peak_vram_bytes','known_peak_vram_bytes'):
        if key not in stats or (stats[key] is not None and (not _number(stats[key]) or stats[key]<0)):raise ValueError('Malformed or nonfinite inference statistics')
    if type(stats.get('continuous_attempt')) is not bool or not isinstance(stats.get('attempts'),list) or any(not isinstance(a,str) for a in stats['attempts']):
        raise ValueError('Malformed inference attempt statistics')
    reasons=stats.get('stop_reason_counts')
    if not isinstance(reasons,dict) or any(not isinstance(k,str) or type(v) is not int or v<0 for k,v in reasons.items()) or sum(reasons.values())!=store.count:raise ValueError('Malformed stop reason statistics')
    missing=stats.get('missing_timing_attempts')
    if not isinstance(missing,list) or any(not isinstance(a,str) for a in missing) or not set(missing)<=set(stats['attempts']):raise ValueError('Malformed missing timing attempts')
    if missing and stats['peak_vram_bytes'] is not None:raise ValueError('Unknown prior peak must not be reported as a measured peak')
    for key in ('questions','batch_size','generated_tokens','eos_count'):
        if type(stats.get(key)) is not int:raise ValueError('Malformed integer inference statistics')


def _context(path,layers=None):
    root=Path(path).resolve().parent;run=read_run(root)
    # Do not compete with production generation, even when a subset is complete.
    from .runtime import ensure_idle
    ensure_idle(root)
    chosen=run['experiment']['configs']
    if layers is not None and layers != run['experiment']['layer_ids']:raise ValueError('Reporting requires all configs')
    for method in chosen:
        store=BatchStore(root,run,method)
        from internvl_topk_benchmark.data import read_selection
        read_selection(store.folder,store.count,store.k)
        if (store.folder/'complete.json').exists():store.finalized_rows()
        else:store.complete_rows()
    return root,run,chosen


def finalize_results(path,*,layers=None):
    root,run,chosen=_context(path,layers);result=[]
    for layer in tqdm(chosen,desc='Verify full-test coverage',unit='config'):
        store=BatchStore(root,run,layer)
        rows=store.finalized_rows() if (store.folder/'complete.json').exists() else store.complete_rows()
        if len(rows)!=run['experiment']['count'] or len({r['eval_id'] for r in rows})!=len(rows):raise ValueError('Prediction coverage mismatch')
        for row in rows:
            if not isinstance(row.get('prediction'),str) or not isinstance(row.get('reference'),str):raise ValueError('Malformed predictions')
        file=store.folder/'predictions.jsonl'
        if (store.folder/'complete.json').exists():
            receipt=read_json(store.folder/'complete.json')
            if receipt['fingerprint']!=store.fingerprint or digest(file)!=receipt['predictions_sha256'] or read_jsonl(file)!=rows:raise ValueError('Final predictions corrupt')
        else:
            atomic_jsonl(file,rows)
            atomic_json(store.folder/'complete.json',dict(fingerprint=store.fingerprint,count=len(rows),predictions_sha256=digest(file)))
        result.append(dict(name=store.name,layer=store.layer,k=store.k,count=len(rows)))
    return result


def score_results(path,*,layers=None,scorer=None):
    root,run,chosen=_context(path,layers);finalize_results(path)
    if scorer is None:
        from internvl_benchmark.report import score_rows
        scorer=score_rows;score_identity=_scorer_identity()
    else:score_identity=dict(fixture_scorer=True)
    summary=[]
    for layer in tqdm(chosen,desc='Corpus scoring',unit='config'):
        store=BatchStore(root,run,layer);folder=store.folder
        policy=dict(predictions_sha256=digest(folder/'predictions.jsonl'),scorer=score_identity,report_code=digest(Path(__file__)))
        metrics_file=folder/'metrics.json'
        value=None
        if metrics_file.exists():
            cached=_read_receipt(metrics_file,'Metrics');_validate_metrics(cached)
            if cached['policy']==policy:value=cached
            elif cached['policy']['predictions_sha256']!=policy['predictions_sha256']:raise ValueError('Metric prediction identity differs')
        if value is None:
            started=time.monotonic();value=dict(policy=policy,result=scorer(read_jsonl(folder/'predictions.jsonl'),expected_count=run['experiment']['count']),seconds=time.monotonic()-started)
            _validate_metrics(value);_write_receipt(metrics_file,value)
        saved=None
        if (folder/'inference.json').exists():
            saved=_read_receipt(folder/'inference.json','Inference')
            _validate_inference(saved,store,policy['predictions_sha256'])
        batches=[store.load(i) for i in range(0,run['experiment']['count'],run['experiment']['batch_size'])] if (folder/'batches').exists() else []
        if not batches and saved is None:raise ValueError('Portable results require saved timing receipt')
        batch_attempts={v['timing']['attempt'] for v in batches}
        batch_times=[]
        for batch in batches:
            seconds_value=batch['timing']['seconds']
            if not _number(seconds_value) or seconds_value<0:raise ValueError('Invalid committed batch timing')
            batch_times.append(seconds_value)
        seconds=sum(batch_times);predictions=read_jsonl(folder/'predictions.jsonl')
        timing_paths=sorted((root/'attempts').glob(f'*/timing_{store.name}.json'))
        timing_records=[read_json(p) for p in timing_paths]
        timing_attempts={p.parent.name for p in timing_paths}
        attempts=sorted(batch_attempts|timing_attempts)
        missing=sorted(batch_attempts-timing_attempts)
        for record in timing_records:
            if record.get('name')!=store.name or record.get('layer')!=store.layer or record.get('k')!=store.k or not _number(record.get('seconds')) or record['seconds']<0 or not _number(record.get('peak_vram_bytes')) or record['peak_vram_bytes']<0:raise ValueError('Invalid worker timing')
        uninterrupted=len(attempts)==1 and len(timing_records)==1 and not timing_records[0].get('resumed',False)
        elapsed=timing_records[0]['seconds'] if uninterrupted else None
        known_peak=max((v['peak_vram_bytes'] for v in timing_records),default=None)
        peak=None if missing else known_peak
        item=dict(name=store.name,layer=store.layer,k=store.k,batch_size=run['experiment']['batch_size'],questions=len(predictions),
            inference_wall_seconds=elapsed,committed_batch_seconds=seconds,attempts=attempts,continuous_attempt=uninterrupted,
            questions_per_second=len(predictions)/elapsed if elapsed else None,
            generated_tokens=sum(r['generated_length'] for r in predictions),mean_generated_length=sum(r['generated_length'] for r in predictions)/len(predictions),
            stop_reason_counts=dict(Counter(r['stop_reason'] for r in predictions)),eos_count=sum(r['stop_reason']=='eos' for r in predictions),peak_vram_bytes=peak,
            known_peak_vram_bytes=known_peak,missing_timing_attempts=missing,**value['result']['metrics'])
        if batches:
            receipt=dict(fingerprint=store.fingerprint,predictions_sha256=policy['predictions_sha256'],statistics=item)
            _validate_inference(receipt,store,policy['predictions_sha256'])
            _write_receipt(folder/'inference.json',receipt)
        elif saved is not None:
            item=dict(saved['statistics'],**value['result']['metrics'])
        summary.append(item)
    key=identity(dict(layers=chosen,fingerprint=run['fingerprint']))[:16];folder=root/'reports'/key
    info=dict(configs=chosen,fingerprint=run['fingerprint'],results=summary,timing_note='Offline attention export and selection preparation excluded; production wall time includes cache reads and generation. Resumed attempts have no continuous wall benchmark. Parallel GPU/config times are never summed as experiment wall time.')
    atomic_json(folder/'summary.json',info)
    output=io.StringIO();writer=csv.DictWriter(output,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    from internvl_benchmark.store import _atomic
    _atomic(folder/'summary.csv',lambda f:f.write(output.getvalue()))
    atomic_json(root/'latest_report.json',dict(directory=str(folder.relative_to(root)),configs=chosen))
    return info


def bundle_results(path):
    root,run,_=_context(path,None);latest=read_json(root/'latest_report.json')
    folder=safe_path(root,latest['directory']);chosen=latest['configs']
    if chosen!=run['experiment']['configs']:raise ValueError('Report config request mismatch')
    finalize_results(path)
    if read_json(folder/'summary.json')['fingerprint']!=run['fingerprint']:raise ValueError('Report identity mismatch')
    names={'run.json','inputs.jsonl','latest_report.json'}
    # Archive its own request; never let a later schedule redefine which configs this report contains.
    atomic_json(folder/'request.json',dict(configs=chosen))
    atomic_json(root/'requested.json',dict(configs=chosen,mode='report'))
    names.add('requested.json')
    names.update(str((folder/n).relative_to(root)) for n in ('summary.json','summary.csv','request.json'))
    for layer in chosen:
        config=root/'configs'/layer['name']
        metrics=_read_receipt(config/'metrics.json','Metrics');_validate_metrics(metrics)
        prediction_hash=digest(config/'predictions.jsonl')
        if metrics['policy']['predictions_sha256']!=prediction_hash:raise ValueError('Metric prediction identity differs')
        saved=_read_receipt(config/'inference.json','Inference')
        _validate_inference(saved,BatchStore(root,run,layer),prediction_hash)
        for name in ('selection.npy','selection.json','predictions.jsonl','complete.json','metrics.json','inference.json'):
            names.add(str((config/name).relative_to(root)))
    if (root/'provenance.json').exists():names.add('provenance.json')
    for p in (root/'attempts').glob('*/*.json'):
        if p.name.startswith('timing_'):names.add(str(p.relative_to(root)))
    # Batch journals are intentionally omitted: ZIP is a completed result, not partial-resume state.
    hashes={n:digest(safe_path(root,n)) for n in sorted(names)}
    atomic_json(folder/'files.json',dict(files=hashes))
    names.add(str((folder/'files.json').relative_to(root)))
    destination=root/f'internvl_topk_sweep_{folder.name}_results.zip';temporary=destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive,tqdm(total=sum(safe_path(root,n).stat().st_size for n in names),desc='ZIP results',unit='B',unit_scale=True) as bar:
        for name in sorted(names):
            with safe_path(root,name).open('rb') as src,archive.open(name,'w',force_zip64=True) as dst:
                while block:=src.read(4*1024**2):dst.write(block);bar.update(len(block))
    temporary.replace(destination);return destination
