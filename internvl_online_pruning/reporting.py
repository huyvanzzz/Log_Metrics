"""CPU-only reports and archives, independent of external model/cache paths."""
import csv
import io
import math
from pathlib import Path
import time
import zipfile
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,digest,identity
from .config import config_name,METHODS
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
    reserved={'method','batch_size','questions','inference_wall_seconds','committed_batch_seconds','attempts','continuous_attempt','questions_per_second','generated_tokens','mean_generated_length','eos_count','peak_vram_bytes'}
    if reserved & metrics.keys():raise ValueError('Metric names conflict with inference statistics')


def _validate_inference(value,store,predictions_sha256):
    if value.get('fingerprint')!=store.fingerprint or value.get('predictions_sha256')!=predictions_sha256:raise ValueError('Saved timing identity differs')
    stats=value.get('statistics')
    if not isinstance(stats,dict) or stats.get('method')!=store.method or stats.get('questions')!=store.count or stats.get('batch_size')!=store.batch:
        raise ValueError('Malformed inference statistics identity')
    for key in ('committed_batch_seconds','generated_tokens','mean_generated_length','eos_count','peak_vram_bytes'):
        if not _number(stats.get(key)) or stats[key]<0:raise ValueError('Malformed or nonfinite inference statistics')
    for key in ('inference_wall_seconds','questions_per_second'):
        if key not in stats or (stats[key] is not None and (not _number(stats[key]) or stats[key]<0)):raise ValueError('Malformed or nonfinite inference statistics')
    if type(stats.get('continuous_attempt')) is not bool or not isinstance(stats.get('attempts'),list) or any(not isinstance(a,str) for a in stats['attempts']):
        raise ValueError('Malformed inference attempt statistics')
    for key in ('questions','batch_size','generated_tokens','eos_count','peak_vram_bytes'):
        if type(stats.get(key)) is not int:raise ValueError('Malformed integer inference statistics')


def _context(path,layers):
    root=Path(path).resolve().parent;run=read_run(root)
    # Do not compete with production generation, even when a subset is complete.
    from .runtime import ensure_idle
    ensure_idle(root)
    chosen=[m['name'] for m in METHODS]
    for method in chosen:
        store=BatchStore(root,run,method)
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
        atomic_jsonl(store.folder/'stages.jsonl',[dict(sample_id=r['sample_id'],eval_id=r['eval_id'],stages=r['stages']) for r in rows])
        result.append(dict(method=layer,count=len(rows)))
    return result


def score_results(path,*,layers=None,scorer=None):
    root,run,chosen=_context(path,layers);finalize_results(path,layers=chosen)
    if scorer is None:
        from internvl_benchmark.report import score_rows
        from internvl_benchmark.scoring import _identity
        scorer=score_rows;score_identity=_identity()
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
            elif cached['policy']['scorer']==policy['scorer']:raise ValueError('Metric report code identity differs')
        if value is None:
            started=time.monotonic();value=dict(policy=policy,result=scorer(read_jsonl(folder/'predictions.jsonl'),expected_count=run['experiment']['count']),seconds=time.monotonic()-started)
            _validate_metrics(value);_write_receipt(metrics_file,value)
        saved=None
        if (folder/'inference.json').exists():
            saved=_read_receipt(folder/'inference.json','Inference')
            _validate_inference(saved,store,policy['predictions_sha256'])
        batches=[store.load(i) for i in range(0,run['experiment']['count'],run['experiment']['batch_size'])] if (folder/'batches').exists() else []
        attempts=sorted({v['timing']['attempt'] for v in batches})
        batch_times=[]
        for batch in batches:
            timing=folder/'attempts'/f'{batch["timing"]["attempt"]}-{batch["start"]:06d}.json'
            batch_times.append(read_json(timing)['seconds'] if timing.exists() else batch['timing']['seconds'])
        seconds=sum(batch_times);predictions=read_jsonl(folder/'predictions.jsonl')
        timing_records=[]
        for attempt in attempts:
            attempt_dir=root/'attempts'/attempt
            timing_records.extend(read_json(p) for p in attempt_dir.glob(f'timing*_{layer}.json'))
        uninterrupted=len(attempts)==1 and len(timing_records)==1 and not timing_records[0].get('resumed',False)
        elapsed=timing_records[0]['seconds'] if uninterrupted else None
        peak=max((v.get('peak_vram_bytes') or 0 for v in timing_records),default=0)
        item=dict(method=layer,batch_size=run['experiment']['batch_size'],questions=len(predictions),
            inference_wall_seconds=elapsed,committed_batch_seconds=seconds,attempts=attempts,continuous_attempt=uninterrupted,
            questions_per_second=len(predictions)/elapsed if elapsed else None,
            generated_tokens=sum(r['generated_length'] for r in predictions),mean_generated_length=sum(r['generated_length'] for r in predictions)/len(predictions),
            eos_count=sum(r['stop_reason']=='eos' for r in predictions),peak_vram_bytes=peak,**value['result']['metrics'])
        if batches:
            receipt=dict(fingerprint=store.fingerprint,predictions_sha256=policy['predictions_sha256'],statistics=item)
            _validate_inference(receipt,store,policy['predictions_sha256'])
            _write_receipt(folder/'inference.json',receipt)
        elif saved is not None:
            item=dict(saved['statistics'],**value['result']['metrics'])
        summary.append(item)
    key=identity(dict(layers=chosen,fingerprint=run['fingerprint']))[:16];folder=root/'reports'/key
    info=dict(configs=chosen,fingerprint=run['fingerprint'],results=summary,timing_note='Online selection and cache reads included in production wall time; resumed attempts are not a continuous benchmark.')
    atomic_json(folder/'summary.json',info)
    output=io.StringIO();writer=csv.DictWriter(output,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    from internvl_benchmark.store import _atomic
    _atomic(folder/'summary.csv',lambda f:f.write(output.getvalue()))
    atomic_json(root/'latest_report.json',dict(directory=str(folder.relative_to(root)),layers=chosen))
    return info


def bundle_results(path):
    root,run,_=_context(path,None);latest=read_json(root/'latest_report.json')
    folder=safe_path(root,latest['directory']);chosen=latest['layers'];finalize_results(path,layers=chosen)
    if read_json(folder/'summary.json')['fingerprint']!=run['fingerprint']:raise ValueError('Report identity mismatch')
    names={'run.json','inputs.jsonl','latest_report.json'}
    # Archive its own request; never let a later schedule redefine which configs this report contains.
    atomic_json(folder/'request.json',dict(layers=chosen))
    atomic_json(root/'requested.json',dict(layers=chosen,mode='report'))
    names.add('requested.json')
    names.update(str((folder/n).relative_to(root)) for n in ('summary.json','summary.csv','request.json'))
    for layer in chosen:
        config=root/'configs'/config_name(layer)
        metrics=_read_receipt(config/'metrics.json','Metrics');_validate_metrics(metrics)
        prediction_hash=digest(config/'predictions.jsonl')
        if metrics['policy']['predictions_sha256']!=prediction_hash:raise ValueError('Metric prediction identity differs')
        saved=_read_receipt(config/'inference.json','Inference')
        _validate_inference(saved,BatchStore(root,run,layer),prediction_hash)
        for name in ('predictions.jsonl','stages.jsonl','complete.json','metrics.json','inference.json'):
            names.add(str((config/name).relative_to(root)))
    if (root/'provenance.json').exists():names.add('provenance.json')
    for p in (root/'attempts').glob('*/*.json'):
        if p.name.startswith(('environment','preflight','timing')) or p.name=='schedule.json':names.add(str(p.relative_to(root)))
    # Batch journals are intentionally omitted: ZIP is a completed result, not partial-resume state.
    hashes={n:digest(safe_path(root,n)) for n in sorted(names)}
    atomic_json(folder/'files.json',dict(files=hashes))
    names.add(str((folder/'files.json').relative_to(root)))
    destination=root/f'internvl_online_pruning_{folder.name}_results.zip';temporary=destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive,tqdm(total=sum(safe_path(root,n).stat().st_size for n in names),desc='ZIP results',unit='B',unit_scale=True) as bar:
        for name in sorted(names):
            with safe_path(root,name).open('rb') as src,archive.open(name,'w',force_zip64=True) as dst:
                while block:=src.read(4*1024**2):dst.write(block);bar.update(len(block))
    temporary.replace(destination);return destination
