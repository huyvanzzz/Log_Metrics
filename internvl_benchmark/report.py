"""GPU-free corpus scoring, wall-clock accounting and explicit ZIP exports."""
import csv
import inspect
import os
from pathlib import Path
import time
import zipfile

from tqdm.auto import tqdm

from .config import validate_run_policy
from .store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl


def score_rows(rows,expected_count):
    """Use the established caption scorer policy, with metric-stage progress."""
    import math
    from .scoring import _identity, _meteor, _meteor_text
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider
    if len(rows)!=expected_count or len({r['sample_id'] for r in rows})!=expected_count:
        raise ValueError('Corpus scoring requires complete unique predictions')
    gts={r['eval_id']:[r['reference']] for r in rows}
    res={r['eval_id']:[r['prediction']] for r in rows}
    if len(gts)!=expected_count:
        raise ValueError('Duplicate eval IDs in predictions')
    spec=_identity(); values={}
    with tqdm(total=4,desc='Corpus metrics',unit='metric stage') as bar:
        bar.set_postfix_str('BLEU-1–4')
        bleu,_=Bleu(4).compute_score(gts,res)
        values.update({f'BLEU-{i+1}':float(v) for i,v in enumerate(bleu)})
        bar.update(1);bar.set_postfix_str('METEOR (Java)')
        values['METEOR']=float(_meteor(gts,res,spec));bar.update(1)
        bar.set_postfix_str('ROUGE-L')
        values['ROUGE-L']=float(Rouge().compute_score(gts,res)[0]);bar.update(1)
        bar.set_postfix_str('CIDEr')
        values['CIDEr']=float(Cider().compute_score(gts,res)[0]);bar.update(1)
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError('Nonfinite corpus metric')
    return dict(metrics=values,metrics_display={k:round(v*100,6) for k,v in values.items()},
        scoring_identity=spec,diagnostics=dict(prediction_count=len(rows),
        empty_prediction_count=sum(not r['prediction'] for r in rows),
        meteor_sanitized_reference_count=sum(_meteor_text(r['reference'])!=r['reference'] for r in rows)))


def _config_timing(root,name):
    attempts={rank:[read_json(p) for p in sorted((root/'attempts'/name/f'gpu{rank}').glob('*.json'))]
              for rank in range(2)}
    gate=root/'commands'/f'{name}.json'
    clean=all(len(v)==1 and v[0].get('clean') and not v[0].get('resumed')
              and v[0].get('finished_at') is not None for v in attempts.values())
    elapsed=None
    if clean:
        starts=[v[0].get('controller_started_at') for v in attempts.values()]
        if all(t is not None for t in starts) and starts[0]==starts[1]:
            controller_start=starts[0]
        elif all(t is None for t in starts) and gate.is_file():
            controller_start=read_json(gate)['started_at']
        else:
            clean=False
    if clean:
        elapsed=max(v[0]['finished_at'] for v in attempts.values())-controller_start
        if elapsed<=0:raise ValueError('Invalid controller timing boundaries')
    return dict(clean_uninterrupted=clean,wall_seconds=elapsed,attempts=attempts,
                timing_note='Controller start gate to last GPU completion; not sum of GPU elapsed times.'
                if clean else 'Resumed or incomplete timing; no uninterrupted wall-time claim.')


def _assert_idle(root):
    from .runtime import pid_alive
    for p in root.glob('worker[01].json'):
        record=read_json(p)
        status=root/'status'/f"gpu{record['rank']}.json"
        if pid_alive(record['pid']) and (not status.exists() or read_json(status).get('state')!='done'):
            raise RuntimeError('Wait for benchmark workers before scoring or ZIP')


def report_run(config_path,*,score_fn=None):
    from .runtime import committed_batches
    config=validate_run_policy(read_json(config_path));root=Path(config['output']);_assert_idle(root)
    expected_inputs=config.get('measurement',{}).get('inputs_sha256')
    if expected_inputs and digest(config['artifacts']['inputs_file'])!=expected_inputs:
        raise ValueError('Prepared inputs mapping checksum mismatch')
    rows=read_jsonl(config['artifacts']['inputs_file'])
    if len(rows)!=config['count']:raise ValueError('Input coverage mismatch')
    score_fn=score_fn or score_rows
    if score_fn is score_rows:
        from .scoring import _identity
        scorer_identity=_identity()
    else:
        scorer_identity={'fixture':getattr(score_fn,'__name__','injected')}
    scoring_fingerprint=identity(dict(scorer=scorer_identity,
        implementation=inspect.getsource(score_fn),
        shared_scorer_sha256=digest(Path(__file__).with_name('scoring.py'))))
    summary=dict(model='OpenGVLab/InternVL2_5-2B',fingerprint=config['fingerprint'],
        source_commit=config.get('source_commit'),top_k=config.get('top_k'),count=len(rows),configs={},
        interpretation='Pretrained checkpoint with reference-derived forced output lengths; timing experiment, not natural-EOS accuracy.')
    for name in config['configs']:
        batches=[b for rank in range(2) for b in committed_batches(config,rank,name,rows)]
        predictions=[r for b in batches for r in b['predictions']]
        predictions.sort(key=lambda r:r['row_index'])
        if len(predictions)!=len(rows) or [r['row_index'] for r in predictions]!=list(range(len(rows))):
            raise ValueError(f'{name}: incomplete or duplicate predictions')
        merged=[]
        for source,prediction in zip(rows,predictions):
            if (source['sample_id']!=prediction['sample_id'] or source['quota']!=prediction['quota']
                or len(prediction['generated_ids'])!=source['quota'] or prediction['generated_ids'][-1]!=92542):
                raise ValueError(f'{name}: sample/quota/EOS mismatch')
            merged.append(dict(prediction,eval_id=source['eval_id'],reference=source['answer']))
        target=root/'predictions'/f'{name}.jsonl'
        atomic_jsonl(target,merged)
        sha=digest(target);metric_path=root/'metrics'/f'{name}.json'
        previous=read_json(metric_path) if metric_path.exists() else {}
        if previous.get('predictions_sha256')==sha and previous.get('scoring_fingerprint')==scoring_fingerprint:
            scored=previous
        else:
            print(f'Scoring {name}: {len(merged)} complete predictions',flush=True)
            started=time.perf_counter();scored=score_fn(merged,expected_count=len(rows))
            scored.update(elapsed_seconds=time.perf_counter()-started,predictions_sha256=sha,
                          scoring_fingerprint=scoring_fingerprint)
            atomic_json(metric_path,scored)
        timing=_config_timing(root,name)
        timing['memory']={str(rank):read_json(root/'memory'/name/f'gpu{rank}.json') for rank in range(2)
                          if (root/'memory'/name/f'gpu{rank}.json').is_file()}
        timing.update(count=len(merged),useful_quota_tokens=sum(r['quota'] for r in rows),
            padded_token_slots=sum(len(b['predictions'])*b['workload'] for b in batches),
            generation_iterations=sum(b['workload'] for b in batches),metrics=scored['metrics'],
            scoring_seconds=scored['elapsed_seconds'])
        if timing['wall_seconds']:
            timing['samples_per_second']=len(rows)/timing['wall_seconds']
            timing['useful_tokens_per_second']=timing['useful_quota_tokens']/timing['wall_seconds']
        summary['configs'][name]=timing
    for name,path in [('setup',root/'setup_timing.json'),('workflow',root/'workflow_timing.json')]:
        if path.exists():summary[name]=read_json(path)
    summary['worker_setup']={str(rank):read_json(root/'worker_load'/f'gpu{rank}.json') for rank in range(2)
                            if (root/'worker_load'/f'gpu{rank}.json').is_file()}
    summary['warmup']={name:{str(rank):read_json(root/'warmup'/name/f'gpu{rank}.json') for rank in range(2)
                            if (root/'warmup'/name/f'gpu{rank}.json').is_file()} for name in config['configs']}
    clean=all(v['clean_uninterrupted'] for v in summary['configs'].values())
    if clean:
        summary['base_to_top_k_wall_speedup']=summary['configs']['base']['wall_seconds']/summary['configs']['top_k']['wall_seconds']
    # Report observed workflow duration separately from configuration-loop time.
    # Component sum excludes the notebook's manual delay before launching workers.
    workflow=summary.get('workflow',{})
    launch=workflow.get('benchmark_launch_at')
    finished=[v[-1].get('finished_at') for conf in summary['configs'].values()
              for v in conf['attempts'].values() if v]
    if clean and launch and finished and all(t is not None for t in finished):
        validation=summary.get('setup',{}).get('cache_validation_seconds',0)
        common=summary.get('setup',{}).get('artifact_input_preparation',{}).get('elapsed_seconds',0)
        worker_wall=max(finished)-launch
        workflow.update(workers_wall_seconds=worker_wall,
            total_test_component_seconds=common+validation+worker_wall+sum(v['scoring_seconds'] for v in summary['configs'].values()),
            component_note='Preparation + cache validation + worker wall time (includes load/preflight/warm-up/barriers) + corpus scoring; excludes image/cache building and ZIP.')
        summary['workflow']=workflow
    atomic_json(root/'summary.json',summary)
    columns=['config','count','clean_uninterrupted','wall_seconds','useful_quota_tokens','padded_token_slots',
             'generation_iterations','scoring_seconds']+list(next(iter(summary['configs'].values()))['metrics'])
    with (root/'summary.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for name,value in summary['configs'].items():
            writer.writerow(dict({k:value.get(k) for k in columns if k!='config'},config=name,**value['metrics']))
    (root/'README.md').write_text(
        f"InternVL2.5-2B Base versus fixed random Top-{config.get('top_k', 'unknown')}, FP16, batch 16/GPU.\n"
        'Reference-derived quota includes final chat EOS, capped at 512. Predictions are not natural-EOS generation.\n'
        'Timing excludes cache construction, warm-up and preflight. Resume timings are attempt segments.\n'
        'Keep the entire output directory for partial-session resume; results ZIP is the completed export.\n',encoding='utf-8')
    files=['summary.json','summary.csv','README.md']+[f'{kind}/{n}.{suffix}' for n in config['configs']
           for kind,suffix in [('predictions','jsonl'),('metrics','json')]]
    atomic_json(root/'results_manifest.json',dict(complete=True,fingerprint=config['fingerprint'],
                files={name:digest(root/name) for name in files}))
    return summary


def zip_files(directory,names,target):
    directory=Path(directory);target=Path(target)
    names=list(dict.fromkeys(names))
    for name in names:
        p=Path(name)
        if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe ZIP member')
        if not (directory/p).is_file():raise FileNotFoundError(directory/p)
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name(target.name+'.tmp')
    total=sum((directory/name).stat().st_size for name in names)
    try:
        with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive, \
             tqdm(total=total,desc=f'ZIP {target.name}',unit='B',unit_scale=True) as bar:
            for name in names:
                with (directory/name).open('rb') as source,archive.open(name,'w',force_zip64=True) as dest:
                    for chunk in iter(lambda:source.read(4*1024*1024),b''):
                        dest.write(chunk);bar.update(len(chunk))
        with temporary.open('r+b') as stream:os.fsync(stream.fileno())
        os.replace(temporary,target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def zip_cache(receipt,target):
    from .cache import open_cache
    reader=open_cache(receipt)
    return zip_files(reader.path,['projected.npy','index.json','manifest.json','README.md'],target)


def zip_results(config_path):
    config=validate_run_policy(read_json(config_path));root=Path(config['output']);_assert_idle(root)
    manifest=read_json(root/'results_manifest.json')
    if not manifest.get('complete') or manifest['fingerprint']!=config['fingerprint']:
        raise ValueError('Results are not complete')
    for name,sha in manifest['files'].items():
        if digest(root/name)!=sha:raise ValueError(f'Export checksum mismatch: {name}')
    names=list(manifest['files'])+['results_manifest.json']
    # Inputs contain immutable prompt IDs, reference quotas and stable selections.
    inputs=root/'prepared_inputs.jsonl'
    source=Path(config['artifacts']['inputs_file'])
    expected_inputs=config.get('measurement',{}).get('inputs_sha256')
    if expected_inputs and digest(source)!=expected_inputs:
        raise ValueError('Prepared inputs mapping checksum mismatch')
    if inputs!=source:
        import shutil
        shutil.copyfile(source,inputs)
    names.append('prepared_inputs.jsonl')
    provenance=root/'provenance.json'
    atomic_json(provenance,dict(fingerprint=config['fingerprint'],source_commit=config.get('source_commit'),
        source_sha256=config.get('source_sha256'),identity=config.get('measurement',{}),
        inputs_sha256=digest(inputs)))
    names.append('provenance.json')
    for folder in ('preflight','attempts','commands','gates','memory','warmup','worker_load'):
        names.extend(p.relative_to(root).as_posix() for p in sorted((root/folder).rglob('*.json')))
    archive_manifest=root/'archive_manifest.json'
    atomic_json(archive_manifest,dict(complete=True,fingerprint=config['fingerprint'],
                                    files={name:digest(root/name) for name in names}))
    names.append(archive_manifest.name)
    started=time.perf_counter()
    result=zip_files(root,names,root/'internvl2_5_2b_results.zip')
    atomic_json(root/'results_zip.json',dict(path=result.name,sha256=digest(result),
                                           elapsed_seconds=time.perf_counter()-started))
    return result
