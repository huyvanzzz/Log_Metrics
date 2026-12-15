"""CPU-only reports and archives, independent of external model/cache paths."""
import csv
import io
from pathlib import Path
import time
import zipfile
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from .config import DEFAULT_RELEVANCE_SIGN, config_name, layer_tag, validate_options
from .data import read_selection
from .state import BatchStore, read_run, safe_path


def _context(path, layers):
    root = Path(path).resolve().parent
    run = read_run(root)
    from .runtime import ensure_idle

    ensure_idle(root)
    chosen = list(layers) if layers else read_json(root / 'requested.json')['layers']
    chosen, _, _, _ = validate_options(
        chosen,
        run['experiment']['k'],
        run['experiment']['batch_size'],
        run['experiment'].get('relevance_sign', DEFAULT_RELEVANCE_SIGN),
    )
    return root, run, chosen


def finalize_results(path, *, layers=None):
    root, run, chosen = _context(path, layers)
    result = []
    for layer in tqdm(chosen, desc='Verify full-test coverage', unit='config'):
        store = BatchStore(root, run, layer)
        rows = store.finalized_rows() if (store.folder / 'complete.json').exists() else store.complete_rows()
        if len(rows) != run['experiment']['count'] or len({r['eval_id'] for r in rows}) != len(rows):
            raise ValueError('Prediction coverage mismatch')
        read_selection(store.folder, len(rows), run['experiment']['k'])
        for row in rows:
            if not isinstance(row.get('prediction'), str) or not isinstance(row.get('reference'), str):
                raise ValueError('Malformed predictions')
        file = store.folder / 'predictions.jsonl'
        if (store.folder / 'complete.json').exists():
            receipt = read_json(store.folder / 'complete.json')
            if (
                receipt['fingerprint'] != store.fingerprint
                or digest(file) != receipt['predictions_sha256']
                or read_jsonl(file) != rows
            ):
                raise ValueError('Final predictions corrupt')
        else:
            atomic_jsonl(file, rows)
            atomic_json(
                store.folder / 'complete.json',
                dict(fingerprint=store.fingerprint, count=len(rows), predictions_sha256=digest(file)),
            )
        result.append(dict(layer=layer, count=len(rows)))
    return result


def score_results(path, *, layers=None, scorer=None):
    root, run, chosen = _context(path, layers)
    finalize_results(path, layers=chosen)
    if scorer is None:
        from internvl_benchmark.scoring import _identity, score_rows

        scorer = score_rows
        score_identity = _identity()
    else:
        score_identity = dict(fixture_scorer=True)
    summary = []
    for layer in tqdm(chosen, desc='Corpus scoring', unit='config'):
        store = BatchStore(root, run, layer)
        folder = store.folder
        policy = dict(
            predictions_sha256=digest(folder / 'predictions.jsonl'),
            scorer=score_identity,
            report_code=digest(Path(__file__)),
        )
        metrics_file = folder / 'metrics.json'
        if metrics_file.exists() and read_json(metrics_file).get('policy') == policy:
            value = read_json(metrics_file)
        else:
            started = time.monotonic()
            value = dict(
                policy=policy,
                result=scorer(read_jsonl(folder / 'predictions.jsonl'), expected_count=run['experiment']['count']),
                seconds=time.monotonic() - started,
            )
            atomic_json(metrics_file, value)

        batches = (
            [store.load(i) for i in range(0, run['experiment']['count'], run['experiment']['batch_size'])]
            if (folder / 'batches').exists()
            else []
        )
        attempts = sorted({v['timing']['attempt'] for v in batches})
        batch_times = []
        for batch in batches:
            timing = folder / 'attempts' / f'{batch["timing"]["attempt"]}-{batch["start"]:06d}.json'
            batch_times.append(read_json(timing)['seconds'] if timing.exists() else batch['timing']['seconds'])
        seconds = sum(batch_times)
        predictions = read_jsonl(folder / 'predictions.jsonl')
        timing_records = []
        tag = layer_tag(layer)
        for attempt in attempts:
            attempt_dir = root / 'attempts' / attempt
            timing_records.extend(read_json(p) for p in attempt_dir.glob(f'timing*_{tag}.json'))
        uninterrupted = len(attempts) == 1 and len(timing_records) == 1
        elapsed = timing_records[0]['seconds'] if uninterrupted else None
        sel_meta = read_json(folder / 'selection.json')
        selection_seconds = sel_meta.get('selection_seconds')
        peak = max((v.get('peak_vram_bytes') or 0 for v in timing_records), default=0)
        item = dict(
            layer=layer,
            k=run['experiment']['k'],
            relevance_sign=run['experiment'].get('relevance_sign', DEFAULT_RELEVANCE_SIGN),
            batch_size=run['experiment']['batch_size'],
            questions=len(predictions),
            selection_seconds=selection_seconds,
            inference_wall_seconds=elapsed,
            committed_batch_seconds=seconds,
            attempts=attempts,
            continuous_attempt=uninterrupted,
            questions_per_second=len(predictions) / elapsed if elapsed else None,
            generated_tokens=sum(r['generated_length'] for r in predictions),
            mean_generated_length=sum(r['generated_length'] for r in predictions) / len(predictions),
            eos_count=sum(r['stop_reason'] == 'eos' for r in predictions),
            peak_vram_bytes=peak,
            **value['result']['metrics'],
        )
        if batches:
            atomic_json(
                folder / 'inference.json',
                dict(
                    fingerprint=store.fingerprint,
                    predictions_sha256=policy['predictions_sha256'],
                    statistics=item,
                ),
            )
        elif (folder / 'inference.json').exists():
            saved = read_json(folder / 'inference.json')
            if saved['fingerprint'] != store.fingerprint or saved['predictions_sha256'] != policy['predictions_sha256']:
                raise ValueError('Saved timing identity differs')
            item = dict(saved['statistics'], **value['result']['metrics'])
        summary.append(item)

    key = identity(dict(layers=chosen, fingerprint=run['fingerprint']))[:16]
    folder = root / 'reports' / key
    info = dict(
        configs=chosen,
        fingerprint=run['fingerprint'],
        results=summary,
        timing_note='CDPruner selection_seconds is measured separately from generation inference_wall_seconds (pruned before decoder block 0).',
    )
    atomic_json(folder / 'summary.json', info)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
    from internvl_benchmark.store import _atomic

    _atomic(folder / 'summary.csv', lambda f: f.write(output.getvalue()))
    atomic_json(root / 'latest_report.json', dict(directory=str(folder.relative_to(root)), layers=chosen))
    return info


def bundle_results(path):
    root, run, _ = _context(path, None)
    latest = read_json(root / 'latest_report.json')
    folder = safe_path(root, latest['directory'])
    chosen = latest['layers']
    finalize_results(path, layers=chosen)
    if read_json(folder / 'summary.json')['fingerprint'] != run['fingerprint']:
        raise ValueError('Report identity mismatch')
    names = {'run.json', 'inputs.jsonl', 'latest_report.json'}
    atomic_json(folder / 'request.json', dict(layers=chosen))
    atomic_json(root / 'requested.json', dict(layers=chosen, mode='report'))
    names.add('requested.json')
    names.update(str((folder / n).relative_to(root)) for n in ('summary.json', 'summary.csv', 'request.json'))
    for layer in chosen:
        config = root / 'configs' / config_name(layer, run['experiment']['k'])
        for name in ('selection.npy', 'selection.json', 'predictions.jsonl', 'complete.json', 'metrics.json', 'inference.json'):
            names.add(str((config / name).relative_to(root)))
    if (root / 'provenance.json').exists():
        names.add('provenance.json')
    for p in (root / 'attempts').glob('*/*.json'):
        if p.name.startswith(('environment', 'preflight', 'timing')) or p.name == 'schedule.json':
            names.add(str(p.relative_to(root)))
    hashes = {n: digest(safe_path(root, n)) for n in sorted(names)}
    atomic_json(folder / 'files.json', dict(files=hashes))
    names.add(str((folder / 'files.json').relative_to(root)))
    destination = root / f'internvl_cdpruner_{folder.name}_results.zip'
    temporary = destination.with_suffix('.zip.tmp')
    with (
        zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive,
        tqdm(total=sum(safe_path(root, n).stat().st_size for n in names), desc='ZIP results', unit='B', unit_scale=True) as bar,
    ):
        for name in sorted(names):
            with safe_path(root, name).open('rb') as src, archive.open(name, 'w', force_zip64=True) as dst:
                while block := src.read(4 * 1024 ** 2):
                    dst.write(block)
                    bar.update(len(block))
    temporary.replace(destination)
    return destination
