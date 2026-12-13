"""CPU-only finalization, side-by-side scoring (priortr_s vs posterior_p) and ZIP bundling."""
import csv
import io
from pathlib import Path
import time
import zipfile

from tqdm.auto import tqdm

from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from .config import METRICS, config_name, validate_options
from .data import read_metric_selection
from .state import BatchStore, read_run, safe_path


def _context(path, layers):
    root = Path(path).resolve().parent
    run = read_run(root)
    from .runtime import ensure_idle
    ensure_idle(root)
    chosen = list(layers) if layers else read_json(root / 'requested.json')['layers']
    validate_options(chosen, run['experiment']['k'], run['experiment']['batch_size'])
    return root, run, chosen


def finalize_results(path, *, layers=None):
    root, run, chosen = _context(path, layers)
    pairs = [(layer, metric) for layer in chosen for metric in METRICS]
    result = []
    for layer, metric in tqdm(pairs, desc='Verify full-test coverage', unit='config'):
        store = BatchStore(root, run, metric, layer)
        rows = store.finalized_rows() if (store.folder / 'complete.json').exists() else store.complete_rows()
        if len(rows) != run['experiment']['count'] or len({r['eval_id'] for r in rows}) != len(rows):
            raise ValueError('Prediction coverage mismatch')
        read_metric_selection(root, metric, layer, len(rows), run['experiment']['k'])
        for row in rows:
            if not isinstance(row.get('prediction'), str) or not isinstance(row.get('reference'), str):
                raise ValueError('Malformed predictions')
        file = store.folder / 'predictions.jsonl'
        if (store.folder / 'complete.json').exists():
            receipt = read_json(store.folder / 'complete.json')
            if receipt['fingerprint'] != store.fingerprint or digest(file) != receipt['predictions_sha256'] or read_jsonl(file) != rows:
                raise ValueError('Final predictions corrupt')
        else:
            atomic_jsonl(file, rows)
            atomic_json(store.folder / 'complete.json', dict(fingerprint=store.fingerprint, count=len(rows),
                                                              predictions_sha256=digest(file)))
        result.append(dict(layer=layer, metric=metric, count=len(rows)))
    return result


def score_results(path, *, layers=None, scorer=None):
    root, run, chosen = _context(path, layers)
    finalize_results(path, layers=chosen)
    if scorer is None:
        from internvl_benchmark.scoring import score_rows, _identity
        scorer = score_rows
        score_identity = _identity()
    else:
        score_identity = dict(fixture_scorer=True)
    pairs = [(layer, metric) for layer in chosen for metric in METRICS]
    summary = []
    for layer, metric in tqdm(pairs, desc='Corpus scoring', unit='config'):
        store = BatchStore(root, run, metric, layer)
        folder = store.folder
        policy = dict(predictions_sha256=digest(folder / 'predictions.jsonl'), scorer=score_identity,
                      report_code=digest(Path(__file__)))
        metrics_file = folder / 'metrics.json'
        if metrics_file.exists() and read_json(metrics_file).get('policy') == policy:
            value = read_json(metrics_file)
        else:
            started = time.monotonic()
            value = dict(policy=policy,
                         result=scorer(read_jsonl(folder / 'predictions.jsonl'), expected_count=run['experiment']['count']),
                         seconds=time.monotonic() - started)
            atomic_json(metrics_file, value)
        predictions = read_jsonl(folder / 'predictions.jsonl')
        batches = [store.load(i) for i in store.all_starts()] if (folder / 'batches').exists() else []
        attempts = sorted({v['timing']['attempt'] for v in batches})
        committed = sum(
            read_json(folder / 'attempts' / f'{b["timing"]["attempt"]}-{b["start"]:06d}.json')['seconds']
            if (folder / 'attempts' / f'{b["timing"]["attempt"]}-{b["start"]:06d}.json').exists()
            else b['timing']['seconds']
            for b in batches
        )
        timings = []
        for attempt in attempts:
            timings.extend(read_json(p) for p in (root / 'attempts' / attempt).glob(f'timing*_{metric}_{layer}.json'))
        uninterrupted = len(attempts) == 1 and len(timings) == 1
        elapsed = timings[0]['seconds'] if uninterrupted else None
        peak = max((t.get('peak_vram_bytes') or 0 for t in timings), default=0)
        item = dict(layer=layer, prune_before=layer + 1, score_metric=metric, k=run['experiment']['k'],
                    batch_size=run['experiment']['batch_size'], questions=len(predictions),
                    inference_wall_seconds=elapsed, committed_batch_seconds=committed,
                    attempts=attempts, continuous_attempt=uninterrupted,
                    questions_per_second=len(predictions) / elapsed if elapsed else None,
                    generated_tokens=sum(r['generated_length'] for r in predictions),
                    mean_generated_length=sum(r['generated_length'] for r in predictions) / len(predictions),
                    eos_count=sum(r['stop_reason'] == 'eos' for r in predictions),
                    peak_vram_bytes=peak, **value['result']['metrics'])
        if batches:
            atomic_json(folder / 'inference.json', dict(fingerprint=store.fingerprint,
                                                        predictions_sha256=policy['predictions_sha256'], statistics=item))
        elif (folder / 'inference.json').exists():
            saved = read_json(folder / 'inference.json')
            if saved['fingerprint'] != store.fingerprint or saved['predictions_sha256'] != policy['predictions_sha256']:
                raise ValueError('Saved timing identity differs')
            item = dict(saved['statistics'], **value['result']['metrics'])
        summary.append(item)

    key = identity(dict(layers=chosen, metrics=list(METRICS), fingerprint=run['fingerprint']))[:16]
    folder = root / 'reports' / key
    info = dict(configs=[dict(layer=l, metric=m) for l, m in pairs], fingerprint=run['fingerprint'], results=summary,
                timing_note='Offline in-layer pruning after Layer L (before Layer L+1). GPU 0 = priortr_s, GPU 1 = posterior_p.')
    atomic_json(folder / 'summary.json', info)
    fields = list(dict.fromkeys(k for item in summary for k in item))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary)
    from internvl_benchmark.store import _atomic
    _atomic(folder / 'summary.csv', lambda f: f.write(output.getvalue()))
    atomic_json(root / 'latest_report.json', dict(directory=str(folder.relative_to(root)), layers=chosen, metrics=list(METRICS)))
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
    atomic_json(folder / 'request.json', dict(layers=chosen, metrics=list(METRICS)))
    atomic_json(root / 'requested.json', dict(layers=chosen, metrics=list(METRICS), mode='report'))
    names.add('requested.json')
    names.update(str((folder / n).relative_to(root)) for n in ('summary.json', 'summary.csv', 'request.json'))
    for layer in chosen:
        for metric in METRICS:
            cfg = root / 'configs' / config_name(metric, layer, run['experiment']['k'])
            for name in ('selection.npy', 'selection.json', 'predictions.jsonl', 'complete.json', 'metrics.json', 'inference.json'):
                if (cfg / name).exists():
                    names.add(str((cfg / name).relative_to(root)))
    if (root / 'provenance.json').exists():
        names.add('provenance.json')
    for p in (root / 'attempts').glob('*/*.json'):
        if p.name.startswith(('environment', 'preflight', 'timing')) or p.name == 'schedule.json':
            names.add(str(p.relative_to(root)))
    hashes = {n: digest(safe_path(root, n)) for n in sorted(names)}
    atomic_json(folder / 'files.json', dict(files=hashes))
    names.add(str((folder / 'files.json').relative_to(root)))
    destination = root / f'internvl_priortr_inlayer_{folder.name}_results.zip'
    temporary = destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive, \
            tqdm(total=sum(safe_path(root, n).stat().st_size for n in names), desc='ZIP results', unit='B', unit_scale=True) as bar:
        for name in sorted(names):
            with safe_path(root, name).open('rb') as src, archive.open(name, 'w', force_zip64=True) as dst:
                while block := src.read(4 * 1024 ** 2):
                    dst.write(block)
                    bar.update(len(block))
    temporary.replace(destination)
    return destination
