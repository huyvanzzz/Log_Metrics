"""CPU-only scoring with drivevqa_eval, Rel. Avg (%) against base, and the portable results archive."""
import csv
import io
from pathlib import Path
import zipfile
from tqdm.auto import tqdm
from internvl_benchmark.store import _atomic, atomic_json, digest, identity, read_json, read_jsonl
from .config import METHODS, average_visual_tokens, method_config
from .state import BatchStore, read_run, safe_path

LANGUAGE = ('BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr')
# Rel. Avg (%) averages the retained fraction of these five indicators against base.
REL_AVG = ('ACC', 'BLEU-4', 'ROUGE-L', 'CIDEr', 'METEOR')


def root_of(path):
    path = Path(path)
    return path.parent if path.name == 'run.json' else path


def _indicators(result):
    return dict(ACC=result['acc']['overall']['acc'], **{name: result['metrics'][name] for name in REL_AVG[1:]})


def relative_average(result, base):
    """Mean over ACC, BLEU-4, ROUGE-L, CIDEr and METEOR of 100 * score / base score."""
    value, reference = _indicators(result), _indicators(base)
    if any(not reference[name] for name in REL_AVG):
        raise ValueError('A base indicator is zero or missing; Rel. Avg (%) is undefined')
    return sum(100.0 * value[name] / reference[name] for name in REL_AVG) / len(REL_AVG)


def _requested(root):
    path = root / 'requested.json'
    return list(read_json(path)['configs']) if path.exists() else []


def _context(path):
    root = root_of(path).resolve()
    run = read_run(root)
    from .runtime import ensure_idle
    ensure_idle(root)  # never compete with production generation
    requested = _requested(root)
    ready = []
    for method in METHODS:
        store = BatchStore(root, run, method)
        if (store.folder / 'complete.json').exists() or not store.pending():
            ready.append(method['name'])
        elif method['name'] in requested:
            raise ValueError(f'Incomplete config {method["name"]}; finish generation before reporting')
    if not ready:
        raise ValueError('No completed configuration to report')
    return root, run, ready


def finalize_results(path):
    """Verify full 16,817-question coverage of every completed config and write its final files."""
    root, run, ready = _context(path)
    result = []
    for name in tqdm(ready, desc='Verify full-test coverage', unit='config'):
        rows = BatchStore(root, run, name).finalize()
        if len(rows) != run['experiment']['count'] or len({r['eval_id'] for r in rows}) != len(rows):
            raise ValueError('Prediction coverage mismatch')
        result.append(dict(config=name, count=len(rows)))
    return result


def _metrics(folder, run, scorer, current_identity):
    predictions_sha256 = digest(folder / 'predictions.jsonl')
    cached = folder / 'metrics.json'
    if cached.exists():
        value = read_json(cached)
        same_scorer = current_identity is None or value['result'].get('scoring_identity') == current_identity
        if value['predictions_sha256'] == predictions_sha256 and same_scorer:
            return value
    result = scorer(read_jsonl(folder / 'predictions.jsonl'), expected_count=run['experiment']['count'])
    value = dict(predictions_sha256=predictions_sha256, result=result)
    atomic_json(cached, value)
    return value


def _row(name, rows, result):
    method = method_config(name)
    item = dict(config=name, family=method['family'], avg_visual_tokens=average_visual_tokens(name), rel_avg_pct=None,
                acc_overall=result['acc']['overall']['acc'], acc_yes_no=result['acc']['yes_no']['acc'],
                acc_labels=result['acc']['labels']['acc'])
    item.update({m: result['metrics'][m] for m in LANGUAGE})
    item.update({'display_' + m: result['metrics_display'][m] for m in LANGUAGE})
    item.update(questions=len(rows), eos_count=sum(r['stop_reason'] == 'eos' for r in rows),
                mean_generated_length=sum(r['generated_length'] for r in rows) / len(rows))
    return item


def score_results(path, *, scorer=None):
    root, run, ready = _context(path)
    finalize_results(path)
    current_identity = None
    if scorer is None:
        from drivevqa_eval.score import score_rows, scoring_identity
        current_identity = scoring_identity()
        scorer = lambda rows, expected_count: score_rows(rows, expected_count=expected_count)
    results, items = {}, []
    for name in tqdm(ready, desc='Corpus scoring', unit='config'):
        folder = BatchStore(root, run, name).folder
        results[name] = _metrics(folder, run, scorer, current_identity)['result']
        items.append(_row(name, read_jsonl(folder / 'predictions.jsonl'), results[name]))
    if 'base' in results:
        for item in items:
            item['rel_avg_pct'] = relative_average(results[item['config']], results['base'])
    folder = root / 'reports' / identity(dict(configs=ready, fingerprint=run['fingerprint']))[:16]
    info = dict(configs=ready, fingerprint=run['fingerprint'], results=items, directory=str(folder),
                rel_avg='mean of 100*score/base over ACC(overall), BLEU-4, ROUGE-L, CIDEr, METEOR (raw values)')
    atomic_json(folder / 'summary.json', info)
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(items[0]))
    writer.writeheader()
    writer.writerows(items)
    _atomic(folder / 'summary.csv', lambda f: f.write(output.getvalue()))
    atomic_json(root / 'latest_report.json', dict(directory=str(folder.relative_to(root).as_posix()), configs=ready))
    return info


def bundle_results(path):
    """Portable completed results; batch journals (partial-resume state) are intentionally omitted."""
    root, run, _ = _context(path)
    latest = read_json(root / 'latest_report.json')
    folder, chosen = safe_path(root, latest['directory']), latest['configs']
    if read_json(folder / 'summary.json')['fingerprint'] != run['fingerprint']:
        raise ValueError('Report identity mismatch')
    names = {'run.json', 'inputs.jsonl', 'latest_report.json'}
    names.update((folder / n).relative_to(root).as_posix() for n in ('summary.json', 'summary.csv'))
    for name in chosen:
        store = BatchStore(root, run, name)
        metrics = read_json(store.folder / 'metrics.json')
        if metrics['predictions_sha256'] != digest(store.folder / 'predictions.jsonl'):
            raise ValueError('Metric prediction identity differs')
        store.finalized_rows()
        names.update((store.folder / n).relative_to(root).as_posix()
                     for n in ('predictions.jsonl', 'stages.jsonl', 'complete.json', 'metrics.json'))
    for optional in ('requested.json', 'provenance.json'):
        if (root / optional).exists():
            names.add(optional)
    for p in (root / 'attempts').glob('*/*.json') if (root / 'attempts').exists() else ():
        if p.name.startswith(('environment', 'preflight')) or p.name == 'schedule.json':
            names.add(p.relative_to(root).as_posix())
    atomic_json(folder / 'files.json', dict(files={n: digest(safe_path(root, n)) for n in sorted(names)}))
    names.add((folder / 'files.json').relative_to(root).as_posix())
    destination = root / f'internvl_baseline_bench_{folder.name}_results.zip'
    temporary = destination.with_suffix('.zip.tmp')
    total = sum(safe_path(root, n).stat().st_size for n in names)
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive, \
            tqdm(total=total, desc='ZIP results', unit='B', unit_scale=True) as bar:
        for name in sorted(names):
            with safe_path(root, name).open('rb') as src, archive.open(name, 'w', force_zip64=True) as dst:
                while block := src.read(4 * 1024 ** 2):
                    dst.write(block)
                    bar.update(len(block))
    temporary.replace(destination)
    return destination
