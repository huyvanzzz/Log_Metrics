"""CPU-only scoring, summary tables and result ZIP for the benchmark stage.

Scoring uses `drivevqa_eval` (copied unchanged from the internvl2-5-2b-benchmark branch): COCOEvalCap with the PTB
tokenizer for BLEU-1..4 / METEOR / ROUGE-L / CIDEr over all 16,817 test questions, plus exact-match ACC on the
7,525 closed-vocabulary questions. It requires the complete test split, so a smoke subset is not scored.
"""
import csv
import io
from pathlib import Path
import zipfile

import numpy as np

from internvl_benchmark.store import _atomic, atomic_json, digest, read_json, read_jsonl

from .runtime import config_complete, read_run


FULL_TEST = 16817


def _scorer_identity():
    import drivevqa_eval
    folder = Path(drivevqa_eval.__file__).resolve().parent
    return dict(score=digest(folder / 'score.py'), key=digest(folder / 'data' / 'test_key.jsonl'))


def _flatten(result):
    """Summary columns from a drivevqa_eval result: raw language metrics and ACC."""
    acc = result.get('acc') or {}
    out = dict(result['metrics'])
    for group in ('overall', 'yes_no', 'labels'):
        if group in acc:
            out[f'ACC-{group}'] = acc[group]['acc']
            out[f'ACC-{group}-majority'] = acc[group]['majority_baseline']
    return out


def score_benchmark(root, *, names=None, scorer=None):
    """Score finished configs. `scorer(rows)` defaults to drivevqa_eval.score.score_rows (full test split only)."""
    root = Path(root)
    run = read_run(root)
    names = names or read_json(root / 'requested.json')['configs']
    missing = [n for n in names if not config_complete(root, n)]
    if missing:
        raise ValueError(f'Configs not complete yet: {missing}')
    full = run['experiment']['count'] == FULL_TEST
    if scorer is None:
        from drivevqa_eval.score import score_rows as scorer
        identity_ = _scorer_identity()
    else:
        identity_ = dict(score='custom')
        full = True
    summary = []
    for name in names:
        folder = root / 'configs' / name
        config = read_json(folder / 'config.json')
        predictions = read_jsonl(folder / 'predictions.jsonl')
        policy = dict(predictions_sha256=digest(folder / 'predictions.jsonl'), report_code=digest(Path(__file__)),
                      scorer=identity_)
        cached = folder / 'metrics.json'
        if not full:
            metrics = {}  # smoke subset: drivevqa_eval scores only the complete 16,817-question split
        elif cached.exists() and read_json(cached).get('policy') == policy:
            metrics = _flatten(read_json(cached)['result'])
        else:
            result = scorer(predictions)
            atomic_json(cached, dict(policy=policy, result=result))
            metrics = _flatten(result)
        batches = sorted((folder / 'batches').glob('*.json'))
        seconds = [read_json(b)['seconds'] for b in batches]
        selection = [read_json(b)['selection_seconds'] for b in batches]
        kept_final = []
        for p in predictions:
            stages = p.get('kept_per_view') or {}
            last = stages[max(stages, key=int)] if stages else [256] * 6
            kept_final.append(last)
        item = dict(
            name=name, method=config['method'],
            params={k: v for k, v in config.items() if k not in ('name', 'method')},
            questions=len(predictions),
            avg_visual_retention_over_layers=float(np.mean([p['avg_retention'] for p in predictions])),
            final_visual_tokens=float(np.mean([sum(k) for k in kept_final])),
            final_tokens_per_view=np.mean(np.asarray(kept_final, dtype=np.float64), axis=0).round(2).tolist(),
            scored=bool(metrics),
            generation_seconds=float(sum(seconds)), selection_seconds=float(sum(selection)),
            questions_per_second=len(predictions) / sum(seconds) if seconds and sum(seconds) else None,
            mean_generated_length=float(np.mean([p['generated_length'] for p in predictions])),
            eos_count=sum(p['stop_reason'] == 'eos' for p in predictions),
            peak_vram_bytes=read_json(folder / 'complete.json').get('peak_vram_bytes'),
            **metrics,
        )
        summary.append(item)
    folder = root / 'reports'
    atomic_json(folder / 'summary.json', dict(fingerprint=run['fingerprint'], configs=names, results=summary,
                                              scorer='drivevqa_eval (PTB COCOEvalCap + ACC); raw values, not x100',
                                              note=('Times are wall-clock per committed batch (selection included in '
                                                    'generation_seconds).' + ('' if full else
                                                    ' Smoke subset: not scored (drivevqa_eval needs all 16,817 rows).'))))
    flat = [dict(r, params=str(r['params']), final_tokens_per_view=str(r['final_tokens_per_view'])) for r in summary]
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(flat[0]))
    writer.writeheader()
    writer.writerows(flat)
    _atomic(folder / 'summary.csv', lambda f: f.write(out.getvalue()))
    return summary


def bundle(root, names=None):
    root = Path(root)
    names = names or read_json(root / 'requested.json')['configs']
    files = ['run.json', 'inputs.jsonl', 'requested.json', 'provenance.json', 'reports/summary.json', 'reports/summary.csv']
    for name in names:
        for f in ('config.json', 'selection.json', 'predictions.jsonl', 'complete.json', 'metrics.json'):
            files.append(f'configs/{name}/{f}')
    files = [f for f in files if (root / f).exists()]
    destination = root / 'internvl_driving_pruners_results.zip'
    tmp = destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for f in files:
            archive.write(root / f, f)
    tmp.replace(destination)
    return destination
