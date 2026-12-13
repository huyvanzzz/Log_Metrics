"""2-stage Kaggle T4 x2 controller & reporting for last-token PriorTR on selected layers (default [15, 17])."""
import csv
import importlib.metadata
import io
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile

from tqdm.auto import tqdm

from internvl_benchmark.store import _atomic, atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from internvl_priortr_benchmark.data import read_selection
from .config import (
    COUNT,
    DEFAULT_LAYERS,
    GENERATION,
    IMG_END_TOKEN_ID,
    PRIORTR_EPS,
    TOP_K,
    build_benchmark_schedule,
    config_name,
    shard_indices,
    validate_options,
)
from .storage import (
    BatchStore,
    ScoreShard,
    finalize_scores_and_selections,
    initialize,
    read_run,
    safe_path,
)

_PROCESSES = {}


def _pid_alive(pid):
    if pid in _PROCESSES:
        return _PROCESSES[pid].poll() is None
    stat = Path(f'/proc/{pid}/stat')
    if stat.exists() and stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _enrich_positions(rows, tokenizer):
    if tokenizer.convert_tokens_to_ids('</img>') != IMG_END_TOKEN_ID:
        raise ValueError('Unexpected </img> token ID')
    enriched = []
    for row in rows:
        ids = row['input_ids']
        img_end = int(row['image_positions'][-1]) + 1
        if img_end >= len(ids) or ids[img_end] != IMG_END_TOKEN_ID:
            raise ValueError(f'Row {row["eval_id"]}: expected </img> at {img_end}')
        prior_pos = img_end + 1
        if prior_pos >= len(ids) or tokenizer.decode([ids[prior_pos]]) != '\n':
            raise ValueError(f'Row {row["eval_id"]}: expected pure newline at img_end + 1 ({prior_pos})')
        enriched.append(dict(row, img_end=img_end, prior_pos=prior_pos))
    return enriched


def _scores_complete(root, run):
    root = Path(root)
    if (root / 'scores' / 'export' / 'manifest.json').exists():
        return True
    return all(ScoreShard(root, run, r).done == set(range(len(shard_indices(run['experiment']['count'], r, 2))))
               for r in (0, 1))


def _layer_complete(root, run, layer):
    store = BatchStore(root, run, layer)
    if (store.folder / 'complete.json').exists():
        store.finalized_rows()
        return True
    if not all(store.is_batch_complete(s) for s in store.all_starts()):
        return False
    store.complete_rows()
    return True


def resolve_mode(output, mode='auto', layers=DEFAULT_LAYERS, k=TOP_K, batch_size=8):
    if mode not in ('auto', 'measure', 'resume', 'report'):
        raise ValueError('Unknown RUN_MODE')
    root = Path(output)
    layers, k, batch_size = validate_options(layers, k, batch_size)
    if not (root / 'run.json').exists():
        if mode in ('resume', 'report'):
            raise FileNotFoundError('No existing run.json')
        return 'measure'
    run = read_run(root)
    if mode == 'measure':
        raise FileExistsError('Run exists; use auto/resume or a new OUTPUT')
    if run['experiment']['layers'] != layers or run['experiment']['k'] != k or run['experiment']['batch_size'] != batch_size:
        raise ValueError('Layers/K/batch changed; choose a new OUTPUT')
    if mode == 'report':
        if not all(_layer_complete(root, run, l) for l in layers):
            raise ValueError('Report requires completed layers')
        return 'report'
    return 'report' if all(_layer_complete(root, run, l) for l in layers) else 'resume'


def prepare_run(output, *, layer_ids=DEFAULT_LAYERS, top_k=TOP_K, batch_size=8, adapter_repo='', adapter_revision='main',
                merged_model_input='', projected_cache_input='', base_input='', prepared_input='', mode='auto',
                source_identity=None):
    layers, k, batch = validate_options(layer_ids, top_k, batch_size)
    root = Path(output).resolve()
    resolved = resolve_mode(root, mode, layers, k, batch)
    if resolved == 'report':
        return root / 'run.json'

    from transformers import AutoTokenizer
    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.checkpoint import prepare_model, resolve_adapter, verify_artifact
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.runtime import find_cache
    from internvl_benchmark.artifacts import resolve_artifacts
    from internvl_benchmark.scoring import metric_preflight

    cache_dir = find_cache(projected_cache_input)
    artifacts = resolve_artifacts(root / 'sources', checkpoint=base_input, prepared_input=prepared_input)
    cache = validate_analysis_cache(cache_dir, model_identity=artifacts['model_identity'])

    is_merged = False
    model_dir = artifacts['model_dir']
    model_meta = dict(base=artifacts['model_identity'], adapter=None)
    if merged_model_input:
        merged = verify_artifact(merged_model_input)
        model_dir = merged['native_dir']
        is_merged = True
        model_meta = dict(base=artifacts['model_identity'], adapter=merged['identity'])
    elif adapter_repo:
        adapter = resolve_adapter(adapter_repo, adapter_revision)
        dest = root.parent / 'shared_models' / identity(dict(base=artifacts['model_identity'],
                                                             adapter=adapter['hashes'], commit=adapter['revision']))
        merged = prepare_model(artifacts['model_dir'], adapter_repo, adapter_revision, dest, adapter_input=adapter['path'])
        model_dir = merged['native_dir']
        is_merged = True
        model_meta = dict(base=artifacts['model_identity'], adapter=merged['identity'])

    raw_rows = prepare_test_inputs(artifacts, cache)
    tokenizer = AutoTokenizer.from_pretrained(artifacts['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True)
    rows = _enrich_positions(raw_rows, tokenizer)
    scoring = metric_preflight()

    exp = dict(
        count=COUNT,
        layers=layers,
        k=k,
        batch_size=batch,
        query_chunk_size=16,
        eps=PRIORTR_EPS,
        posterior_mode='last',
        generation=GENERATION,
        model=model_meta,
        cache=cache_identity(cache),
        prepared=artifacts['test_sha256'],
        mapping=identity(rows),
        prune='before_block0_original_rope',
        versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'tokenizers', 'numpy', 'safetensors')},
    )
    initialize(root, exp, rows, resolved)
    atomic_json(root / 'execution.json', dict(model_dir=model_dir, is_merged=is_merged, cache_receipt=cache))
    atomic_json(root / 'provenance.json', dict(source=source_identity or {}, model_dir=model_dir, scoring_preflight=scoring))
    return root / 'run.json'


def _spawn_and_wait(root, run, stage, ranks, totals, desc_prefix):
    attempt = uuid.uuid4().hex
    attempt_dir = root / 'attempts' / attempt
    attempt_dir.mkdir(parents=True, exist_ok=True)
    source = str(Path(__file__).resolve().parents[1])
    procs = {}
    try:
        for rank in ranks:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
            env['PYTHONPATH'] = source + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
            log = attempt_dir / f'{stage}_worker{rank}.log'
            atomic_json(root / f'status_{stage}_{rank}.json',
                        dict(stage_kind=stage, rank=rank, attempt=attempt, state='launched',
                             heartbeat=time.time(), processed=0, done_questions=0, completed_layers=[]))
            with log.open('ab') as stream:
                p = subprocess.Popen([sys.executable, '-m', 'internvl_priortr_last.worker',
                                      '--output', str(root), '--stage', stage, '--rank', str(rank), '--attempt', attempt],
                                     cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT)
            _PROCESSES[p.pid] = p
            procs[rank] = (p, log)

        bars = {r: tqdm(total=totals[r], desc=f'{desc_prefix} GPU {r}', unit='question', position=pos)
                for pos, r in enumerate(ranks)}
        total_bar = tqdm(total=sum(totals[r] for r in ranks), desc=f'{desc_prefix} Total', unit='question', position=len(ranks))
        try:
            while True:
                states = {r: read_json(root / f'status_{stage}_{r}.json') for r in ranks}
                done = 0
                for r in ranks:
                    st = states[r]
                    p, log = procs[r]
                    if st.get('state') == 'failed':
                        raise RuntimeError(f'{stage} GPU {r} failed: {st.get("error")}; log: {log}')
                    if st.get('state') != 'done' and p.poll() is not None:
                        raise RuntimeError(f'{stage} GPU {r} exited unexpectedly; log: {log}')
                    val = min(int(st.get('done_questions', 0)), totals[r])
                    done += val
                    bars[r].update(max(0, val - bars[r].n))
                    bars[r].set_postfix(stage=st.get('stage'), layer=st.get('layer'))
                total_bar.update(max(0, done - total_bar.n))
                if (all(s.get('state') in ('ready', 'running', 'done') for s in states.values())
                        and not (attempt_dir / 'go.json').exists()):
                    atomic_json(attempt_dir / 'go.json', dict(fingerprint=run['fingerprint']))
                if all(s.get('state') == 'done' for s in states.values()) and all(procs[r][0].poll() is not None for r in ranks):
                    return attempt
                time.sleep(1.0)
        finally:
            for b in bars.values():
                b.close()
            total_bar.close()
    except BaseException:
        for p, _ in procs.values():
            if p.poll() is None:
                p.terminate()
        raise


def run_stage1_scores(run_config_path):
    """Run 2-GPU last-token PriorTR score extraction on selected layers only (e.g. [15, 17]) and build Top-K selections."""
    root = Path(run_config_path).resolve().parent
    run = read_run(root)
    rows = read_jsonl(root / 'inputs.jsonl')
    if not _scores_complete(root, run):
        count = run['experiment']['count']
        totals = {r: len(shard_indices(count, r, 2)) for r in (0, 1)}
        _spawn_and_wait(root, run, 'scores', [0, 1], totals, 'Stage1 S_last')
    return finalize_scores_and_selections(root, run, rows)


def run_stage2_benchmark(run_config_path):
    """Run 2-GPU before-block0 Top-K generation on all requested layers (GPU 0 = L15, GPU 1 = L17)."""
    root = Path(run_config_path).resolve().parent
    run = read_run(root)
    layers = run['experiment']['layers']
    pending = [l for l in layers if not _layer_complete(root, run, l)]
    if not pending:
        return dict(mode='empty', layers=layers)
    count = run['experiment']['count']
    batch = run['experiment']['batch_size']
    plan = build_benchmark_schedule(pending, count, batch)
    attempt = uuid.uuid4().hex
    schedule = dict(id=attempt, created_at=time.time(), layers=layers, fingerprint=run['fingerprint'], **plan)
    atomic_json(root / 'attempts' / attempt / 'schedule.json', schedule)
    ranks = list(range(len(plan['tasks'])))
    totals = {r: sum(sum(min(batch, count - s) for s in t['batch_starts']) for t in plan['tasks'][r]) for r in ranks}
    # Write schedule into the spawned attempt id inside a small wrapper:
    source = str(Path(__file__).resolve().parents[1])
    attempt_dir = root / 'attempts' / attempt
    procs = {}
    try:
        for rank in ranks:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
            env['PYTHONPATH'] = source + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
            log = attempt_dir / f'benchmark_worker{rank}.log'
            atomic_json(root / f'status_benchmark_{rank}.json',
                        dict(stage_kind='benchmark', rank=rank, attempt=attempt, state='launched',
                             heartbeat=time.time(), processed=0, done_questions=0, completed_layers=[]))
            with log.open('ab') as stream:
                p = subprocess.Popen([sys.executable, '-m', 'internvl_priortr_last.worker',
                                      '--output', str(root), '--stage', 'benchmark', '--rank', str(rank), '--attempt', attempt],
                                     cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT)
            _PROCESSES[p.pid] = p
            procs[rank] = (p, log)

        bars = {r: tqdm(total=totals[r], desc=f'Stage2 Bench GPU {r}', unit='question', position=pos)
                for pos, r in enumerate(ranks)}
        total_bar = tqdm(total=sum(totals.values()), desc='Stage2 Bench Total', unit='question', position=len(ranks))
        try:
            while True:
                states = {r: read_json(root / f'status_benchmark_{r}.json') for r in ranks}
                done = 0
                for r in ranks:
                    st = states[r]
                    p, log = procs[r]
                    if st.get('state') == 'failed':
                        raise RuntimeError(f'benchmark GPU {r} failed: {st.get("error")}; log: {log}')
                    if st.get('state') != 'done' and p.poll() is not None:
                        raise RuntimeError(f'benchmark GPU {r} exited unexpectedly; log: {log}')
                    val = min(int(st.get('done_questions', 0)), totals[r])
                    done += val
                    bars[r].update(max(0, val - bars[r].n))
                    bars[r].set_postfix(stage=st.get('stage'), layer=st.get('layer'), K=run['experiment']['k'])
                total_bar.update(max(0, done - total_bar.n))
                if (all(s.get('state') in ('ready', 'running', 'done') for s in states.values())
                        and not (attempt_dir / 'go.json').exists()):
                    atomic_json(attempt_dir / 'go.json', dict(fingerprint=run['fingerprint']))
                if all(s.get('state') == 'done' for s in states.values()) and all(procs[r][0].poll() is not None for r in ranks):
                    return schedule
                time.sleep(1.0)
        finally:
            for b in bars.values():
                b.close()
            total_bar.close()
    except BaseException:
        for p, _ in procs.values():
            if p.poll() is None:
                p.terminate()
        raise


def finalize_and_score(run_config_path, *, scorer=None):
    """Finalize predictions.jsonl + score BLEU-4, ROUGE-L, CIDEr, METEOR -> summary.json + summary.csv."""
    root = Path(run_config_path).resolve().parent
    run = read_run(root)
    layers = run['experiment']['layers']
    if scorer is None:
        from internvl_benchmark.scoring import score_rows, _identity
        scorer = score_rows
        score_id = _identity()
    else:
        score_id = dict(fixture_scorer=True)

    results = []
    for layer in tqdm(layers, desc='Finalize & score', unit='layer'):
        store = BatchStore(root, run, layer)
        rows = store.finalized_rows() if (store.folder / 'complete.json').exists() else store.complete_rows()
        if not (store.folder / 'complete.json').exists():
            atomic_jsonl(store.folder / 'predictions.jsonl', rows)
            atomic_json(store.folder / 'complete.json', dict(fingerprint=store.fingerprint, count=len(rows),
                                                             predictions_sha256=digest(store.folder / 'predictions.jsonl')))
        metrics_res = scorer(rows, expected_count=run['experiment']['count'])
        atomic_json(store.folder / 'metrics.json', dict(scorer=score_id, result=metrics_res))
        item = dict(
            layer=layer,
            k=run['experiment']['k'],
            posterior_mode='last',
            score_metric='priortr_s_last',
            prune='before_block0_original_rope',
            questions=len(rows),
            mean_generated_length=sum(r['generated_length'] for r in rows) / len(rows),
            eos_count=sum(r['stop_reason'] == 'eos' for r in rows),
            **metrics_res['metrics'],
        )
        results.append(item)

    report_dir = root / 'report'
    report_dir.mkdir(exist_ok=True)
    summary = dict(layers=layers, fingerprint=run['fingerprint'], results=results)
    atomic_json(report_dir / 'summary.json', summary)
    fields = list(dict.fromkeys(k for item in results for k in item))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    w.writerows(results)
    _atomic(report_dir / 'summary.csv', lambda f: f.write(buf.getvalue()))
    return summary


def bundle_results(run_config_path, *, include_scores: bool = True):
    """Bundle summary, predictions, selections (and optionally the lightweight 2-layer score .npy files) into 1 ZIP."""
    root = Path(run_config_path).resolve().parent
    run = read_run(root)
    names = {'run.json', 'inputs.jsonl', 'report/summary.json', 'report/summary.csv'}
    if (root / 'provenance.json').exists():
        names.add('provenance.json')
    for layer in run['experiment']['layers']:
        cfg = root / 'configs' / config_name(layer, run['experiment']['k'])
        for fn in ('selection.npy', 'selection.json', 'predictions.jsonl', 'complete.json', 'metrics.json'):
            if (cfg / fn).exists():
                names.add((cfg / fn).relative_to(root).as_posix())
    if include_scores and (root / 'scores' / 'export' / 'manifest.json').exists():
        names.add('scores/export/manifest.json')
        for fn in ('prior_q.npy', 'posterior_p_last.npy', 'priortr_s_last.npy'):
            p = root / 'scores' / 'export' / fn
            if p.exists():
                names.add(p.relative_to(root).as_posix())
    dest = root / 'internvl_priortr_last_results.zip'
    tmp = dest.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for name in sorted(names):
            zf.write(safe_path(root, name), name)
    tmp.replace(dest)
    return dest
