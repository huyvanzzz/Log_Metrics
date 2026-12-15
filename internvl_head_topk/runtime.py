"""2-stage Kaggle T4 x2 controller, COCO scoring, and ZIP reporting for Head-Subset Top-K benchmark."""
from __future__ import annotations

import csv
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile

from internvl_benchmark.store import atomic_json, digest, identity, read_json
from .config import (
    DEFAULT_HEAD_CONFIGS,
    GENERATION,
    SCHEMA,
    TOP_K,
    build_benchmark_schedule,
    config_folder_name,
    shard_indices,
    unique_layers_from_configs,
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


def _versions() -> dict:
    return {n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'tokenizers', 'numpy', 'peft', 'safetensors')}


def _sources() -> dict:
    root = Path(__file__).parent
    return {name: digest(root / name) for name in ('config.py', 'storage.py', 'worker.py', 'runtime.py')}


def _scores_complete(root, run: dict) -> bool:
    root = Path(root)
    if (root / 'scores' / 'export' / 'manifest.json').exists():
        return True
    count = int(run['experiment']['count'])
    return all(ScoreShard(root, run, r).done == set(range(len(shard_indices(count, r, 2)))) for r in (0, 1))


def _config_complete(root, run: dict, cfg_name: str) -> bool:
    store = BatchStore(root, run, cfg_name)
    if (store.folder / 'complete.json').exists():
        store.finalized_rows()
        return True
    if not all(store.is_batch_complete(s) for s in store.all_starts()):
        return False
    store.complete_rows()
    return True


def resolve_mode(output, mode: str = 'auto', head_configs=DEFAULT_HEAD_CONFIGS, k: int = TOP_K, batch_size: int = 8) -> str:
    if mode not in ('auto', 'measure', 'resume', 'report'):
        raise ValueError(f'Unknown RUN_MODE: {mode}')
    root = Path(output)
    configs, k, batch = validate_options(head_configs, k, batch_size)
    if not (root / 'run.json').exists():
        if mode in ('resume', 'report'):
            raise FileNotFoundError('No existing run.json to resume/report')
        return 'measure'
    run = read_run(root)
    if mode == 'measure':
        raise FileExistsError('Existing run.json found; use auto/resume or a new OUTPUT')
    exp = run['experiment']
    if exp['head_configs'] != configs or exp['k'] != k or exp['batch_size'] != batch:
        raise ValueError('HEAD_CONFIGS/TOP_K/BATCH_SIZE changed; choose a new OUTPUT')
    all_done = all(_config_complete(root, run, c['name']) for c in configs)
    if mode == 'report':
        if not all_done:
            raise ValueError('Report mode requires all configs completed')
        return 'report'
    return 'report' if all_done else 'resume'


def prepare_run(
    output,
    *,
    head_configs=DEFAULT_HEAD_CONFIGS,
    top_k: int = TOP_K,
    batch_size: int = 8,
    adapter_repo: str = '',
    adapter_revision: str = 'main',
    merged_model_input: str = '',
    projected_cache_input: str = '',
    base_input: str = '',
    prepared_input: str = '',
    mode: str = 'auto',
    source_identity=None,
) -> Path:
    configs, k, batch = validate_options(head_configs, top_k, batch_size)
    root = Path(output).resolve()
    resolved = resolve_mode(root, mode, configs, k, batch)
    if resolved == 'report':
        return root / 'run.json'

    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.checkpoint import prepare_model, resolve_adapter, verify_artifact
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.runtime import find_cache
    from internvl_benchmark.artifacts import resolve_artifacts

    cache_dir = find_cache(projected_cache_input)
    artifacts = resolve_artifacts(root / 'sources', checkpoint=base_input, prepared_input=prepared_input)
    cache_receipt = validate_analysis_cache(cache_dir, model_identity=artifacts['model_identity'])

    merged_dir = ''
    model_meta = dict(base=artifacts['model_identity'], adapter=None)
    if merged_model_input:
        verified = verify_artifact(merged_model_input)
        merged_dir = verified['native_dir']
        model_meta = dict(base=artifacts['model_identity'], adapter=verified['identity'])
    elif adapter_repo:
        adapter = resolve_adapter(adapter_repo, adapter_revision)
        merged_root = root.parent / 'shared_models' / identity(
            dict(base=artifacts['model_identity'], adapter=adapter['hashes'], commit=adapter['revision'])
        )
        merged = prepare_model(artifacts['model_dir'], adapter_repo, adapter_revision, merged_root, adapter_input=adapter['path'])
        merged_dir = merged['native_dir']
        model_meta = dict(base=artifacts['model_identity'], adapter=merged['identity'])

    rows = prepare_test_inputs(artifacts, cache_receipt)
    unique_layers = unique_layers_from_configs(configs)
    experiment = dict(
        schema=SCHEMA,
        head_configs=configs,
        unique_layers=unique_layers,
        head_aggregation='raw_mean_selected_heads',
        query_position='last_prompt_token',
        k=k,
        batch_size=batch,
        count=len(rows),
        generation=dict(GENERATION),
        model=model_meta,
        cache=cache_identity(cache_receipt),
        prepared=artifacts['test_sha256'],
        sources=_sources(),
        versions=_versions(),
        source_identity=source_identity or {},
    )
    run = dict(
        experiment=experiment,
        fingerprint=identity(experiment),
        base_dir=artifacts['model_dir'],
        merged_dir=merged_dir,
        cache_receipt=cache_receipt,
    )
    initialize(root, run, rows)
    return root / 'run.json'


def _launch_stage_workers(root: Path, stage: str, ranks: list, attempt: str, *, totals: dict | None = None):
    from tqdm.auto import tqdm

    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}
    for rank in ranks:
        status_path = root / f'status_{stage}_rank{rank}.json'
        status_path.unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank))
        env['PYTHONPATH'] = os.pathsep.join([source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
        log_path = root / f'worker_{stage}_rank{rank}.log'
        handle = log_path.open('a', encoding='utf-8')
        proc = subprocess.Popen(
            [sys.executable, '-m', 'internvl_head_topk.worker', '--root', str(root), '--stage', stage, '--rank', str(rank), '--attempt', attempt],
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        procs[rank] = (proc, handle, log_path)
        _PROCESSES[proc.pid] = proc

    bars = {}
    total_bar = None
    try:
        total_samples = sum(int((totals or {}).get(r, 0)) for r in ranks) or None
        for idx, rank in enumerate(ranks):
            r_tot = int((totals or {}).get(rank, 0)) or None
            bars[rank] = tqdm(total=r_tot, desc=f'[{stage}] GPU {rank}', unit='sample', position=idx)
            bars[rank].set_postfix(stage='loading_model')
        total_bar = tqdm(total=total_samples, desc=f'[{stage}] Total', unit='sample', position=len(ranks))

        go_sent = False
        while True:
            states = {}
            all_done = True
            total_done = 0
            for rank, (proc, _h, log_path) in procs.items():
                sp = root / f'status_{stage}_rank{rank}.json'
                st = read_json(sp) if sp.exists() else {}
                rc = proc.poll()
                state_val = st.get('state', 'starting')
                states[rank] = state_val
                if state_val == 'failed' or (rc is not None and (rc != 0 or state_val != 'done')):
                    raise RuntimeError(f'Worker {stage} rank {rank} failed rc={rc} (see {log_path}): {st.get("error")}')

                done_r = int(st.get('rank_processed', st.get('processed', 0)))
                if state_val == 'done' and totals and rank in totals:
                    done_r = max(done_r, int(totals[rank]))
                total_done += done_r

                delta_r = done_r - bars[rank].n
                if delta_r > 0:
                    bars[rank].update(delta_r)
                postfix = {'stage': st.get('stage', state_val)}
                if st.get('config'):
                    postfix['cfg'] = st['config']
                bars[rank].set_postfix(postfix)

                if rc is None or state_val != 'done':
                    all_done = False

            delta_total = total_done - total_bar.n
            if delta_total > 0:
                total_bar.update(delta_total)

            if not go_sent and all(s in ('ready', 'running', 'done') for s in states.values()):
                atomic_json(root / f'go_{stage}.json', dict(stage=stage, attempt=attempt, started=time.time()))
                go_sent = True

            if all_done:
                if total_samples and total_bar.n < total_samples:
                    total_bar.update(total_samples - total_bar.n)
                break
            time.sleep(1.0)
    finally:
        for bar in bars.values():
            bar.close()
        if total_bar is not None:
            total_bar.close()
        for rank, (proc, handle, _lp) in procs.items():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            handle.close()
            _PROCESSES.pop(proc.pid, None)


def run_benchmark(output) -> dict:
    """Execute Stage 1 (per-head scores) + Stage 2 (balanced 2-GPU Top-K benchmark) + Stage 3 (report & ZIP)."""
    root = Path(output).resolve()
    run = read_run(root)
    exp = run['experiment']
    count = int(exp['count'])
    batch_size = int(exp['batch_size'])
    attempt = uuid.uuid4().hex[:8]

    # Stage 1: Score extraction on 2 GPUs
    if not _scores_complete(root, run):
        (root / 'go_scores.json').unlink(missing_ok=True)
        score_totals = {r: len(shard_indices(count, r, 2)) for r in (0, 1)}
        _launch_stage_workers(root, 'scores', [0, 1], attempt, totals=score_totals)
    finalize_scores_and_selections(root, run)

    # Stage 2: Top-K before-block-0 benchmark across 2 GPUs (balanced 1.5 configs/GPU for 3 configs)
    pending = [c['name'] for c in exp['head_configs'] if not _config_complete(root, run, c['name'])]
    if pending:
        schedule = build_benchmark_schedule(pending, count, batch_size)
        atomic_json(root / 'bench_schedule.json', schedule)
        (root / 'go_bench.json').unlink(missing_ok=True)
        ranks = list(range(len(schedule['tasks'])))
        bench_totals = {
            r: sum(
                min(batch_size, count - int(s))
                for task in schedule['tasks'][r]
                for s in task['batch_starts']
            )
            for r in ranks
        }
        _launch_stage_workers(root, 'bench', ranks, attempt, totals=bench_totals)
        # Finalize any sharded tail config
        for name in pending:
            store = BatchStore(root, run, name)
            if not (store.folder / 'complete.json').exists():
                store.complete_rows()

    print('[report] Scoring COCO metrics & building ZIP...', flush=True)
    return build_report(root)


def build_report(output, *, score_fn=None) -> dict:
    """Score all completed configs with COCO metrics (BLEU/METEOR/ROUGE-L/CIDEr), write CSV/JSON & ZIP."""
    if score_fn is None:
        from internvl_benchmark.scoring import score_rows as score_fn

    root = Path(output).resolve()
    run = read_run(root)
    exp = run['experiment']
    k = int(exp['k'])
    count = int(exp['count'])

    summary_rows = []
    for cfg in exp['head_configs']:
        name = cfg['name']
        store = BatchStore(root, run, name)
        preds = store.finalized_rows()
        scores = score_fn(preds, count)
        metrics = scores['metrics'] if isinstance(scores, dict) and isinstance(scores.get('metrics'), dict) else scores
        complete_meta = read_json(store.folder / 'complete.json')
        row = dict(
            name=name,
            layer=cfg['layer'],
            heads=cfg['heads'],
            num_heads=len(cfg['heads']),
            k=k,
            count=len(preds),
            elapsed_s=round(float(complete_meta.get('elapsed_s', 0.0)), 2),
            **{mk: float(mv) for mk, mv in metrics.items() if isinstance(mv, (int, float))},
        )
        summary_rows.append(row)

    summary = dict(
        schema=SCHEMA,
        fingerprint=run['fingerprint'],
        k=k,
        count=count,
        results=summary_rows,
    )
    summary_json = safe_path(root, 'summary.json')
    atomic_json(summary_json, summary)

    summary_csv = safe_path(root, 'summary.csv')
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with summary_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in summary_rows:
                writer.writerow(r)

    zip_path = safe_path(root, 'head_topk_results.zip')
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ('run.json', 'summary.json', 'summary.csv', 'scores/export/manifest.json'):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        for cfg in exp['head_configs']:
            folder = safe_path(root, 'configs', config_folder_name(cfg['name'], k))
            for fname in ('predictions.jsonl', 'complete.json', 'selection.json'):
                p = folder / fname
                if p.is_file():
                    zf.write(p, arcname=f"configs/{folder.name}/{fname}")

    return dict(summary=summary, summary_json=str(summary_json), summary_csv=str(summary_csv), zip_path=str(zip_path))
