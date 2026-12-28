"""2-GPU controller for Oracle QCTS-mean_div76 (K=76, K0=57) on InternVL2.5-2B."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile

import numpy as np

from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl
from internvl_map_predictor.config import (
    ADAPTER_REPO,
    ADAPTER_REVISION,
    BENCH_BATCH_SIZE,
    EXTRACT_BATCH_SIZE,
    EXTRACT_CHUNK_SIZE,
    LAYERS,
    REFERENCE_QUESTION,
    VISUAL,
)
from internvl_map_predictor.data import build_ref_rows
from internvl_map_predictor.extract import (
    _atomic_npy,
    compute_qcts_from_24layer,
    finalize_24layer_array,
)

SCHEMA = 'internvl-qcts-mean-div76-v1'
CONFIG_NAME = 'QCTS_mean_div76'
K = 76
K0 = 57

_PROCESSES: dict[int, subprocess.Popen] = {}


def _split_chunks(count: int, chunk_size: int, num_gpus: int = 2) -> list[list[int]]:
    starts = list(range(0, int(count), int(chunk_size)))
    if num_gpus <= 1:
        return [starts]
    n = len(starts)
    return [starts[(r * n) // num_gpus:((r + 1) * n) // num_gpus] for r in range(num_gpus)]


def _config_complete(root: Path, cname: str, count: int, batch_size: int) -> bool:
    batches_dir = root / 'configs' / cname / 'batches'
    for s in range(0, count, batch_size):
        if (
            not (batches_dir / f'batch_{s:06d}.jsonl').exists()
            or not (batches_dir / f'batch_{s:06d}.timing.json').exists()
        ):
            return False
    return True


def _resolve_attn_file(path_str: str, expected_shape: tuple[int, int, int], default_name: str) -> Path:
    p = Path(path_str).resolve()
    if p.is_dir():
        p = p / default_name
    if not p.is_file():
        raise FileNotFoundError(f'Attention file not found: {p}')
    mm = np.load(p, mmap_mode='r')
    if mm.shape != expected_shape:
        raise ValueError(f'Attention shape {mm.shape} != expected {expected_shape} ({p})')
    return p


def _spawn_workers(
    root: Path,
    phase: str,
    assignments: list[tuple[int, int]],
    *,
    use_go_barrier: bool = False,
) -> None:
    from tqdm.auto import tqdm

    attempt = uuid.uuid4().hex[:8]
    go_file = root / 'go.json'
    if use_go_barrier:
        go_file.unlink(missing_ok=True)

    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}
    for rank, r_total in assignments:
        sp = root / f'status_{phase}_rank{rank}.json'
        sp.unlink(missing_ok=True)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(rank),
            PYTHONUNBUFFERED='1',
            USE_TF='0',
            USE_FLAX='0',
            USE_TORCH='1',
        )
        env['PYTHONPATH'] = os.pathsep.join(
            [source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
        )
        log_path = root / f'worker_{phase}_rank{rank}.log'
        handle = log_path.open('a', encoding='utf-8')
        cmd = [
            sys.executable,
            '-m',
            'internvl_qcts_mean_div76.worker',
            '--root',
            str(root),
            '--phase',
            phase,
            '--rank',
            str(rank),
            '--attempt',
            attempt,
        ]
        proc = subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT)
        procs[rank] = (proc, handle, log_path, int(r_total))
        _PROCESSES[proc.pid] = proc

    bars = {}
    total_bar = None
    try:
        total_units = sum(int(r_total) for _, r_total in assignments)
        for pos, (rank, r_total) in enumerate(assignments):
            bars[rank] = tqdm(total=max(1, int(r_total)), desc=f'GPU {rank} ({phase})', position=pos)
            bars[rank].set_postfix(stage='starting')
        if len(assignments) > 1:
            total_bar = tqdm(total=max(1, total_units), desc=f'Total ({phase})', position=len(assignments))

        go_sent = False
        while True:
            states = {}
            all_done = True
            total_done = 0
            for rank, (proc, _h, log_path, r_total) in procs.items():
                sp = root / f'status_{phase}_rank{rank}.json'
                st = read_json(sp) if sp.exists() else {}
                rc = proc.poll()
                state_val = st.get('state', 'starting')
                states[rank] = state_val
                if state_val == 'failed' or (rc is not None and (rc != 0 or state_val != 'done')):
                    raise RuntimeError(
                        f'Worker {phase} rank {rank} failed rc={rc} (see {log_path}): {st.get("error")}'
                    )
                done_r = int(st.get('processed', 0))
                if state_val == 'done':
                    done_r = max(done_r, r_total)
                total_done += done_r
                delta_r = done_r - bars[rank].n
                if delta_r > 0:
                    bars[rank].update(delta_r)
                bars[rank].set_postfix(stage=st.get('stage', state_val))
                if rc is None or state_val != 'done':
                    all_done = False

            if total_bar is not None:
                delta_total = total_done - total_bar.n
                if delta_total > 0:
                    total_bar.update(delta_total)

            if use_go_barrier and not go_sent and all(s in ('ready', 'running', 'done') for s in states.values()):
                atomic_json(go_file, dict(attempt=attempt, started=time.time()))
                go_sent = True

            if all_done:
                if total_bar is not None and total_bar.n < total_units:
                    total_bar.update(total_units - total_bar.n)
                break
            time.sleep(1.0)
    finally:
        for bar in bars.values():
            bar.close()
        if total_bar is not None:
            total_bar.close()
        for rank, (proc, handle, _lp, _rt) in procs.items():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            handle.close()
            _PROCESSES.pop(proc.pid, None)


def prepare_qcts_mean_div76_run(
    output,
    *,
    projected_cache_input: str = '',
    precomputed_test_attn: str = '',
    precomputed_test_ref_attn: str = '',
    merged_model_input: str = '',
    base_input: str = '',
    prepared_input: str = '',
    batch_size: int = BENCH_BATCH_SIZE,
    extract_batch_size: int = EXTRACT_BATCH_SIZE,
    extract_chunk_size: int = EXTRACT_CHUNK_SIZE,
    run_preflight: bool = False,
) -> dict:
    """Resolve test inputs & precomputed 24-layer test attention, build unique-frame ref rows."""
    if not precomputed_test_attn:
        raise ValueError('precomputed_test_attn (test_mean_attn_24layer.npy) is required')

    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)

    if (root / 'run.json').exists() and (root / 'execution.json').exists() and (root / 'test_inputs.jsonl').exists():
        run = read_json(root / 'run.json')
        if run.get('schema') == SCHEMA and int(run.get('batch_size', -1)) == int(batch_size):
            return run

    os.environ['USE_TF'] = '0'
    os.environ['USE_FLAX'] = '0'
    os.environ['USE_TORCH'] = '1'

    from internvl_online_pruning.artifacts import resolve_inputs

    test_rows, source, execution = resolve_inputs(
        root,
        adapter_repo='' if merged_model_input else ADAPTER_REPO,
        adapter_revision='' if merged_model_input else ADAPTER_REVISION,
        merged_model_input=merged_model_input,
        projected_cache_input=projected_cache_input,
        base_input=base_input,
        prepared_input=prepared_input,
    )
    model_dir = execution['model_dir']

    test_attn_path = _resolve_attn_file(
        precomputed_test_attn,
        (len(test_rows), LAYERS, VISUAL),
        'test_mean_attn_24layer.npy',
    )

    unique_fidx = list(dict.fromkeys(int(r['feature_index']) for r in test_rows))
    fidx_to_slot = {fidx: slot for slot, fidx in enumerate(unique_fidx)}
    test_frame_indices = np.array([int(r['feature_index']) for r in test_rows], dtype=np.int64)
    test_frame_slots = np.array([fidx_to_slot[int(r['feature_index'])] for r in test_rows], dtype=np.int64)
    ref_rows = build_ref_rows(unique_fidx, model_dir, REFERENCE_QUESTION)

    ref_attn_str = ''
    if precomputed_test_ref_attn:
        ref_attn_str = str(
            _resolve_attn_file(
                precomputed_test_ref_attn,
                (len(ref_rows), LAYERS, VISUAL),
                'test_ref_mean_attn_24layer.npy',
            )
        )

    _atomic_npy(root / 'test_frame_indices.npy', test_frame_indices)
    _atomic_npy(root / 'test_frame_slots.npy', test_frame_slots)
    atomic_jsonl(root / 'test_inputs.jsonl', test_rows)
    atomic_jsonl(root / 'test_ref_inputs.jsonl', ref_rows)
    atomic_json(root / 'execution.json', execution)

    run = dict(
        schema=SCHEMA,
        source=source,
        config_name=CONFIG_NAME,
        k=K,
        k0=K0,
        reference_question=REFERENCE_QUESTION,
        test_count=len(test_rows),
        ref_count=len(ref_rows),
        batch_size=int(batch_size),
        extract_batch_size=int(extract_batch_size),
        extract_chunk_size=int(extract_chunk_size),
        precomputed_test_attn=str(test_attn_path),
        precomputed_test_ref_attn=ref_attn_str,
        run_preflight=bool(run_preflight),
    )
    atomic_json(root / 'run.json', run)
    return run


def run_ref_qcts_and_select(output, *, num_gpus: int = 2) -> dict:
    """Extract test_ref_mean_attn (if needed), run FP64 QCTS on test_mean_attn, then run MAP Eq. 4 div76."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    ref_count = int(run['ref_count'])
    test_count = int(run['test_count'])
    chunk_size = int(run['extract_chunk_size'])

    test_attn_path = Path(run['precomputed_test_attn']).resolve()
    if run.get('precomputed_test_ref_attn'):
        ref_attn_path = Path(run['precomputed_test_ref_attn']).resolve()
    else:
        attn_dir = root / 'attention_24layer'
        ref_attn_path = attn_dir / 'test_ref_mean_attn_24layer.npy'
        if not ref_attn_path.is_file():
            shards = _split_chunks(ref_count, chunk_size, num_gpus=num_gpus)
            atomic_json(root / 'ref_schedule.json', dict(shards=shards))
            assignments = [
                (r, sum(min(chunk_size, ref_count - int(s)) for s in shards[r]))
                for r in range(len(shards))
                if shards[r]
            ]
            _spawn_workers(root, 'extract_ref', assignments)
            finalize_24layer_array(attn_dir / 'ref_chunks', ref_count, chunk_size, ref_attn_path)

    qcts_dir = root / 'qcts'
    if (qcts_dir / 'p_star.npy').is_file() and (qcts_dir / 'qcts_stats.json').is_file():
        qcts_stats = read_json(qcts_dir / 'qcts_stats.json')
    else:
        test_rows = read_jsonl(root / 'test_inputs.jsonl')
        slots = np.load(root / 'test_frame_slots.npy')
        qcts_stats = compute_qcts_from_24layer(
            test_attn_path,
            ref_attn_path,
            slots,
            out_dir=qcts_dir,
            questions=[r.get('question', '') for r in test_rows],
        )

    cname = run['config_name']
    if not (root / 'configs' / cname / 'selection.npy').is_file():
        _spawn_workers(root, 'select', [(0, test_count)])

    return dict(
        qcts_stats=qcts_stats,
        selection_stats=read_json(root / 'configs' / 'selection_stats.json'),
    )


def build_report(output, *, score_fn=None) -> dict:
    """Score predictions strictly via drivevqa_eval.score.score_rows and bundle results ZIP."""
    if score_fn is None:
        from drivevqa_eval.score import score_rows as score_fn

    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    cname = run['config_name']
    count = int(run['test_count'])
    batch_size = int(run['batch_size'])

    cdir = root / 'configs' / cname
    batches_dir = cdir / 'batches'
    preds = []
    elapsed_s = 0.0
    for s in range(0, count, batch_size):
        preds.extend(read_jsonl(batches_dir / f'batch_{s:06d}.jsonl'))
        elapsed_s += float(read_json(batches_dir / f'batch_{s:06d}.timing.json').get('elapsed_s', 0.0))
    preds.sort(key=lambda r: int(r['eval_id']))
    if len(preds) != count:
        raise ValueError(f'{cname}: expected {count} predictions, got {len(preds)}')

    atomic_jsonl(cdir / 'predictions.jsonl', preds)
    scored = score_fn(preds, count)
    metrics = scored['metrics']
    acc = scored['acc']
    row = dict(
        config=cname,
        k=int(run['k']),
        k0=int(run['k0']),
        count=count,
        elapsed_s=round(elapsed_s, 2),
        acc_overall=round(float(acc['overall']['acc']), 6),
        acc_yes_no=round(float(acc['yes_no']['acc']), 6),
        acc_labels=round(float(acc['labels']['acc']), 6),
        **{mk: round(float(mv), 6) for mk, mv in metrics.items()},
        display_CIDEr=round(float(metrics['CIDEr']) / 10.0, 6),
    )

    report = dict(
        schema=run['schema'],
        test_count=count,
        qcts_stats=read_json(root / 'qcts' / 'qcts_stats.json') if (root / 'qcts' / 'qcts_stats.json').exists() else {},
        selection_stats=read_json(root / 'configs' / 'selection_stats.json') if (root / 'configs' / 'selection_stats.json').exists() else {},
        results=[row],
        detailed_scores={cname: scored},
    )
    report_json = root / 'report.json'
    atomic_json(report_json, report)

    summary_csv = root / 'summary.csv'
    with summary_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    zip_path = root / 'qcts_mean_div76_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in (
            'run.json',
            'qcts/qcts_stats.json',
            'configs/selection_stats.json',
            f'configs/{cname}/predictions.jsonl',
            'summary.csv',
            'report.json',
        ):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)

    return dict(
        report=report,
        report_json=str(report_json),
        summary_csv=str(summary_csv),
        zip_path=str(zip_path),
    )


def run_benchmark_and_score(output, *, num_gpus: int = 2) -> dict:
    """Split QCTS_mean_div76 (16,817 rows) across 2 GPUs (~30 min), then score with drivevqa_eval."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    cname = run['config_name']
    count = int(run['test_count'])
    batch_size = int(run['batch_size'])

    if not _config_complete(root, cname, count, batch_size):
        shards = _split_chunks(count, batch_size, num_gpus=num_gpus)
        atomic_json(root / 'shard_schedule.json', dict(config=cname, shards=shards))
        assignments = [
            (r, sum(min(batch_size, count - int(s)) for s in shards[r]))
            for r in range(len(shards))
            if shards[r]
        ]
        _spawn_workers(root, 'benchmark', assignments, use_go_barrier=True)

    print('[report] Scoring with drivevqa_eval.score.score_rows & building ZIP...', flush=True)
    return build_report(root)
