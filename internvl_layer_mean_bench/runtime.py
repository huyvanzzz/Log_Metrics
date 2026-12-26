"""Controller for 24-layer test mean-query extraction and 2-GPU Layer 7-20 Top-76 benchmark."""

from __future__ import annotations

import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

import numpy as np

from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl
from internvl_map_predictor.extract import finalize_24layer_array
from .config import (
    ADAPTER_REPO,
    ADAPTER_REVISION,
    BENCH_BATCH_SIZE,
    DEFAULT_LAYERS,
    DEFAULT_TOP_K,
    EXTRACT_BATCH_SIZE,
    EXTRACT_CHUNK_SIZE,
    LAYERS,
    SCHEMA,
    VISUAL,
    config_name,
    split_layers_for_gpus,
    validate_layers,
    validate_top_k,
)
from .selection import select_topk_layers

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


def _resolve_precomputed_attn(path_str: str, test_count: int) -> Path:
    p = Path(path_str).resolve()
    if p.is_dir():
        p = p / 'test_mean_attn_24layer.npy'
    if not p.is_file():
        raise FileNotFoundError(f'PRECOMPUTED_TEST_ATTN not found: {p}')
    mm = np.load(p, mmap_mode='r')
    if mm.shape != (int(test_count), LAYERS, VISUAL):
        raise ValueError(f'PRECOMPUTED_TEST_ATTN shape {mm.shape} != {(int(test_count), LAYERS, VISUAL)}')
    return p


def _spawn_workers(
    root: Path,
    phase: str,
    assignments: list[tuple[int, str, int]],
    *,
    use_go_barrier: bool = False,
) -> None:
    """Spawn 1 or 2 GPU subprocess workers with live tqdm progress bars."""
    from tqdm.auto import tqdm

    attempt = uuid.uuid4().hex[:8]
    go_file = root / 'go.json'
    if use_go_barrier:
        go_file.unlink(missing_ok=True)

    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}
    for rank, label, r_total in assignments:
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
            'internvl_layer_mean_bench.worker',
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
        procs[rank] = (proc, handle, log_path, label, int(r_total))
        _PROCESSES[proc.pid] = proc

    bars = {}
    total_bar = None
    try:
        total_units = sum(int(r_total) for _, _, r_total in assignments)
        for pos, (rank, label, r_total) in enumerate(assignments):
            bars[rank] = tqdm(total=max(1, int(r_total)), desc=f'GPU {rank} ({label})', position=pos)
            bars[rank].set_postfix(stage='starting')
        if len(assignments) > 1:
            total_bar = tqdm(total=max(1, total_units), desc=f'Total ({phase})', position=len(assignments))

        go_sent = False
        while True:
            states = {}
            all_done = True
            total_done = 0
            for rank, (proc, _h, log_path, label, r_total) in procs.items():
                sp = root / f'status_{phase}_rank{rank}.json'
                st = read_json(sp) if sp.exists() else {}
                rc = proc.poll()
                state_val = st.get('state', 'starting')
                states[rank] = state_val
                if state_val == 'failed' or (rc is not None and (rc != 0 or state_val != 'done')):
                    raise RuntimeError(
                        f'Worker {phase} ({label}) rank {rank} failed rc={rc} (see {log_path}): {st.get("error")}'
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
        for rank, (proc, handle, _lp, _lb, _rt) in procs.items():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            handle.close()
            _PROCESSES.pop(proc.pid, None)


def prepare_layer_mean_run(
    output,
    *,
    projected_cache_input: str = '',
    merged_model_input: str = '',
    base_input: str = '',
    prepared_input: str = '',
    precomputed_test_attn: str = '',
    layers=DEFAULT_LAYERS,
    top_k: int = DEFAULT_TOP_K,
    batch_size: int = BENCH_BATCH_SIZE,
    extract_batch_size: int = EXTRACT_BATCH_SIZE,
    extract_chunk_size: int = EXTRACT_CHUNK_SIZE,
    run_preflight: bool = True,
) -> dict:
    """Resolve merged LoRA model, projected cache, and 16,817 test rows with exact question_positions."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    valid_layers = validate_layers(list(layers))
    valid_k = validate_top_k(int(top_k))

    if (
        (root / 'run.json').exists()
        and (root / 'execution.json').exists()
        and (root / 'test_inputs.jsonl').exists()
    ):
        run = read_json(root / 'run.json')
        if (
            run.get('schema') == SCHEMA
            and int(run.get('top_k', -1)) == valid_k
            and int(run.get('batch_size', -1)) == int(batch_size)
        ):
            changed = False
            if run.get('layers') != valid_layers:
                run['layers'] = valid_layers
                changed = True
            if precomputed_test_attn and run.get('precomputed_test_attn') != str(precomputed_test_attn):
                run['precomputed_test_attn'] = str(precomputed_test_attn)
                changed = True
            if changed:
                atomic_json(root / 'run.json', run)
            return dict(
                test_count=int(run['test_count']),
                layers=run['layers'],
                top_k=valid_k,
                gpu_split=split_layers_for_gpus(run['layers'], 2),
                reused=True,
            )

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

    atomic_jsonl(root / 'test_inputs.jsonl', test_rows)
    atomic_json(root / 'execution.json', execution)
    atomic_json(
        root / 'run.json',
        dict(
            schema=SCHEMA,
            source=source,
            query_policy='mean_question_tokens_exact_map_eq1',
            layers=valid_layers,
            top_k=valid_k,
            test_count=len(test_rows),
            batch_size=int(batch_size),
            extract_batch_size=int(extract_batch_size),
            extract_chunk_size=int(extract_chunk_size),
            precomputed_test_attn=str(precomputed_test_attn or ''),
            run_preflight=bool(run_preflight),
        ),
    )
    return dict(
        test_count=len(test_rows),
        layers=valid_layers,
        top_k=valid_k,
        gpu_split=split_layers_for_gpus(valid_layers, 2),
        reused=False,
    )


def run_extract_and_select(output, *, num_gpus: int = 2) -> dict:
    """Extract & save full 24-layer test mean-query attention (or reuse PRECOMPUTED_TEST_ATTN), then select Top-K."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    test_count = int(run['test_count'])
    chunk_size = int(run['extract_chunk_size'])

    pre = run.get('precomputed_test_attn', '')
    if pre:
        attn_path = _resolve_precomputed_attn(pre, test_count)
    else:
        attn_dir = root / 'attention_24layer'
        attn_path = attn_dir / 'test_mean_attn_24layer.npy'
        chunks_dir = attn_dir / 'test_chunks'
        if not attn_path.is_file():
            shards = _split_chunks(test_count, chunk_size, num_gpus=num_gpus)
            atomic_json(root / 'test_extract_schedule.json', dict(shards=shards))
            assignments = [
                (r, f'extract_24layer', sum(min(chunk_size, test_count - int(s)) for s in shards[r]))
                for r in range(len(shards))
                if shards[r]
            ]
            _spawn_workers(root, 'extract_test', assignments)
            finalize_24layer_array(chunks_dir, test_count, chunk_size, attn_path)

            mm = np.load(attn_path, mmap_mode='r')
            if mm.shape != (test_count, LAYERS, VISUAL) or mm.dtype != np.float16:
                raise ValueError(f'Finalized array invalid: shape={mm.shape}, dtype={mm.dtype}')
            del mm
            atomic_json(
                attn_dir / 'test_mean_attn_meta.json',
                dict(
                    file=attn_path.name,
                    shape=[test_count, LAYERS, VISUAL],
                    dtype='float16',
                    query_policy=run.get('query_policy', 'mean_question_tokens_exact_map_eq1'),
                    source=run.get('source', {}),
                ),
            )
            shutil.rmtree(chunks_dir, ignore_errors=True)

    sel_stats = select_topk_layers(
        attn_path,
        layers=[int(l) for l in run['layers']],
        top_k=int(run['top_k']),
        out_root=root,
    )
    return dict(attention_path=str(attn_path), selection_stats=sel_stats)


def build_report(output, *, score_fn=None) -> dict:
    """Score all configured layers via drivevqa_eval.score.score_rows and bundle compact results ZIP."""
    if score_fn is None:
        from drivevqa_eval.score import score_rows as score_fn

    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['test_count'])
    batch_size = int(run['batch_size'])
    top_k = int(run['top_k'])
    layers = [int(l) for l in run['layers']]

    summary_rows = []
    full_scores = {}
    for layer in layers:
        cname = config_name(layer, top_k)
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
        full_scores[cname] = scored
        metrics = scored['metrics']
        display = scored.get('metrics_display', {})
        acc = scored['acc']
        raw_cider = float(metrics['CIDEr'])
        disp_cider = float(display['CIDEr']) if 'CIDEr' in display else raw_cider / 10.0

        summary_rows.append(
            dict(
                layer=layer,
                config=cname,
                k=top_k,
                count=count,
                elapsed_s=round(elapsed_s, 2),
                acc_overall=round(float(acc['overall']['acc']), 6),
                acc_yes_no=round(float(acc['yes_no']['acc']), 6),
                acc_labels=round(float(acc['labels']['acc']), 6),
                **{mk: round(float(mv), 6) for mk, mv in metrics.items()},
                display_CIDEr=round(disp_cider, 6),
            )
        )

    report = dict(
        schema=run['schema'],
        test_count=count,
        top_k=top_k,
        layers=layers,
        selection_stats=read_json(root / 'configs' / 'selection_stats.json')
        if (root / 'configs' / 'selection_stats.json').exists()
        else {},
        results=summary_rows,
        detailed_scores=full_scores,
    )
    report_json = root / 'report.json'
    atomic_json(report_json, report)

    summary_csv = root / 'summary.csv'
    if summary_rows:
        with summary_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            for r in summary_rows:
                writer.writerow(r)

    zip_path = root / f'layer_mean_top{top_k}_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in (
            'run.json',
            'attention_24layer/test_mean_attn_meta.json',
            'configs/selection_stats.json',
            'summary.csv',
            'report.json',
        ):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        for layer in layers:
            cname = config_name(layer, top_k)
            p = root / 'configs' / cname / 'predictions.jsonl'
            if p.is_file():
                zf.write(p, arcname=f'configs/{cname}/predictions.jsonl')
        for pf in sorted(root.glob('preflight_rank*.json')):
            zf.write(pf, arcname=pf.name)

    return dict(
        report=report,
        report_json=str(report_json),
        summary_csv=str(summary_csv),
        zip_path=str(zip_path),
    )


def run_benchmark_and_score(output, *, num_gpus: int = 2) -> dict:
    """Run pending layers split evenly across 2 GPUs, then score all layers with drivevqa_eval."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['test_count'])
    batch_size = int(run['batch_size'])
    top_k = int(run['top_k'])
    layers = [int(l) for l in run['layers']]

    pending = [l for l in layers if not _config_complete(root, config_name(l, top_k), count, batch_size)]
    if pending:
        shards = split_layers_for_gpus(pending, num_gpus=num_gpus)
        atomic_json(root / 'benchmark_schedule.json', dict(shards=shards))
        assignments = [
            (r, f'L{shards[r][0]}..L{shards[r][-1]} ({len(shards[r])}L)', len(shards[r]) * count)
            for r in range(len(shards))
        ]
        _spawn_workers(root, 'benchmark_layers', assignments, use_go_barrier=True)

    print('[report] Scoring all layers with drivevqa_eval.score.score_rows & building ZIP...', flush=True)
    return build_report(root)
