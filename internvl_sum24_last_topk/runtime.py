"""2-GPU data-sharded controller + offline FLOPs + COCO scoring + ZIP for Sum24 last-query Top-K."""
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

_PROCESSES = {}


def split_batch_starts(count: int, batch_size: int, num_gpus: int = 2) -> list[list[int]]:
    """Split all batch start offsets evenly across `num_gpus` GPUs (no Base run)."""
    all_starts = list(range(0, int(count), int(batch_size)))
    if num_gpus <= 1:
        return [all_starts]
    shards = []
    n = len(all_starts)
    for r in range(num_gpus):
        lo = (r * n) // num_gpus
        hi = ((r + 1) * n) // num_gpus
        shards.append(all_starts[lo:hi])
    return shards


def compute_offline_flops(output, *, top_k: int, prompt_query_mode: str = 'last') -> dict:
    """Compute analytic prefill FLOPs offline using internvl_router.flops (with_router=False)."""
    from internvl_router.config import VISUAL_TOKENS
    from internvl_router.flops import mean_flops, physical_tokens

    root = Path(output).resolve()
    rows = read_jsonl(root / 'inputs.jsonl')
    prompt_lengths = np.asarray(
        [int(r.get('prompt_length', len(r['input_ids']))) for r in rows],
        dtype=np.int64,
    )
    k_array = np.full(len(prompt_lengths), int(top_k), dtype=np.int64)
    q_zeros = np.zeros(len(prompt_lengths), dtype=np.int64)

    stats = mean_flops(prompt_lengths, k_array, q_zeros, with_router=False)
    n_pruned = physical_tokens(prompt_lengths, k_array)
    n_base = physical_tokens(prompt_lengths, np.full(len(prompt_lengths), VISUAL_TOKENS, dtype=np.int64))

    report = dict(
        method='sum24_last_fixed_k',
        prompt_query_mode=str(prompt_query_mode),
        with_router=False,
        k=int(top_k),
        count=int(len(prompt_lengths)),
        mean_prompt_length=float(prompt_lengths.mean()),
        mean_physical_tokens_pruned=float(n_pruned.mean()),
        mean_physical_tokens_base=float(n_base.mean()),
        router_flops=stats['router'],
        llm_prefill_flops=stats['llm'],
        total_prefill_flops=stats['total'],
        base_llm_prefill_flops=stats['base_llm'],
        llm_prefill_gflops=stats['llm'] / 1e9,
        base_llm_prefill_gflops=stats['base_llm'] / 1e9,
        ratio_to_base=stats['ratio_to_base'],
        flops_reduction_pct=(1.0 - stats['ratio_to_base']) * 100.0,
    )
    atomic_json(root / 'prefill_flops_offline.json', report)
    return report


def _all_batches_complete(root: Path, count: int, batch_size: int) -> bool:
    batches_dir = root / 'topk_sharded' / 'batches'
    for s in range(0, count, batch_size):
        if not (batches_dir / f'batch_{s:06d}.jsonl').exists() or not (batches_dir / f'batch_{s:06d}.timing.json').exists():
            return False
    return True


def _launch_sharded_workers(root: Path, shards: list[list[int]], count: int, batch_size: int, attempt: str):
    from tqdm.auto import tqdm

    sharded_dir = root / 'topk_sharded'
    sharded_dir.mkdir(parents=True, exist_ok=True)
    go_file = sharded_dir / 'go.json'
    go_file.unlink(missing_ok=True)
    atomic_json(sharded_dir / 'schedule.json', dict(attempt=attempt, shards=shards, count=count, batch_size=batch_size))

    ranks = [r for r, sh in enumerate(shards) if sh]
    totals = {r: sum(min(batch_size, count - int(s)) for s in shards[r]) for r in ranks}
    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}
    for rank in ranks:
        sp = sharded_dir / f'status_rank{rank}.json'
        sp.unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
        env['PYTHONPATH'] = os.pathsep.join([source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
        log_path = sharded_dir / f'worker_rank{rank}.log'
        handle = log_path.open('a', encoding='utf-8')
        proc = subprocess.Popen(
            [sys.executable, '-m', 'internvl_sum24_last_topk.worker', '--root', str(root), '--rank', str(rank), '--attempt', attempt],
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        procs[rank] = (proc, handle, log_path)
        _PROCESSES[proc.pid] = proc

    bars = {}
    total_bar = None
    try:
        total_samples = sum(totals.values())
        for idx, rank in enumerate(ranks):
            bars[rank] = tqdm(total=totals[rank], desc=f'[sum24_topK] GPU {rank}', unit='sample', position=idx)
            bars[rank].set_postfix(stage='loading_model')
        total_bar = tqdm(total=total_samples, desc='[sum24_topK] Total', unit='sample', position=len(ranks))

        go_sent = False
        while True:
            states = {}
            all_done = True
            total_done = 0
            for rank, (proc, _h, log_path) in procs.items():
                sp = sharded_dir / f'status_rank{rank}.json'
                st = read_json(sp) if sp.exists() else {}
                rc = proc.poll()
                state_val = st.get('state', 'starting')
                states[rank] = state_val
                if state_val == 'failed' or (rc is not None and (rc != 0 or state_val != 'done')):
                    raise RuntimeError(f'Sum24 Top-K worker rank {rank} failed rc={rc} (see {log_path}): {st.get("error")}')

                done_r = int(st.get('processed', 0))
                if state_val == 'done':
                    done_r = max(done_r, totals[rank])
                total_done += done_r

                delta_r = done_r - bars[rank].n
                if delta_r > 0:
                    bars[rank].update(delta_r)
                bars[rank].set_postfix(stage=st.get('stage', state_val))
                if rc is None or state_val != 'done':
                    all_done = False

            delta_total = total_done - total_bar.n
            if delta_total > 0:
                total_bar.update(delta_total)

            if not go_sent and all(s in ('ready', 'running', 'done') for s in states.values()):
                atomic_json(go_file, dict(attempt=attempt, started=time.time()))
                go_sent = True

            if all_done:
                if total_bar.n < total_samples:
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


def finalize_and_report(output, *, score_fn=None) -> dict:
    """Merge 2-GPU Top-K batches in exact 0..N-1 order, score COCO metrics, attach FLOPs & ZIP."""
    if score_fn is None:
        from internvl_benchmark.scoring import score_rows as score_fn

    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['policy']['test_count'])
    batch_size = int(run['policy']['batch_size'])
    k = int(run['policy']['k'])

    batches_dir = root / 'topk_sharded' / 'batches'
    all_rows = []
    total_elapsed = 0.0
    per_rank_elapsed = {}
    for s in range(0, count, batch_size):
        brows = read_jsonl(batches_dir / f'batch_{s:06d}.jsonl')
        tmeta = read_json(batches_dir / f'batch_{s:06d}.timing.json')
        all_rows.extend(brows)
        el = float(tmeta.get('elapsed_s', 0.0))
        total_elapsed += el
        rk = str(tmeta.get('rank', 0))
        per_rank_elapsed[rk] = per_rank_elapsed.get(rk, 0.0) + el

    all_rows.sort(key=lambda r: int(r['eval_id']))
    if len(all_rows) != count:
        raise ValueError(f'Expected {count} predictions, got {len(all_rows)}')

    preds_path = root / 'topk_sharded' / 'predictions.jsonl'
    atomic_jsonl(preds_path, all_rows)

    scores = score_fn(all_rows, count)
    metrics = scores['metrics'] if isinstance(scores, dict) and isinstance(scores.get('metrics'), dict) else scores
    flops_path = root / 'prefill_flops_offline.json'
    flops = read_json(flops_path) if flops_path.exists() else compute_offline_flops(root, top_k=k)

    wall_est_s = max(per_rank_elapsed.values()) if per_rank_elapsed else total_elapsed
    result_row = dict(
        name=f'sum24_last_top{k}',
        k=k,
        count=count,
        gpu_sum_elapsed_s=round(total_elapsed, 2),
        wall_2gpu_elapsed_s=round(wall_est_s, 2),
        prefill_gflops=round(float(flops['llm_prefill_gflops']), 2),
        base_prefill_gflops=round(float(flops['base_llm_prefill_gflops']), 2),
        prefill_pct_base=round(float(flops['ratio_to_base']) * 100.0, 2),
        **{mk: float(mv) for mk, mv in metrics.items() if isinstance(mv, (int, float))},
    )
    summary = dict(result=result_row, flops=flops, scoring=scores, per_rank_elapsed_s=per_rank_elapsed)
    summary_json = root / 'sum24_last_topk_summary.json'
    atomic_json(summary_json, summary)

    summary_csv = root / 'sum24_last_topk_summary.csv'
    with summary_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(result_row.keys()))
        writer.writeheader()
        writer.writerow(result_row)

    zip_path = root / f'sum24_last_top{k}_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in (
            'run.json',
            'prefill_flops_offline.json',
            'sum24_last_topk_summary.json',
            'sum24_last_topk_summary.csv',
            'topk_sharded/predictions.jsonl',
            'benchmark/top_k/selection.json',
        ):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)

    return dict(
        summary=summary,
        summary_json=str(summary_json),
        summary_csv=str(summary_csv),
        zip_path=str(zip_path),
    )


def run_sharded_topk(output, *, num_gpus: int = 2) -> dict:
    """Run 2-GPU data-sharded Top-K benchmark (NO Base run) + COCO scoring + ZIP."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['policy']['test_count'])
    batch_size = int(run['policy']['batch_size'])

    if not _all_batches_complete(root, count, batch_size):
        shards = split_batch_starts(count, batch_size, num_gpus=num_gpus)
        attempt = uuid.uuid4().hex[:8]
        _launch_sharded_workers(root, shards, count, batch_size, attempt)

    print('[report] Scoring COCO metrics & building ZIP...', flush=True)
    return finalize_and_report(root)
