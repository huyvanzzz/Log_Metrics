"""Controller for 2-GPU MAP QCTS pre-LLM benchmark: GPU0=QCTS_top64, GPU1=QCTS_div64."""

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
from .diversity import select_diversity_all
from .qcts import CONFIG_NAMES, DEFAULT_REFERENCE_QUESTION, select_qcts_layers_and_top_k
from .reference import extract_reference_attention

_PROCESSES: dict[int, subprocess.Popen] = {}


def _split_batch_starts(count: int, batch_size: int, num_gpus: int = 2) -> list[list[int]]:
    all_starts = list(range(0, int(count), int(batch_size)))
    if num_gpus <= 1:
        return [all_starts]
    n = len(all_starts)
    return [all_starts[(r * n) // num_gpus:((r + 1) * n) // num_gpus] for r in range(num_gpus)]


def _config_complete(root: Path, config_name: str, count: int, batch_size: int) -> bool:
    batches_dir = root / 'configs' / config_name / 'batches'
    for s in range(0, count, batch_size):
        if (
            not (batches_dir / f'batch_{s:06d}.jsonl').exists()
            or not (batches_dir / f'batch_{s:06d}.timing.json').exists()
        ):
            return False
    return True


def prepare_map_qcts_run(
    output,
    *,
    attention_input: str = '',
    projected_cache_input: str = '',
    merged_model_input: str = '',
    base_input: str = '',
    prepared_input: str = '',
    reference_question: str = DEFAULT_REFERENCE_QUESTION,
    top_k: int = 64,
    k0: int = 48,
    batch_size: int = 8,
    ref_batch_size: int = 4,
    run_preflight: bool = True,
) -> dict:
    """Validate export/cache/model, extract reference attention, build QCTS_top64 & QCTS_div64."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (
        (root / 'run.json').exists()
        and (root / 'execution.json').exists()
        and (root / 'qcts_stats.json').exists()
    ):
        run = read_json(root / 'run.json')
        if (
            run.get('configs') == list(CONFIG_NAMES)
            and run.get('reference_question') == reference_question
            and int(run.get('k', -1)) == int(top_k)
            and int(run.get('k0', -1)) == int(k0)
            and int(run.get('batch_size', -1)) == int(batch_size)
        ):
            return read_json(root / 'qcts_stats.json')

    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.runtime import find_cache
    from internvl_benchmark.cache import CacheReader
    from internvl_topk_benchmark.data import align_rows, find_export, open_export
    from internvl_topk_benchmark.runtime import _model_for_export

    reader = open_export(find_export(attention_input))
    measurement = reader.metadata['measurement']
    cache = validate_analysis_cache(
        find_cache(projected_cache_input),
        model_identity=measurement['model']['base'],
    )
    if cache_identity(cache) != measurement['cache']:
        raise ValueError('Cache identity differs from prompt attention export')

    artifact, artifacts = _model_for_export(
        reader, root, merged_model_input, base_input, prepared_input
    )
    rows = prepare_test_inputs(artifacts, cache)
    align_rows(rows, reader.samples)

    ref_attention, frame_to_slot = extract_reference_attention(
        root,
        model_dir=artifact['path'],
        cache_receipt=cache,
        rows=rows,
        reference_question=reference_question,
        batch_size=int(ref_batch_size),
    )

    frame_indices = np.array([int(r['feature_index']) for r in rows], dtype=np.int64)
    frame_slots = np.array([frame_to_slot[int(f)] for f in frame_indices], dtype=np.int64)

    l_star, p_star, sel_top64, qcts_stats = select_qcts_layers_and_top_k(
        reader.array,
        ref_attention,
        frame_slots,
        k=int(top_k),
        questions=[r.get('question', '') for r in rows],
    )
    sel_div64 = select_diversity_all(
        p_star,
        frame_indices,
        CacheReader(cache),
        k=int(top_k),
        k0=int(k0),
    )

    if len(rows) > 0:
        overlaps = [
            len(set(a.tolist()).intersection(b.tolist()))
            for a, b in zip(sel_top64, sel_div64)
        ]
        mean_overlap = float(np.mean(overlaps))
    else:
        mean_overlap = 0.0

    qcts_stats['reference_question'] = reference_question
    qcts_stats['k0'] = int(k0)
    qcts_stats['mean_overlap_top64_vs_div64'] = mean_overlap

    for cname, sel in (('QCTS_top64', sel_top64), ('QCTS_div64', sel_div64)):
        cdir = root / 'configs' / cname
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / 'selection.npy', sel)

    np.save(root / 'l_star.npy', l_star)
    atomic_jsonl(root / 'inputs.jsonl', rows)
    atomic_json(root / 'execution.json', dict(model_dir=artifact['path'], cache_receipt=cache))
    atomic_json(
        root / 'run.json',
        dict(
            schema='internvl-map-qcts-v1',
            configs=list(CONFIG_NAMES),
            reference_question=reference_question,
            k=int(top_k),
            k0=int(k0),
            batch_size=int(batch_size),
            ref_batch_size=int(ref_batch_size),
            count=len(rows),
            run_preflight=bool(run_preflight),
        ),
    )
    atomic_json(root / 'qcts_stats.json', qcts_stats)
    return qcts_stats


def _launch_two_gpu_workers(
    root: Path,
    pending_configs: list[str],
    count: int,
    attempt: str,
    *,
    batch_size: int = 8,
    sharded_single: bool = False,
):
    from tqdm.auto import tqdm

    go_file = root / 'go.json'
    go_file.unlink(missing_ok=True)
    sched_path = root / 'shard_schedule.json'
    if sharded_single and len(pending_configs) == 1:
        cname = pending_configs[0]
        shards = _split_batch_starts(count, batch_size, num_gpus=2)
        atomic_json(sched_path, dict(attempt=attempt, config=cname, shards=shards))
        assignments = [
            (r, cname, sum(min(batch_size, count - int(s)) for s in shards[r]))
            for r in range(len(shards))
            if shards[r]
        ]
    else:
        sched_path.unlink(missing_ok=True)
        assignments = [(rank, cname, count) for rank, cname in enumerate(pending_configs)]

    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}
    for rank, cname, r_total in assignments:
        sp = root / f'status_rank{rank}.json'
        sp.unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
        env['PYTHONPATH'] = os.pathsep.join(
            [source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
        )
        log_path = root / f'worker_rank{rank}_{cname}.log'
        handle = log_path.open('a', encoding='utf-8')
        proc = subprocess.Popen(
            [
                sys.executable,
                '-m',
                'internvl_map_qcts.worker',
                '--root',
                str(root),
                '--rank',
                str(rank),
                '--config',
                cname,
                '--attempt',
                attempt,
            ],
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        procs[rank] = (proc, handle, log_path, cname, r_total)
        _PROCESSES[proc.pid] = proc

    bars = {}
    total_bar = None
    try:
        total_samples = sum(r_total for _, _, r_total in assignments)
        for rank, cname, r_total in assignments:
            bars[rank] = tqdm(
                total=r_total, desc=f'GPU {rank} ({cname})', unit='sample', position=rank
            )
            bars[rank].set_postfix(stage='loading_model')
        total_bar = tqdm(
            total=total_samples, desc='Total', unit='sample', position=len(assignments)
        )

        go_sent = False
        while True:
            states = {}
            all_done = True
            total_done = 0
            for rank, (proc, _h, log_path, cname, r_total) in procs.items():
                sp = root / f'status_rank{rank}.json'
                st = read_json(sp) if sp.exists() else {}
                rc = proc.poll()
                state_val = st.get('state', 'starting')
                states[rank] = state_val
                if state_val == 'failed' or (
                    rc is not None and (rc != 0 or state_val != 'done')
                ):
                    raise RuntimeError(
                        f'Worker {cname} rank {rank} failed rc={rc} (see {log_path}): {st.get("error")}'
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
        for rank, (proc, handle, _lp, _cn, _rt) in procs.items():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            handle.close()
            _PROCESSES.pop(proc.pid, None)


def build_report(output, *, score_fn=None) -> dict:
    if score_fn is None:
        from internvl_benchmark.scoring import score_rows as score_fn

    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['count'])
    batch_size = int(run['batch_size'])
    k = int(run['k'])
    qcts_stats = read_json(root / 'qcts_stats.json') if (root / 'qcts_stats.json').exists() else {}

    summary_rows = []
    for cname in run['configs']:
        cdir = root / 'configs' / cname
        batches_dir = cdir / 'batches'
        preds = []
        elapsed_s = 0.0
        for s in range(0, count, batch_size):
            preds.extend(read_jsonl(batches_dir / f'batch_{s:06d}.jsonl'))
            elapsed_s += float(
                read_json(batches_dir / f'batch_{s:06d}.timing.json').get('elapsed_s', 0.0)
            )
        preds.sort(key=lambda r: int(r['eval_id']))
        if len(preds) != count:
            raise ValueError(f'{cname}: expected {count} predictions, got {len(preds)}')

        atomic_jsonl(cdir / 'predictions.jsonl', preds)
        scores = score_fn(preds, count)
        metrics = (
            scores['metrics']
            if isinstance(scores, dict) and isinstance(scores.get('metrics'), dict)
            else scores
        )
        row = dict(
            name=cname,
            k=k,
            count=count,
            elapsed_s=round(elapsed_s, 2),
            **{mk: float(mv) for mk, mv in metrics.items() if isinstance(mv, (int, float))},
        )
        summary_rows.append(row)

    summary = dict(
        schema=run['schema'],
        k=k,
        count=count,
        qcts_stats=qcts_stats,
        results=summary_rows,
    )
    summary_json = root / 'map_qcts_summary.json'
    atomic_json(summary_json, summary)

    summary_csv = root / 'map_qcts_summary.csv'
    if summary_rows:
        with summary_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            for r in summary_rows:
                writer.writerow(r)

    zip_path = root / 'map_qcts_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in (
            'run.json',
            'qcts_stats.json',
            'ref_meta.json',
            'map_qcts_summary.json',
            'map_qcts_summary.csv',
        ):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        for cname in run['configs']:
            p = root / 'configs' / cname / 'predictions.jsonl'
            if p.is_file():
                zf.write(p, arcname=f'configs/{cname}/predictions.jsonl')
        for pf in sorted(root.glob('preflight_rank*.json')):
            zf.write(pf, arcname=pf.name)

    return dict(
        summary=summary,
        summary_json=str(summary_json),
        summary_csv=str(summary_csv),
        zip_path=str(zip_path),
    )


def run_benchmark(output) -> dict:
    """Run GPU0=QCTS_top64 & GPU1=QCTS_div64 in parallel (resume-safe) + COCO metrics & ZIP."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['count'])
    batch_size = int(run['batch_size'])

    pending = [c for c in run['configs'] if not _config_complete(root, c, count, batch_size)]
    if pending:
        attempt = uuid.uuid4().hex[:8]
        sharded = len(pending) == 1
        _launch_two_gpu_workers(
            root,
            pending,
            count,
            attempt,
            batch_size=batch_size,
            sharded_single=sharded,
        )

    print('[report] Scoring COCO metrics & building ZIP...', flush=True)
    return build_report(root)
