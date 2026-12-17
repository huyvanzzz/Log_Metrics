"""Controller for 2-GPU paired causal intervention: GPU0=L17_no_bias, GPU1=L16_plus_bias."""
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
from .selection import (
    CONFIG_NAMES,
    build_bias_mask,
    compute_paired_swap_selections,
    compute_priortr_s_last,
    compute_topk_selection,
)

_PROCESSES = {}


def find_priortr_prior_q(path: str = '') -> tuple[Path, dict]:
    """Locate prior_q.npy + manifest.json from a PriorTR export (internvl-priortr-scores-v1 or last)."""
    def _check_dir(folder: Path):
        manifest_candidates = [folder / 'manifest.json', folder.parent / 'manifest.json']
        for mf in manifest_candidates:
            if mf.is_file():
                meta = read_json(mf)
                q_file = folder / 'prior_q.npy'
                if not q_file.is_file():
                    q_file = mf.parent / 'export' / 'prior_q.npy'
                if q_file.is_file():
                    return q_file.resolve(), meta
        return None

    if path:
        p = Path(path)
        if p.is_file() and p.name == 'prior_q.npy':
            found = _check_dir(p.parent)
            if found:
                return found
            return p.resolve(), {}
        found = _check_dir(p)
        if found:
            return found
        matches = list(p.rglob('prior_q.npy'))
        if len(matches) == 1:
            f = _check_dir(matches[0].parent)
            return f if f else (matches[0].resolve(), {})
        raise FileNotFoundError(f'Expected 1 prior_q.npy under {p}, found {len(matches)}')

    candidates = []
    for root in (Path('/kaggle/input'), Path('/kaggle/working')):
        if root.exists():
            for qf in root.rglob('prior_q.npy'):
                res = _check_dir(qf.parent)
                if res:
                    candidates.append(res)
    uniq = {str(p): (p, m) for p, m in candidates}
    if len(uniq) != 1:
        raise FileNotFoundError(f'Found {len(uniq)} prior_q.npy exports: {list(uniq)}. Set PRIORTR_EXPORT_INPUT explicitly.')
    return next(iter(uniq.values()))


def _split_batch_starts(count: int, batch_size: int, num_gpus: int = 2) -> list[list[int]]:
    all_starts = list(range(0, int(count), int(batch_size)))
    if num_gpus <= 1:
        return [all_starts]
    n = len(all_starts)
    return [all_starts[(r * n) // num_gpus:((r + 1) * n) // num_gpus] for r in range(num_gpus)]


def _config_complete(root: Path, config_name: str, count: int, batch_size: int) -> bool:
    batches_dir = root / 'configs' / config_name / 'batches'
    for s in range(0, count, batch_size):
        if not (batches_dir / f'batch_{s:06d}.jsonl').exists() or not (batches_dir / f'batch_{s:06d}.timing.json').exists():
            return False
    return True


def prepare_run(
    output,
    *,
    attention_input: str = '',
    projected_cache_input: str = '',
    merged_model_input: str = '',
    base_input: str = '',
    prepared_input: str = '',
    top_k: int = 64,
    batch_size: int = 8,
    run_preflight: bool = True,
) -> dict:
    """Validate export/cache/model once, build paired selections, save swap_stats.json."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'run.json').exists() and (root / 'execution.json').exists() and (root / 'swap_stats.json').exists():
        run = read_json(root / 'run.json')
        if int(run['k']) == int(top_k) and int(run['batch_size']) == int(batch_size):
            return read_json(root / 'swap_stats.json')

    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.runtime import find_cache
    from internvl_topk_benchmark.data import align_rows, find_export, open_export
    from internvl_topk_benchmark.runtime import _model_for_export

    reader = open_export(find_export(attention_input))
    measurement = reader.metadata['measurement']
    cache = validate_analysis_cache(find_cache(projected_cache_input), model_identity=measurement['model']['base'])
    if cache_identity(cache) != measurement['cache']:
        raise ValueError('Cache identity differs from prompt attention export')

    artifact, artifacts = _model_for_export(reader, root, merged_model_input, base_input, prepared_input)
    rows = prepare_test_inputs(artifacts, cache)
    align_rows(rows, reader.samples)

    scores_l16 = np.asarray(reader.array[:, 16, :], dtype=np.float32)
    scores_l17 = np.asarray(reader.array[:, 17, :], dtype=np.float32)
    sel_l17_no_bias, sel_l16_plus_bias, swap_stats = compute_paired_swap_selections(
        scores_l16, scores_l17, k=int(top_k)
    )

    for cname, sel in (('L17_no_bias', sel_l17_no_bias), ('L16_plus_bias', sel_l16_plus_bias)):
        cdir = root / 'configs' / cname
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / 'selection.npy', sel)

    atomic_jsonl(root / 'inputs.jsonl', rows)
    atomic_json(root / 'execution.json', dict(model_dir=artifact['path'], cache_receipt=cache))
    atomic_json(
        root / 'run.json',
        dict(
            schema='internvl-bias-swap-v1',
            configs=list(CONFIG_NAMES),
            k=int(top_k),
            batch_size=int(batch_size),
            count=len(rows),
            run_preflight=bool(run_preflight),
        ),
    )
    atomic_json(root / 'swap_stats.json', swap_stats)
    return swap_stats


def prepare_priortr_l15_bias_run(
    output,
    *,
    priortr_export_input: str = '',
    attention_input: str = '',
    projected_cache_input: str = '',
    merged_model_input: str = '',
    base_input: str = '',
    prepared_input: str = '',
    top_k: int = 64,
    batch_size: int = 8,
    run_preflight: bool = True,
) -> dict:
    """Build paired 2-GPU configs (before Block 0): GPU0=L15_priortr_s_base, GPU1=L15_priortr_s_plus_bias102 (L17-ranked on 102 bias positions)."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    pair_configs = ['L15_priortr_s_base', 'L15_priortr_s_plus_bias102']
    if (root / 'run.json').exists() and (root / 'execution.json').exists() and (root / 'swap_stats.json').exists():
        run = read_json(root / 'run.json')
        if (
            run.get('configs') == pair_configs
            and run.get('bias_set') == 'row15_102_l17_ranked'
            and int(run['k']) == int(top_k)
            and int(run['batch_size']) == int(batch_size)
        ):
            return read_json(root / 'swap_stats.json')

    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.runtime import find_cache
    from internvl_topk_benchmark.data import align_rows, find_export, open_export
    from internvl_topk_benchmark.runtime import _model_for_export

    reader = open_export(find_export(attention_input))
    measurement = reader.metadata['measurement']
    cache = validate_analysis_cache(find_cache(projected_cache_input), model_identity=measurement['model']['base'])
    if cache_identity(cache) != measurement['cache']:
        raise ValueError('Cache identity differs from prompt attention export')

    prior_q_path, priortr_manifest = find_priortr_prior_q(priortr_export_input)
    if priortr_manifest:
        pm = priortr_manifest.get('metadata', {}).get('measurement', {})
        if pm.get('prior_anchor') not in (None, 'img_end+1_newline'):
            raise ValueError(f"Unexpected prior_anchor in PriorTR export: {pm.get('prior_anchor')}")
        if pm.get('prepared') and pm['prepared'] != measurement['prepared']:
            raise ValueError('PriorTR export prepared test_sha256 differs from attention export')
        if pm.get('cache') and pm['cache'] != measurement['cache']:
            raise ValueError('PriorTR export cache identity differs from attention export')

    prior_q_arr = np.load(prior_q_path, mmap_mode='r')
    if prior_q_arr.ndim != 3 or prior_q_arr.shape[0] != reader.array.shape[0] or prior_q_arr.shape[2] != 1536:
        raise ValueError(f'Unexpected prior_q.npy shape: {prior_q_arr.shape}')
    if prior_q_arr.shape[1] == 24:
        q15 = np.asarray(prior_q_arr[:, 15, :], dtype=np.float32)
    else:
        layers_list = priortr_manifest.get('metadata', {}).get('measurement', {}).get('layers', [])
        if 15 not in layers_list:
            raise ValueError(f'Layer 15 not found in prior_q.npy layers={layers_list}')
        q15 = np.asarray(prior_q_arr[:, layers_list.index(15), :], dtype=np.float32)

    artifact, artifacts = _model_for_export(reader, root, merged_model_input, base_input, prepared_input)
    rows = prepare_test_inputs(artifacts, cache)
    align_rows(rows, reader.samples)

    p15_last = np.asarray(reader.array[:, 15, :], dtype=np.float32)
    s15_priortr_last = compute_priortr_s_last(q15, p15_last)
    scores_l17 = np.asarray(reader.array[:, 17, :], dtype=np.float32)

    sel_l15_base = compute_topk_selection(s15_priortr_last, k=int(top_k))
    _, sel_l15_plus_bias102, swap_stats = compute_paired_swap_selections(
        s15_priortr_last, scores_l17, k=int(top_k), bias_mask=build_bias_mask()
    )
    swap_stats['bias_set'] = 'row15_102_l17_ranked'
    swap_stats['base_ranking'] = 'L15_priortr_s_last (prior_q.npy[:,15] + attention.npy[:,15])'
    swap_stats['bias_donor'] = 'L17_last (attention.npy[:,17])'
    swap_stats['prior_q_path'] = str(prior_q_path)

    for cname, sel in (('L15_priortr_s_base', sel_l15_base), ('L15_priortr_s_plus_bias102', sel_l15_plus_bias102)):
        cdir = root / 'configs' / cname
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / 'selection.npy', sel)

    atomic_jsonl(root / 'inputs.jsonl', rows)
    atomic_json(root / 'execution.json', dict(model_dir=artifact['path'], cache_receipt=cache))
    atomic_json(
        root / 'run.json',
        dict(
            schema='internvl-bias-swap-v1',
            mode='paired_two_gpu',
            bias_set='row15_102_l17_ranked',
            configs=pair_configs,
            k=int(top_k),
            batch_size=int(batch_size),
            count=len(rows),
            run_preflight=bool(run_preflight),
        ),
    )
    atomic_json(root / 'swap_stats.json', swap_stats)
    return swap_stats


def _launch_two_gpu_workers(root: Path, pending_configs: list[str], count: int, attempt: str, *, batch_size: int = 8, sharded_single: bool = False):
    from tqdm.auto import tqdm

    go_file = root / 'go.json'
    go_file.unlink(missing_ok=True)
    sched_path = root / 'shard_schedule.json'
    if sharded_single and len(pending_configs) == 1:
        cname = pending_configs[0]
        shards = _split_batch_starts(count, batch_size, num_gpus=2)
        atomic_json(sched_path, dict(attempt=attempt, config=cname, shards=shards))
        assignments = [(r, cname, sum(min(batch_size, count - int(s)) for s in shards[r])) for r in range(len(shards)) if shards[r]]
    else:
        sched_path.unlink(missing_ok=True)
        assignments = [(rank, cname, count) for rank, cname in enumerate(pending_configs)]

    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}
    for rank, cname, r_total in assignments:
        sp = root / f'status_rank{rank}.json'
        sp.unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
        env['PYTHONPATH'] = os.pathsep.join([source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
        log_path = root / f'worker_rank{rank}_{cname}.log'
        handle = log_path.open('a', encoding='utf-8')
        proc = subprocess.Popen(
            [
                sys.executable, '-m', 'internvl_bias_swap.worker',
                '--root', str(root), '--rank', str(rank), '--config', cname, '--attempt', attempt,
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
            bars[rank] = tqdm(total=r_total, desc=f'GPU {rank} ({cname})', unit='sample', position=rank)
            bars[rank].set_postfix(stage='loading_model')
        total_bar = tqdm(total=total_samples, desc='Total', unit='sample', position=len(assignments))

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
                if state_val == 'failed' or (rc is not None and (rc != 0 or state_val != 'done')):
                    raise RuntimeError(f'Worker {cname} rank {rank} failed rc={rc} (see {log_path}): {st.get("error")}')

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
    swap_stats = read_json(root / 'swap_stats.json') if (root / 'swap_stats.json').exists() else {}

    summary_rows = []
    for cname in run['configs']:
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
        scores = score_fn(preds, count)
        metrics = scores['metrics'] if isinstance(scores, dict) and isinstance(scores.get('metrics'), dict) else scores
        row = dict(
            name=cname,
            k=k,
            count=count,
            elapsed_s=round(elapsed_s, 2),
            **{mk: float(mv) for mk, mv in metrics.items() if isinstance(mv, (int, float))},
        )
        summary_rows.append(row)

    summary = dict(schema=run['schema'], k=k, count=count, swap_stats=swap_stats, results=summary_rows)
    summary_json = root / 'bias_swap_summary.json'
    atomic_json(summary_json, summary)

    summary_csv = root / 'bias_swap_summary.csv'
    if summary_rows:
        with summary_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            for r in summary_rows:
                writer.writerow(r)

    zip_path = root / 'bias_swap_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ('run.json', 'swap_stats.json', 'bias_swap_summary.json', 'bias_swap_summary.csv'):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        for cname in run['configs']:
            p = root / 'configs' / cname / 'predictions.jsonl'
            if p.is_file():
                zf.write(p, arcname=f'configs/{cname}/predictions.jsonl')
        for pf in sorted(root.glob('preflight_rank*.json')):
            zf.write(pf, arcname=pf.name)

    return dict(summary=summary, summary_json=str(summary_json), summary_csv=str(summary_csv), zip_path=str(zip_path))


def run_benchmark(output) -> dict:
    """Run GPU0=L17_no_bias & GPU1=L16_plus_bias in parallel (resume-safe) + COCO metrics & ZIP."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['count'])
    batch_size = int(run['batch_size'])

    pending = [c for c in run['configs'] if not _config_complete(root, c, count, batch_size)]
    if pending:
        attempt = uuid.uuid4().hex[:8]
        sharded = (run.get('mode') == 'sharded_single') or (len(pending) == 1)
        _launch_two_gpu_workers(root, pending, count, attempt, batch_size=batch_size, sharded_single=sharded)

    print('[report] Scoring COCO metrics & building ZIP...', flush=True)
    return build_report(root)
