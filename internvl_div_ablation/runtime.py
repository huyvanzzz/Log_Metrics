"""Controller: 2-GPU MAP Eq.(4) diversity ablation.

GPU 0: L15_priortr_s_div64_k48 -> L15_priortr_s_div64_k56 (sequential, one model load)
GPU 1: L17_last_div64_k48     -> L17_last_div64_k56     (sequential, one model load)
All configs prune BEFORE Block 0 with K=64 (sorted ascending, original RoPE positions).
"""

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
    CONFIG_SPECS,
    GPU_ASSIGNMENTS,
    mean_overlap,
    select_diversity_all,
)

SCHEMA = 'internvl-div-ablation-v1'
_PROCESSES: dict[int, subprocess.Popen] = {}


def _config_complete(root: Path, config_name: str, count: int, batch_size: int) -> bool:
    bdir = root / 'configs' / config_name / 'batches'
    for s in range(0, count, batch_size):
        if not (bdir / f'batch_{s:06d}.jsonl').exists() or not (bdir / f'batch_{s:06d}.timing.json').exists():
            return False
    return True


def _border_mask() -> np.ndarray:
    cam = np.zeros((16, 16), dtype=bool)
    cam[0, :] = cam[15, :] = cam[:, 0] = cam[:, 15] = True
    return np.tile(cam.reshape(-1), 6)


def added_token_stats(base_top: np.ndarray, div_sel: np.ndarray) -> dict:
    """Where do tokens added by diversity (div \\ top-K) fall? Border / Core-30 / Row15-102."""
    from internvl_bias_swap.selection import build_bias_mask, build_core_register_mask

    masks = dict(border_360=_border_mask(), core30=build_core_register_mask(), row15_102=build_bias_mask())
    added_total = 0
    hits = {name: 0 for name in masks}
    cams_top, cams_div = [], []
    for top, div in zip(base_top, div_sel):
        added = np.asarray(sorted(set(div.tolist()) - set(top.tolist())), dtype=np.int64)
        added_total += len(added)
        for name, m in masks.items():
            hits[name] += int(m[added].sum()) if len(added) else 0
        cams_top.append(len(np.unique(np.asarray(top, dtype=np.int64) // 256)))
        cams_div.append(len(np.unique(np.asarray(div, dtype=np.int64) // 256)))
    n = max(1, len(div_sel))
    out = dict(mean_added_tokens=round(added_total / n, 3))
    for name, m in masks.items():
        out[f'added_in_{name}_pct'] = round(100.0 * hits[name] / max(1, added_total), 2)
        out[f'random_{name}_pct'] = round(100.0 * float(m.mean()), 2)
    out['mean_cameras_top'] = round(float(np.mean(cams_top)) if cams_top else 0.0, 3)
    out['mean_cameras_div'] = round(float(np.mean(cams_div)) if cams_div else 0.0, 3)
    return out


def _load_q15(prior_q_path: Path, manifest: dict, n: int) -> np.ndarray:
    arr = np.load(prior_q_path, mmap_mode='r')
    if arr.ndim != 3 or arr.shape[0] != n or arr.shape[2] != 1536:
        raise ValueError(f'Unexpected prior_q.npy shape: {arr.shape} (expected ({n}, L, 1536))')
    if arr.shape[1] == 24:
        return np.asarray(arr[:, 15, :], dtype=np.float32)
    layers = manifest.get('metadata', {}).get('measurement', {}).get('layers', [])
    if 15 not in layers:
        raise ValueError(f'Layer 15 not found in prior_q.npy layers={layers}')
    return np.asarray(arr[:, layers.index(15), :], dtype=np.float32)


def prepare_div_ablation_run(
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
    use_gpu_selection: bool = True,
) -> dict:
    """Validate inputs, build 4 selections (L15_priortr_s / L17_last x K0 in {48, 56}), save stats."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'run.json').exists() and (root / 'execution.json').exists() and (root / 'div_ablation_stats.json').exists():
        run = read_json(root / 'run.json')
        if (
            run.get('configs') == list(CONFIG_NAMES)
            and int(run.get('k', -1)) == int(top_k)
            and int(run.get('batch_size', -1)) == int(batch_size)
            and all((root / 'configs' / c / 'selection.npy').is_file() for c in CONFIG_NAMES)
        ):
            return read_json(root / 'div_ablation_stats.json')

    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.runtime import find_cache
    from internvl_benchmark.cache import CacheReader
    from internvl_bias_swap.runtime import find_priortr_prior_q
    from internvl_bias_swap.selection import compute_priortr_s_last, compute_topk_selection
    from internvl_topk_benchmark.data import align_rows, find_export, open_export
    from internvl_topk_benchmark.runtime import _model_for_export

    reader = open_export(find_export(attention_input))
    measurement = reader.metadata['measurement']
    cache = validate_analysis_cache(find_cache(projected_cache_input), model_identity=measurement['model']['base'])
    if cache_identity(cache) != measurement['cache']:
        raise ValueError('Cache identity differs from prompt attention export')

    prior_q_path, manifest = find_priortr_prior_q(priortr_export_input)
    if manifest:
        pm = manifest.get('metadata', {}).get('measurement', {})
        if pm.get('prior_anchor') not in (None, 'img_end+1_newline'):
            raise ValueError(f"Unexpected prior_anchor in PriorTR export: {pm.get('prior_anchor')}")
        if pm.get('prepared') and pm['prepared'] != measurement['prepared']:
            raise ValueError('PriorTR export prepared test_sha256 differs from attention export')
        if pm.get('cache') and pm['cache'] != measurement['cache']:
            raise ValueError('PriorTR export cache identity differs from attention export')

    n = int(reader.array.shape[0])
    q15 = _load_q15(prior_q_path, manifest, n)

    artifact, artifacts = _model_for_export(reader, root, merged_model_input, base_input, prepared_input)
    rows = prepare_test_inputs(artifacts, cache)
    align_rows(rows, reader.samples)
    if len(rows) != n:
        raise ValueError(f'rows={len(rows)} != attention samples={n}')

    p15 = np.asarray(reader.array[:, 15, :], dtype=np.float32)
    scores = {
        'L15_priortr_s': compute_priortr_s_last(q15, p15),  # identical to L15_priortr_s_base
        'L17_last': np.asarray(reader.array[:, 17, :], dtype=np.float32),
    }
    top = {name: compute_topk_selection(sc, k=int(top_k)) for name, sc in scores.items()}

    frame_indices = np.array([int(r['feature_index']) for r in rows], dtype=np.int64)
    cache_reader = CacheReader(cache)
    per_config: dict[str, dict] = {}
    for cname, source, k0 in CONFIG_SPECS:
        t0 = time.monotonic()
        sel = select_diversity_all(
            scores[source], frame_indices, cache_reader,
            k=int(top_k), k0=int(k0), desc=cname, use_gpu=use_gpu_selection,
        )
        if sel.shape != (n, int(top_k)):
            raise RuntimeError(f'{cname}: bad selection shape {sel.shape}')
        cdir = root / 'configs' / cname
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / 'selection.npy', sel)
        per_config[cname] = dict(
            score_source=source,
            k0=int(k0),
            diversity_slots=int(top_k) - int(k0),
            selection_seconds=round(time.monotonic() - t0, 2),
            mean_overlap_vs_top64=round(mean_overlap(top[source], sel), 3),
            **added_token_stats(top[source], sel),
        )

    stats = dict(
        count=n,
        k=int(top_k),
        k0_values=[48, 56],
        prior_q_path=str(prior_q_path),
        score_definitions={
            'L15_priortr_s': 'PriorTR S_last: P_hat*log((P_hat+eps)/(Q_hat+eps)), prior_q[:,15] + attention[:,15]',
            'L17_last': 'attention.npy[:,17] (last-query P_last)',
        },
        diversity='MAP Eq.(4) incremental Gram-Schmidt on raw projected.npy (no L2 norm), -inf masking',
        gpu_assignments={str(r): list(c) for r, c in GPU_ASSIGNMENTS.items()},
        configs=per_config,
    )

    atomic_jsonl(root / 'inputs.jsonl', rows)
    atomic_json(root / 'execution.json', dict(model_dir=artifact['path'], cache_receipt=cache))
    atomic_json(
        root / 'run.json',
        dict(
            schema=SCHEMA,
            configs=list(CONFIG_NAMES),
            gpu_assignments={str(r): list(c) for r, c in GPU_ASSIGNMENTS.items()},
            k=int(top_k),
            k0_values=[48, 56],
            batch_size=int(batch_size),
            count=n,
            run_preflight=bool(run_preflight),
        ),
    )
    atomic_json(root / 'div_ablation_stats.json', stats)
    return stats


def _launch_gpu_workers(root: Path, gpu_pending: dict[int, list[str]], count: int, attempt: str):
    from tqdm.auto import tqdm

    go_file = root / 'go.json'
    go_file.unlink(missing_ok=True)
    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}
    for rank, cfgs in sorted(gpu_pending.items()):
        if not cfgs:
            continue
        (root / f'status_rank{rank}.json').unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
        env['PYTHONPATH'] = os.pathsep.join([source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
        log_path = root / f'worker_rank{rank}.log'
        handle = log_path.open('a', encoding='utf-8')
        proc = subprocess.Popen(
            [
                sys.executable, '-m', 'internvl_div_ablation.worker',
                '--root', str(root), '--rank', str(rank),
                '--configs', ','.join(cfgs), '--attempt', attempt,
            ],
            env=env, stdout=handle, stderr=subprocess.STDOUT,
        )
        procs[rank] = (proc, handle, log_path, cfgs, count * len(cfgs))
        _PROCESSES[proc.pid] = proc

    bars = {}
    total_bar = None
    try:
        total_samples = sum(p[4] for p in procs.values())
        for pos, (rank, (_p, _h, _l, cfgs, r_total)) in enumerate(sorted(procs.items())):
            bars[rank] = tqdm(total=r_total, desc=f'GPU {rank} ({" -> ".join(cfgs)})', unit='sample', position=pos)
            bars[rank].set_postfix(stage='loading_model')
        total_bar = tqdm(total=total_samples, desc='Total', unit='sample', position=len(procs))

        go_sent = False
        while True:
            states = {}
            all_done = True
            total_done = 0
            for rank, (proc, _h, log_path, cfgs, r_total) in procs.items():
                sp = root / f'status_rank{rank}.json'
                st = read_json(sp) if sp.exists() else {}
                rc = proc.poll()
                state_val = st.get('state', 'starting')
                states[rank] = state_val
                if state_val == 'failed' or (rc is not None and (rc != 0 or state_val != 'done')):
                    raise RuntimeError(f'Worker rank {rank} {cfgs} failed rc={rc} (see {log_path}): {st.get("error")}')
                done_r = int(st.get('processed', 0))
                if state_val == 'done':
                    done_r = max(done_r, r_total)
                total_done += done_r
                delta = done_r - bars[rank].n
                if delta > 0:
                    bars[rank].update(delta)
                bars[rank].set_postfix(stage=st.get('stage', state_val), config=st.get('config', ''))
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
        for rank, (proc, handle, _lp, _cfgs, _rt) in procs.items():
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
    stats = read_json(root / 'div_ablation_stats.json') if (root / 'div_ablation_stats.json').exists() else {}

    summary_rows = []
    for cname in run['configs']:
        cdir = root / 'configs' / cname
        bdir = cdir / 'batches'
        preds = []
        elapsed_s = 0.0
        for s in range(0, count, batch_size):
            preds.extend(read_jsonl(bdir / f'batch_{s:06d}.jsonl'))
            elapsed_s += float(read_json(bdir / f'batch_{s:06d}.timing.json').get('elapsed_s', 0.0))
        preds.sort(key=lambda r: int(r['eval_id']))
        if len(preds) != count:
            raise ValueError(f'{cname}: expected {count} predictions, got {len(preds)}')
        atomic_jsonl(cdir / 'predictions.jsonl', preds)
        scores = score_fn(preds, count)
        metrics = scores['metrics'] if isinstance(scores, dict) and isinstance(scores.get('metrics'), dict) else scores
        k0 = stats.get('configs', {}).get(cname, {}).get('k0')
        summary_rows.append(dict(
            name=cname,
            k=k,
            k0=k0,
            count=count,
            elapsed_s=round(elapsed_s, 2),
            **{mk: float(mv) for mk, mv in metrics.items() if isinstance(mv, (int, float))},
        ))

    summary = dict(schema=run['schema'], k=k, count=count, stats=stats, results=summary_rows)
    summary_json = root / 'div_ablation_summary.json'
    atomic_json(summary_json, summary)
    summary_csv = root / 'div_ablation_summary.csv'
    if summary_rows:
        with summary_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    zip_path = root / 'div_ablation_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ('run.json', 'div_ablation_stats.json', 'div_ablation_summary.json', 'div_ablation_summary.csv'):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        for cname in run['configs']:
            for fname in ('predictions.jsonl', 'selection.npy'):
                p = root / 'configs' / cname / fname
                if p.is_file():
                    zf.write(p, arcname=f'configs/{cname}/{fname}')
        for pf in sorted(root.glob('preflight_rank*.json')):
            zf.write(pf, arcname=pf.name)

    return dict(summary=summary, summary_json=str(summary_json), summary_csv=str(summary_csv), zip_path=str(zip_path))


def run_benchmark(output) -> dict:
    """GPU0 = L15 (k48 -> k56), GPU1 = L17 (k48 -> k56) in parallel, resume-safe; then COCO metrics & ZIP."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['count'])
    batch_size = int(run['batch_size'])
    gpu_pending = {
        rank: [c for c in cfgs if not _config_complete(root, c, count, batch_size)]
        for rank, cfgs in GPU_ASSIGNMENTS.items()
    }
    if any(gpu_pending.values()):
        _launch_gpu_workers(root, gpu_pending, count, uuid.uuid4().hex[:8])
    print('[report] Scoring COCO metrics & building ZIP...', flush=True)
    return build_report(root)
