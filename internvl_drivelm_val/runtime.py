"""Controller for DriveLM Official Val reusable caches, 2-GPU inference, and dual-ZIP outputs."""
from __future__ import annotations

import json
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
from internvl_bias_swap.selection import (
    build_bias_mask,
    compute_paired_swap_selections,
    compute_priortr_s_last,
    compute_topk_selection,
)
from .attention import build_or_load_val_attention
from .cache import build_or_load_val_cache
from .data import CONFIG_NAMES, find_val_json, parse_val_questions, tokenize_val_rows

DEFAULT_BASE_MODEL = 'OpenGVLab/InternVL2_5-2B'
DEFAULT_BASE_REVISION = '573169ee54df216786bb9a189e9a32a060a008cf'
DEFAULT_ADAPTER_REPO = 'huyvanzzz/internvl2_5-2b-drivelm-lora-ep1'
DEFAULT_ADAPTER_REVISION = 'adde5154a9b1a566a35eb36f6e78042b47c18be0'

_PROCESSES: dict[int, subprocess.Popen] = {}


def _find_complete_merged_artifact(search_root: Path) -> Path | None:
    if not search_root.exists():
        return None
    direct = search_root / 'manifest.json'
    candidates = [direct] if direct.is_file() else []
    if not candidates:
        candidates = sorted(search_root.rglob('manifest.json'))
    for mf in candidates:
        try:
            meta = json.loads(mf.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if (
            meta.get('status') == 'complete'
            and meta.get('schema') == 'internvl-analysis-merged-v1'
        ):
            return mf.parent.resolve()
    return None


def _resolve_base_model_dir(base_input: str = '') -> str:
    """Resolve the full base model directory (contains vision_model.* and mlp1.*)."""
    if base_input and str(base_input).strip():
        base_path = Path(base_input)
        if not base_path.exists():
            raise FileNotFoundError(f'base_input does not exist: {base_path}')
        if (base_path / 'config.json').is_file():
            return str(base_path.resolve())
        matches = sorted(base_path.rglob('config.json'))
        if not matches:
            raise FileNotFoundError(f'No config.json found under base_input: {base_path}')
        return str(matches[0].parent.resolve())
    from huggingface_hub import snapshot_download

    return snapshot_download(
        DEFAULT_BASE_MODEL,
        revision=DEFAULT_BASE_REVISION,
    )


def _resolve_merged_model(
    merged_model_input: str = '',
    base_input: str = '',
    adapter_repo: str = DEFAULT_ADAPTER_REPO,
    adapter_revision: str = DEFAULT_ADAPTER_REVISION,
    tmp_merge_dir: str = '/tmp/internvl_merged',
) -> str:
    """Resolve an existing verified merged model or CPU-merge into `/tmp/internvl_merged`."""
    from internvl_analysis.checkpoint import prepare_model, verify_artifact

    if merged_model_input and str(merged_model_input).strip():
        found = _find_complete_merged_artifact(Path(merged_model_input))
        if found is None:
            raise FileNotFoundError(
                f'No complete internvl-analysis-merged-v1 artifact found under {merged_model_input}'
            )
        verified = verify_artifact(found)
        return str(verified['path'])

    kaggle_input = Path('/kaggle/input')
    if kaggle_input.exists():
        found = _find_complete_merged_artifact(kaggle_input)
        if found is not None:
            verified = verify_artifact(found)
            return str(verified['path'])

    base_dir = _resolve_base_model_dir(base_input)
    result = prepare_model(base_dir, adapter_repo, adapter_revision, tmp_merge_dir)
    return str(result['path'])


def build_caches_zip(root: Path, cache_dir: Path, attn_dir: Path) -> Path:
    """Create ZIP #1 (`drivelm_val_caches.zip`, ZIP_STORED) with projected & 24-layer attention caches."""
    root = Path(root).resolve()
    cache_dir = Path(cache_dir).resolve()
    attn_dir = Path(attn_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    entries = [
        (cache_dir / 'projected.npy', 'val_projected_cache/projected.npy'),
        (cache_dir / 'index.json', 'val_projected_cache/index.json'),
        (cache_dir / 'cache_meta.json', 'val_projected_cache/cache_meta.json'),
        (attn_dir / 'attention.npy', 'val_attention_cache/attention.npy'),
        (attn_dir / 'prior_q.npy', 'val_attention_cache/prior_q.npy'),
        (attn_dir / 'samples.jsonl', 'val_attention_cache/samples.jsonl'),
        (attn_dir / 'meta.json', 'val_attention_cache/meta.json'),
    ]
    missing = [str(src) for src, _ in entries if not src.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing cache file(s) for drivelm_val_caches.zip: {missing}')

    zip_path = root / 'drivelm_val_caches.zip'
    tmp_path = root / 'drivelm_val_caches.zip.tmp'
    with zipfile.ZipFile(tmp_path, 'w', compression=zipfile.ZIP_STORED) as zf:
        for src, arcname in entries:
            zf.write(src, arcname=arcname)
    os.replace(tmp_path, zip_path)
    return zip_path


def _config_batch_size(run: dict, config_name: str) -> int:
    by_cfg = run.get('config_batch_sizes') or {}
    if config_name in by_cfg:
        return int(by_cfg[config_name])
    if config_name == 'Full_1536':
        return int(run.get('batch_size_full', 4))
    return int(run.get('batch_size_topk', 8))


def _config_complete(root: Path, config_name: str, count: int, batch_size: int) -> bool:
    batches_dir = root / 'configs' / config_name / 'batches'
    for s in range(0, int(count), int(batch_size)):
        if (
            not (batches_dir / f'batch_{s:06d}.jsonl').exists()
            or not (batches_dir / f'batch_{s:06d}.timing.json').exists()
        ):
            return False
    return True


def prepare_val_run(
    output,
    *,
    val_dataset_input: str,
    val_cache_input: str = '',
    val_attn_input: str = '',
    merged_model_input: str = '',
    base_input: str = '',
    adapter_repo: str = DEFAULT_ADAPTER_REPO,
    adapter_revision: str = DEFAULT_ADAPTER_REVISION,
    top_k: int = 64,
    batch_size_full: int = 4,
    batch_size_topk: int = 8,
    attn_batch_size: int = 4,
    num_gpus: int = 2,
    build_cache_zip: bool = True,
) -> dict:
    """Parse val JSON, build/load visual & 24-layer attention caches, compute Top-K selections & ZIP #1."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)

    val_json = find_val_json(val_dataset_input)
    ds_path = Path(val_dataset_input)
    image_root = ds_path.resolve() if ds_path.is_dir() else val_json.parent
    raw_rows, unique_frames = parse_val_questions(val_json, image_root)
    for row in raw_rows:
        row['eval_id'] = int(row['row_index'])

    model_dir = _resolve_merged_model(
        merged_model_input=merged_model_input,
        base_input=base_input,
        adapter_repo=adapter_repo,
        adapter_revision=adapter_revision,
    )
    rows = tokenize_val_rows(raw_rows, model_dir)

    # Merged artifact (`model_dir`) is language_model-only; visual cache extraction needs
    # the full base model (contains `vision_model.*` and `mlp1.*`).
    cache_model_dir = (
        str(model_dir)
        if val_cache_input and str(val_cache_input).strip()
        else _resolve_base_model_dir(base_input)
    )
    cache_dir = build_or_load_val_cache(
        root / 'val_projected_cache',
        unique_frames,
        cache_model_dir,
        val_cache_input=val_cache_input,
    )
    attn_dir = build_or_load_val_attention(
        root / 'val_attention_cache',
        rows,
        cache_dir,
        model_dir,
        val_attn_input=val_attn_input,
        batch_size=int(attn_batch_size),
        num_gpus=int(num_gpus),
    )

    prior_q_mm = np.load(str(attn_dir / 'prior_q.npy'), mmap_mode='r')
    attn_mm = np.load(str(attn_dir / 'attention.npy'), mmap_mode='r')
    try:
        q15 = np.asarray(prior_q_mm[:, 15, :], dtype=np.float32)
        p15 = np.asarray(attn_mm[:, 15, :], dtype=np.float32)
        p17 = np.asarray(attn_mm[:, 17, :], dtype=np.float32)
    finally:
        del prior_q_mm, attn_mm

    s15 = compute_priortr_s_last(q15, p15)
    sel_base = compute_topk_selection(s15, k=int(top_k))
    _, sel_bias102, swap_stats = compute_paired_swap_selections(
        s15, p17, k=int(top_k), bias_mask=build_bias_mask()
    )
    swap_stats['bias_set'] = 'row15_102_l17_ranked'
    swap_stats['base_ranking'] = 'L15_priortr_s_last (prior_q.npy[:,15] + attention.npy[:,15])'
    swap_stats['bias_donor'] = 'L17_last (attention.npy[:,17])'

    (root / 'configs' / 'Full_1536').mkdir(parents=True, exist_ok=True)
    for cname, sel in (
        ('L15_priortr_s_base', sel_base),
        ('L15_priortr_s_plus_bias102', sel_bias102),
    ):
        cdir = root / 'configs' / cname
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / 'selection.npy', sel)

    atomic_json(root / 'swap_stats.json', swap_stats)
    atomic_jsonl(root / 'inputs.jsonl', rows)
    atomic_json(
        root / 'execution.json',
        {
            'model_dir': str(model_dir),
            'cache_dir': str(cache_dir),
            'projected_path': str(Path(cache_dir) / 'projected.npy'),
            'attn_dir': str(attn_dir),
            'val_json': str(val_json),
        },
    )
    atomic_json(
        root / 'run.json',
        {
            'schema': 'internvl-drivelm-val-v1',
            'configs': list(CONFIG_NAMES),
            'k': int(top_k),
            'batch_size_full': int(batch_size_full),
            'batch_size_topk': int(batch_size_topk),
            'config_batch_sizes': {
                'Full_1536': int(batch_size_full),
                'L15_priortr_s_base': int(batch_size_topk),
                'L15_priortr_s_plus_bias102': int(batch_size_topk),
            },
            'count': len(rows),
            'num_frames': len(unique_frames),
            'num_gpus': int(num_gpus),
        },
    )

    cache_zip = str(build_caches_zip(root, cache_dir, attn_dir)) if build_cache_zip else None
    return {
        'root': str(root),
        'count': len(rows),
        'num_frames': len(unique_frames),
        'configs': list(CONFIG_NAMES),
        'model_dir': str(model_dir),
        'cache_dir': str(cache_dir),
        'attn_dir': str(attn_dir),
        'cache_zip': cache_zip,
        'swap_stats': swap_stats,
    }


def _atomic_json_pretty(path: Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def _split_batch_starts(count: int, batch_size: int, num_gpus: int = 2) -> list[list[int]]:
    all_starts = list(range(0, int(count), int(batch_size)))
    if num_gpus <= 1:
        return [all_starts]
    n = len(all_starts)
    return [all_starts[(r * n) // num_gpus:((r + 1) * n) // num_gpus] for r in range(num_gpus)]


def build_val_outputs(output, *, configs_to_include: list[str] | None = None) -> dict:
    """Merge per-batch predictions into DriveLM `output_<config>.json` and ZIP #2 (`drivelm_val_outputs.zip`)."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['count'])
    target_configs = list(run['configs']) if configs_to_include is None else list(configs_to_include)

    outputs: dict[str, str] = {}
    results: list[dict] = []
    for cname in target_configs:
        bs = _config_batch_size(run, cname)
        batches_dir = root / 'configs' / cname / 'batches'
        preds: list[dict] = []
        elapsed_s = 0.0
        for s in range(0, count, bs):
            bfile = batches_dir / f'batch_{s:06d}.jsonl'
            tfile = batches_dir / f'batch_{s:06d}.timing.json'
            preds.extend(read_jsonl(bfile))
            elapsed_s += float(read_json(tfile).get('elapsed_s', 0.0))

        preds.sort(key=lambda r: int(r['eval_id']))
        if len(preds) != count:
            raise ValueError(f'{cname}: expected {count} predictions, got {len(preds)}')

        ids = [str(r['id']) for r in preds]
        if len(set(ids)) != count:
            raise ValueError(f'{cname}: duplicate DriveLM ids detected in merged predictions')

        drivelm_records = [
            {
                'id': str(r['id']),
                'question': str(r['question']),
                'answer': str(r['answer']),
            }
            for r in preds
        ]
        out_path = root / f'output_{cname}.json'
        _atomic_json_pretty(out_path, drivelm_records)
        outputs[cname] = str(out_path)
        results.append(
            {
                'config': cname,
                'count': count,
                'elapsed_s': round(elapsed_s, 2),
                'output_json': str(out_path),
            }
        )

    zip_path = root / 'drivelm_val_outputs.zip'
    tmp_zip = root / 'drivelm_val_outputs.zip.tmp'
    with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for cname in target_configs:
            p = root / f'output_{cname}.json'
            zf.write(p, arcname=p.name)
        for rel in ('swap_stats.json', 'run.json'):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
    os.replace(tmp_zip, zip_path)

    cache_zip_path = root / 'drivelm_val_caches.zip'
    return {
        'outputs': outputs,
        'results': results,
        'outputs_zip': str(zip_path),
        'cache_zip': str(cache_zip_path) if cache_zip_path.is_file() else None,
    }


def _launch_val_workers(
    root: Path,
    assignments: list[tuple[int, list[str], int, str]],
    attempt: str,
) -> None:
    from tqdm.auto import tqdm

    go_file = root / 'go.json'
    go_file.unlink(missing_ok=True)

    source_root = str(Path(__file__).resolve().parent.parent)
    procs: dict[int, tuple[subprocess.Popen, object, Path, list[str], int, str]] = {}
    for rank, cfgs, r_total, label in assignments:
        sp = root / f'status_rank{rank}.json'
        sp.unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
        env['PYTHONPATH'] = os.pathsep.join(
            [source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
        )
        log_path = root / f'worker_rank{rank}.log'
        handle = log_path.open('a', encoding='utf-8')
        proc = subprocess.Popen(
            [
                sys.executable,
                '-m',
                'internvl_drivelm_val.worker',
                '--root',
                str(root),
                '--rank',
                str(rank),
                '--configs',
                ','.join(cfgs),
                '--attempt',
                attempt,
            ],
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        procs[rank] = (proc, handle, log_path, cfgs, r_total, label)
        _PROCESSES[proc.pid] = proc

    bars: dict[int, tqdm] = {}
    total_bar = None
    try:
        total_samples = sum(r_total for _, _, r_total, _ in assignments)
        for idx, (rank, _cfgs, r_total, label) in enumerate(assignments):
            bars[rank] = tqdm(total=r_total, desc=label, unit='sample', position=idx)
            bars[rank].set_postfix(stage='loading_model')
        total_bar = tqdm(
            total=total_samples,
            desc='Total',
            unit='sample',
            position=len(assignments),
        )

        go_sent = False
        while True:
            states: dict[int, str] = {}
            all_done = True
            total_done = 0
            for rank, (proc, _h, log_path, cfgs, r_total, _label) in procs.items():
                sp = root / f'status_rank{rank}.json'
                st = read_json(sp) if sp.exists() else {}
                rc = proc.poll()
                state_val = st.get('state', 'starting')
                states[rank] = state_val
                if state_val == 'failed' or (rc is not None and (rc != 0 or state_val != 'done')):
                    raise RuntimeError(
                        f'Worker rank {rank} ({",".join(cfgs)}) failed rc={rc} '
                        f'(see {log_path}): {st.get("error")}'
                    )

                done_r = int(st.get('processed', 0))
                if state_val == 'done':
                    done_r = max(done_r, r_total)
                total_done += done_r

                delta_r = done_r - bars[rank].n
                if delta_r > 0:
                    bars[rank].update(delta_r)
                bars[rank].set_postfix(
                    stage=st.get('stage', state_val),
                    cfg=st.get('current_config', cfgs[0]),
                )
                if rc is None or state_val != 'done':
                    all_done = False

            delta_total = total_done - total_bar.n
            if delta_total > 0:
                total_bar.update(delta_total)

            if not go_sent and all(s in ('ready', 'running', 'done') for s in states.values()):
                atomic_json(go_file, {'attempt': attempt, 'started': time.time()})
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
        for rank, (proc, handle, _lp, _cfgs, _rt, _lbl) in procs.items():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            handle.close()
            _PROCESSES.pop(proc.pid, None)


def run_val_benchmark(
    output,
    *,
    clean_raw_cache_after_done: bool = False,
    configs_to_run: list[str] | None = None,
) -> dict:
    """Run 2-GPU val inference (auto-shards single pending config like Full_1536 across both GPUs) & build ZIP #2."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['count'])
    num_gpus = int(run.get('num_gpus', 2))
    target_configs = list(run['configs']) if configs_to_run is None else list(configs_to_run)
    for c in target_configs:
        if c not in run['configs']:
            raise ValueError(f'Unknown config {c!r}; available: {run["configs"]}')

    pending = [
        c
        for c in target_configs
        if not _config_complete(root, c, count, _config_batch_size(run, c))
    ]
    sched_path = root / 'shard_schedule.json'
    if pending:
        attempt = uuid.uuid4().hex[:8]
        assignments: list[tuple[int, list[str], int, str]] = []
        if num_gpus <= 1:
            sched_path.unlink(missing_ok=True)
            assignments.append((0, pending, count * len(pending), 'GPU 0 (all)'))
        elif len(pending) == 1:
            cname = pending[0]
            bs = _config_batch_size(run, cname)
            shards = _split_batch_starts(count, bs, num_gpus=min(2, num_gpus))
            atomic_json(sched_path, {'attempt': attempt, 'config': cname, 'shards': shards})
            for r, shard in enumerate(shards):
                if shard:
                    r_total = sum(min(bs, count - int(s)) for s in shard)
                    assignments.append((r, [cname], r_total, f'GPU {r} ({cname} shard {r + 1}/{len(shards)})'))
        else:
            sched_path.unlink(missing_ok=True)
            gpu0 = ['Full_1536'] if 'Full_1536' in pending else []
            gpu1 = [c for c in ('L15_priortr_s_base', 'L15_priortr_s_plus_bias102') if c in pending]
            extras = [c for c in pending if c not in gpu0 and c not in gpu1]
            gpu1.extend(extras)
            if gpu0:
                assignments.append((0, gpu0, count * len(gpu0), 'GPU 0 (Full_1536)'))
            if gpu1:
                assignments.append((1, gpu1, count * len(gpu1), 'GPU 1 (L15_base->bias102)'))
        _launch_val_workers(root, assignments, attempt)

    report = build_val_outputs(root, configs_to_include=target_configs)

    if clean_raw_cache_after_done and (root / 'drivelm_val_caches.zip').is_file():
        for dirname in ('val_projected_cache', 'val_attention_cache'):
            target = (root / dirname).resolve()
            if target.is_dir() and target.is_relative_to(root):
                shutil.rmtree(target)

    return report
