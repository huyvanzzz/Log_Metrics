"""Notebook-facing controller: prepare -> calibrate (2 GPU) -> select (Algorithm 2) -> benchmark (2 GPU) -> report.

The 2-GPU launcher, status files, ``go.json`` gate, batch sharding and report assembly are
copied (not imported) from ``internvl_bias_swap`` ``sharded_single`` mode so this package stays
independent of it.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid
import zipfile

import numpy as np

from . import config as C

FEATURE_SPACE = ('post-projector projected.npy (6, 256, 2048); the original SGPrune uses pre-projector tokens for the '
                 'PCA and Algorithm 2 (Eq. 1 already uses projected embeddings)')
DEVIATIONS = [
    'feature space: post-projector 2048-d instead of pre-projector',
    'decoder layer 17 of 24 with 12 of 16 heads (paper: layer 15, 16 of 32 heads on an 8B model)',
    'calibration pairs cover every train frame first (paper: 2,000 pairs, every 9th pair, n_v = 100,000 per view)',
    'K is the TOTAL budget over 6 cameras (paper budgets are per image: 64/image equals K = 384)',
    'LoRA-merged FP16 InternLM2 with SDPA attention; paper used transformers 4.49 + flash-attn',
]


# ----------------------------------------------------------------------------- shared plumbing

def _store():
    from internvl_benchmark import store
    return store


def split_batch_starts(count, batch_size, num_gpus=2):
    """Contiguous halves of the batch starts (same as internvl_bias_swap._split_batch_starts)."""
    starts = list(range(0, int(count), int(batch_size)))
    if num_gpus <= 1:
        return [starts]
    n = len(starts)
    return [starts[(r * n) // num_gpus:((r + 1) * n) // num_gpus] for r in range(num_gpus)]


class StatusWriter:
    """Atomic status file with a background heartbeat."""

    def __init__(self, path, **initial):
        self.path = Path(path)
        self.state = dict(initial, pid=os.getpid(), heartbeat=time.time())
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, daemon=True)

    def _write(self):
        _store().atomic_json(self.path, dict(self.state))

    def _beat(self):
        while not self._stop.wait(10):
            self.update()

    def start(self):
        self.update()
        self._thread.start()
        return self

    def update(self, **values):
        with self._lock:
            self.state.update(values)
            self.state['heartbeat'] = time.time()
            self._write()

    def stop(self):
        self._stop.set()


def _read_status(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def launch_workers(root, module, ranks, *, attempt, status_prefix, totals, go_file=None, env_extra=None,
                   poll_seconds=1.0, stale_seconds=600.0):
    """Start one process per rank (``CUDA_VISIBLE_DEVICES=rank``), show progress and fail loudly."""
    from tqdm.auto import tqdm
    root = Path(root)
    go_file = Path(go_file) if go_file else None
    if go_file:
        go_file.unlink(missing_ok=True)
    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}
    for rank in ranks:
        (root / f'{status_prefix}_rank{rank}.json').unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
        env.update(env_extra or {})
        env['PYTHONPATH'] = os.pathsep.join([source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
        log = root / f'{status_prefix}_rank{rank}.log'
        handle = log.open('a', encoding='utf-8')
        proc = subprocess.Popen([sys.executable, '-m', module, '--root', str(root), '--rank', str(rank), '--attempt', attempt],
                                env=env, stdout=handle, stderr=subprocess.STDOUT)
        procs[rank] = (proc, handle, log)
    bars = {r: tqdm(total=int(totals.get(r, 0)), desc=f'GPU {r}', unit='row', position=i) for i, r in enumerate(ranks)}
    go_sent = False
    try:
        while True:
            states, done = {}, True
            for rank, (proc, _, log) in procs.items():
                status = _read_status(root / f'{status_prefix}_rank{rank}.json')
                state = status.get('state', 'starting')
                states[rank] = state
                rc = proc.poll()
                if state == 'failed' or (rc is not None and (rc != 0 or state != 'done')):
                    raise RuntimeError(f'Worker rank {rank} failed rc={rc} (see {log}): {status.get("error")}')
                if state != 'done' and time.time() - status.get('heartbeat', time.time()) > stale_seconds:
                    raise RuntimeError(f'Worker rank {rank} heartbeat is stale (see {log})')
                processed = int(totals.get(rank, 0)) if state == 'done' else int(status.get('processed', 0))
                if processed > bars[rank].n:
                    bars[rank].update(processed - bars[rank].n)
                bars[rank].set_postfix(stage=status.get('stage', state))
                done = done and state == 'done'
            if go_file and not go_sent and all(s in ('ready', 'running', 'done') for s in states.values()):
                _store().atomic_json(go_file, dict(attempt=attempt, started=time.time()))
                go_sent = True
            if done:
                break
            time.sleep(poll_seconds)
    finally:
        for bar in bars.values():
            bar.close()
        for proc, handle, _ in procs.values():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            handle.close()


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- prepare

def load_train_rows(prepared_input='', *, expected_hash=None, expected_count=C.TRAIN_COUNT, expected_frames=C.TRAIN_FRAMES):
    """Read the hash-pinned ``train.jsonl`` (from PREPARED_INPUT, else the pinned HF download), keeping only needed fields."""
    from internvl_benchmark.cache import frame_key, _hash
    if expected_hash is None:
        from internvl_lora.sources import PREPARED_HASHES
        expected_hash = PREPARED_HASHES['train']
    if prepared_input:
        base = Path(prepared_input)
        if base.is_file():
            path = base
        else:
            found = list(base.rglob('train.jsonl'))
            if len(found) != 1:
                raise ValueError('Expected exactly one train.jsonl under PREPARED_INPUT')
            path = found[0]
    else:
        from huggingface_hub import hf_hub_download
        from internvl_benchmark.artifacts import PREPARED_ID, PREPARED_REVISION
        path = Path(hf_hub_download(PREPARED_ID, 'train.jsonl', repo_type='dataset', revision=PREPARED_REVISION))
    if _hash(path) != expected_hash:
        raise ValueError('Pinned prepared train.jsonl hash mismatch')
    rows, frames = [], set()
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('split') != 'train':
                raise ValueError('train.jsonl contains a non-train row')
            frames.add(frame_key(row['camera_paths']))
            rows.append(dict(camera_paths=row['camera_paths'], question=row['question'], sample_id=row.get('sample_id'),
                             split='train'))
    if len(rows) != expected_count or len(frames) != expected_frames:
        raise ValueError(f'Train coverage mismatch: {len(rows)} rows / {len(frames)} frames')
    return rows


def prepare_run(output, *, adapter_repo=C.ADAPTER_REPO, adapter_revision=C.ADAPTER_REVISION, merged_model_input='',
                projected_cache_input=C.PROJECTED_CACHE_INPUT, base_input='', prepared_input='',
                layer=C.LAYER, top_heads=C.TOP_HEADS, top_m=C.TOP_M, subspace_dim=C.SUBSPACE_DIM,
                calib_pairs=C.CALIB_PAIRS, k=C.K, beta=C.BETA, batch_size=C.BATCH_SIZE, seed=C.SEED, run_preflight=True):
    """Resolve model/cache/test rows, tokenize the calibration rows and write run.json / execution.json / inputs."""
    from transformers import AutoTokenizer
    from internvl_benchmark.inputs import render_prompt, conversation_factory
    from internvl_online_pruning.artifacts import resolve_inputs, add_question_positions
    from .calibration import select_calibration_rows, tokenize_selected
    if not 1 <= int(calib_pairs) <= C.CALIB_PAIRS_MAX:
        raise ValueError(f'calib_pairs must be 1..{C.CALIB_PAIRS_MAX}')
    store = _store()
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows, source, execution = resolve_inputs(root, adapter_repo=adapter_repo, adapter_revision=adapter_revision,
                                             merged_model_input=merged_model_input, projected_cache_input=projected_cache_input,
                                             base_input=base_input, prepared_input=prepared_input)
    receipt = execution['cache_receipt']
    manifest = receipt['manifest']
    if manifest.get('schema') != C.ALL_SPLITS_SCHEMA or list(manifest.get('shape', [])) != C.ALL_SPLITS_SHAPE:
        raise ValueError('SGPrune calibration needs the all-splits projected cache (schema '
                         f'{C.ALL_SPLITS_SCHEMA}, shape {C.ALL_SPLITS_SHAPE}); got schema={manifest.get("schema")} '
                         f'shape={manifest.get("shape")}')
    train = load_train_rows(prepared_input)
    chosen = select_calibration_rows(train, int(calib_pairs), seed)
    model_dir = execution['model_dir']
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, use_fast=False, local_files_only=True)
    factory = conversation_factory(model_dir)
    calib = tokenize_selected(train, chosen, tokenizer, lambda q: render_prompt(q, factory), receipt['index'])
    calib = add_question_positions(calib, model_dir)
    store.atomic_jsonl(root / 'calib_inputs.jsonl', calib)
    store.atomic_jsonl(root / 'inputs.jsonl', rows)
    store.atomic_json(root / 'execution.json', execution)
    config = dict(layer=int(layer), top_heads=int(top_heads), top_m=int(top_m), subspace_dim=int(subspace_dim),
                  calib_pairs=int(calib_pairs), seed=int(seed), k=int(k), beta=float(beta), eps=C.EPS, pi_floor=C.PI_FLOOR,
                  batch_size=int(batch_size), cameras=C.CAMERAS, feature_dim=C.HIDDEN, count=len(rows))
    fingerprint = store.identity(dict(config=config, source=source, calib=[r['source_index'] for r in calib]))
    run = dict(config, schema=C.SCHEMA, fingerprint=fingerprint, run_preflight=bool(run_preflight),
               adapter=dict(repo=adapter_repo, revision=adapter_revision, resolved=source['model'].get('adapter')),
               model_dir=model_dir, deviations=DEVIATIONS)
    old = root / 'run.json'
    if old.exists() and store.read_json(old).get('fingerprint') != fingerprint:
        raise ValueError('OUTPUT already holds a different SGPrune run; choose a new OUTPUT directory')
    store.atomic_json(old, run)
    return run


# ----------------------------------------------------------------------------- calibration

def finalize_calibration(output):
    """Merge the per-GPU sufficient statistics exactly and write subspaces.npz + calibration_report.json."""
    from .calibration import merge_shards
    store = _store()
    root = Path(output)
    run = store.read_json(root / 'run.json')
    merged = merge_shards([root / 'calib_shard0.npz', root / 'calib_shard1.npz'], run['subspace_dim'])
    basis, stats, tracker = merged['basis'], merged['stats'], merged['tracker']
    target = root / 'subspaces.npz'
    temporary = root / 'subspaces.tmp.npz'
    np.savez(temporary, U=basis['U'], mean=basis['mean'], explained_variance_ratio=basis['explained_variance_ratio'],
             counts=basis['count'])
    temporary.replace(target)
    frames = {r['feature_index'] for r in store.read_jsonl(root / 'calib_inputs.jsonl')}
    rows = max(stats['rows'], 1)
    report = dict(
        schema=C.SCHEMA, fingerprint=run['fingerprint'], feature_space=FEATURE_SPACE, deviations=DEVIATIONS,
        layer=run['layer'], top_heads=run['top_heads'], top_m=run['top_m'], subspace_dim=run['subspace_dim'],
        calib_pairs=run['calib_pairs'], seed=run['seed'], rows=stats['rows'], frames_covered=len(frames),
        mean_candidates=stats['candidates'] / rows, mean_retained=stats['retained'] / rows, fallbacks=stats['fallbacks'],
        head_hist=stats['head_hist'], counts_per_camera=merged['counts'],
        explained_variance_ratio=basis['explained_variance_ratio'].tolist(),
        explained_variance_ratio_sum=basis['explained_variance_ratio'].sum(1).tolist(),
        rope_pi=dict(used=tracker.as_dict(), table=stats.get('pi_table'), max_delta=stats.get('max_delta')),
        seconds=stats.get('seconds'), subspaces_sha256=_sha256(target))
    store.atomic_json(root / 'calibration_report.json', report)
    return report


def run_calibration(output):
    """2-GPU offline calibration (Algorithm 1); skips a GPU whose shard already exists for this run."""
    store = _store()
    root = Path(output).resolve()
    run = store.read_json(root / 'run.json')
    report = root / 'calibration_report.json'
    if report.exists() and (root / 'subspaces.npz').exists() and store.read_json(report).get('fingerprint') == run['fingerprint']:
        return store.read_json(report)
    rows = store.read_jsonl(root / 'calib_inputs.jsonl')
    pending = []
    for rank in (0, 1):
        shard = root / f'calib_shard{rank}.npz'
        if shard.exists():
            with np.load(shard, allow_pickle=False) as data:
                if json.loads(str(data['extra_stats_json'])).get('fingerprint') == run['fingerprint']:
                    continue
            shard.unlink()
        pending.append(rank)
    if pending:
        launch_workers(root, 'internvl_sgprune.calib_worker', pending, attempt=uuid.uuid4().hex[:8], status_prefix='status_calib',
                       totals={r: len(rows[r::2]) for r in pending})
    return finalize_calibration(root)


# ----------------------------------------------------------------------------- online selection (Algorithm 2)

def run_online_selection(output, *, use_torch=False):
    """Algorithm 2 once per unique test frame, then map to all test rows. Writes selection.npy + selection_stats.json."""
    from internvl_benchmark.cache import CacheReader
    from .pruner import expand_to_rows, select_sgprune_frames, view_allocation_stats
    store = _store()
    root = Path(output).resolve()
    run = store.read_json(root / 'run.json')
    subspaces = root / 'subspaces.npz'
    digest = _sha256(subspaces)
    stats_path, target = root / 'selection_stats.json', root / 'selection.npy'
    if stats_path.exists() and target.exists():
        saved = store.read_json(stats_path)
        if saved.get('fingerprint') == run['fingerprint'] and saved.get('subspaces_sha256') == digest:
            return saved
    rows = store.read_jsonl(root / 'inputs.jsonl')
    reader = CacheReader(store.read_json(root / 'execution.json')['cache_receipt'])
    with np.load(subspaces, allow_pickle=False) as data:
        basis = data['U']
    frames = sorted({int(r['feature_index']) for r in rows})
    result = select_sgprune_frames(lambda i: np.asarray(reader[i]), frames, basis, k=run['k'], beta=run['beta'],
                                   eps=run.get('eps', C.EPS), use_torch=use_torch)
    selection = expand_to_rows(rows, frames, result['selection'])
    if selection.shape != (len(rows), run['k']) or selection.max() >= C.VISUAL_TOKENS or (np.diff(selection.astype(np.int64), axis=1) <= 0).any():
        raise ValueError('Invalid SGPrune selection')
    temporary = root / 'selection.tmp.npy'
    np.save(temporary, selection)
    temporary.replace(target)
    stats = dict(schema=C.SCHEMA, fingerprint=run['fingerprint'], subspaces_sha256=digest, k=run['k'], beta=run['beta'],
                 frames=len(frames), rows=len(rows), ms_per_frame=result['ms_per_frame'], seconds=result['seconds'],
                 view_allocation=view_allocation_stats(result['per_view']), selection_sha256=_sha256(target))
    store.atomic_json(stats_path, stats)
    return stats


# ----------------------------------------------------------------------------- benchmark

def _batch_done(folder, start):
    return (folder / f'batch_{start:06d}.jsonl').exists() and (folder / f'batch_{start:06d}.timing.json').exists()


def run_benchmark(output):
    """2-GPU full-test generation (resume-safe), then scoring and the results ZIP."""
    store = _store()
    root = Path(output).resolve()
    run = store.read_json(root / 'run.json')
    count, batch_size = int(run['count']), int(run['batch_size'])
    identity = store.identity(dict(fingerprint=run['fingerprint'], subspaces=_sha256(root / 'subspaces.npz'),
                                   selection=_sha256(root / 'selection.npy')))
    marker = root / 'benchmark' / 'identity.json'
    if marker.exists() and store.read_json(marker).get('identity') != identity:
        raise ValueError('Existing benchmark batches belong to a different run; choose a new OUTPUT directory')
    store.atomic_json(marker, dict(identity=identity))
    folder = root / 'benchmark' / 'batches'
    shards = split_batch_starts(count, batch_size, 2)
    pending = {r: [s for s in shards[r] if not _batch_done(folder, s)] for r in (0, 1)}
    ranks = [r for r in (0, 1) if pending[r]]
    if ranks:
        attempt = uuid.uuid4().hex[:8]
        store.atomic_json(root / 'shard_schedule.json', dict(attempt=attempt, shards=shards))
        totals = {r: sum(min(batch_size, count - s) for s in pending[r]) for r in ranks}
        launch_workers(root, 'internvl_sgprune.bench_worker', ranks, attempt=attempt, status_prefix='status_bench',
                       totals=totals, go_file=root / 'go.json')
    return build_report(root)


def build_report(output, *, score_fn=None):
    """Merge batches in eval order, score, write predictions/summary/timing and the ZIP."""
    if score_fn is None:
        from internvl_benchmark.scoring import score_rows as score_fn
    store = _store()
    root = Path(output).resolve()
    run = store.read_json(root / 'run.json')
    count, batch_size = int(run['count']), int(run['batch_size'])
    folder = root / 'benchmark' / 'batches'
    predictions, elapsed, by_rank, timings = [], 0.0, {}, []
    for start in range(0, count, batch_size):
        predictions.extend(store.read_jsonl(folder / f'batch_{start:06d}.jsonl'))
        timing = store.read_json(folder / f'batch_{start:06d}.timing.json')
        elapsed += float(timing.get('elapsed_s', 0.0))
        by_rank[str(timing.get('rank'))] = by_rank.get(str(timing.get('rank')), 0.0) + float(timing.get('elapsed_s', 0.0))
        timings.append(timing)
    predictions.sort(key=lambda r: int(r['eval_id']))
    if len(predictions) != count or [int(r['eval_id']) for r in predictions] != list(range(count)):
        raise ValueError(f'Expected eval ids 0..{count - 1}, got {len(predictions)} rows')
    store.atomic_jsonl(root / 'predictions.jsonl', predictions)
    scores = score_fn(predictions, count)
    metrics = scores['metrics'] if isinstance(scores, dict) and isinstance(scores.get('metrics'), dict) else scores
    summary = dict(schema=C.SCHEMA, fingerprint=run['fingerprint'], k=run['k'], beta=run['beta'], count=count,
                   metrics={m: float(v) for m, v in metrics.items() if isinstance(v, (int, float))},
                   diagnostics=scores.get('diagnostics') if isinstance(scores, dict) else None,
                   elapsed_s=round(elapsed, 2), elapsed_s_by_rank={r: round(v, 2) for r, v in by_rank.items()},
                   generated_tokens=sum(int(p.get('generated_length', 0)) for p in predictions),
                   stop_reasons={s: sum(p.get('stop_reason') == s for p in predictions) for s in {p.get('stop_reason') for p in predictions}})
    store.atomic_json(root / 'sgprune_summary.json', summary)
    store.atomic_json(root / 'timing.json', dict(batches=timings, elapsed_s=summary['elapsed_s'], by_rank=summary['elapsed_s_by_rank']))
    with (root / 'sgprune_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['k', 'beta', 'count', *summary['metrics'], 'elapsed_s'])
        writer.writeheader()
        writer.writerow(dict(k=summary['k'], beta=summary['beta'], count=count, elapsed_s=summary['elapsed_s'], **summary['metrics']))
    zip_path = root / 'internvl_sgprune_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ('run.json', 'calibration_report.json', 'selection_stats.json', 'sgprune_summary.json', 'sgprune_summary.csv',
                     'timing.json', 'predictions.jsonl', 'subspaces.npz', 'selection.npy'):
            if (root / name).is_file():
                archive.write(root / name, arcname=name)
        for path in sorted(root.glob('preflight_rank*.json')):
            archive.write(path, arcname=path.name)
    return dict(summary=summary, zip_path=str(zip_path))
