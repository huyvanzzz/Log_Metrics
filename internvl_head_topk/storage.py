"""Durable score shards, Top-K selections, and crash-resumable batch stores for Head-Subset Top-K."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from internvl_benchmark.store import _atomic, atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from .config import VISUAL, config_folder_name, shard_indices


def safe_path(root, *parts) -> Path:
    base = Path(root).resolve()
    target = base.joinpath(*parts).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f'Path escapes root: {target}')
    return target


def read_run(root) -> dict:
    run = read_json(safe_path(root, 'run.json'))
    if identity(run['experiment']) != run['fingerprint']:
        raise ValueError('Run fingerprint mismatch')
    return run


def initialize(root, run: dict, rows: list) -> dict:
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = safe_path(root, 'run.json')
    inputs_file = safe_path(root, 'inputs.jsonl')
    if path.exists():
        old = read_run(root)
        if old['fingerprint'] != run['fingerprint']:
            raise ValueError('Existing run fingerprint differs; choose a new OUTPUT directory')
        return old
    atomic_jsonl(inputs_file, rows)
    run = dict(run, inputs_file=str(inputs_file), inputs_sha256=digest(inputs_file))
    atomic_json(path, run)
    return run


def compute_head_subset_scores(raw_per_head: np.ndarray, unique_layers: list, head_configs: list) -> dict:
    """Compute raw mean visual attention over selected heads for each config.

    raw_per_head: float32 array of shape [B, len(unique_layers), 16, 1536] from P_last.
    Returns: dict[config_name -> float16 array of shape [B, 1536]].
    Matches `probs.mean(0)` over all 16 heads when heads == list(range(16)).
    """
    arr = np.asarray(raw_per_head, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[1] != len(unique_layers) or arr.shape[3] != VISUAL:
        raise ValueError(f'Unexpected raw_per_head shape {arr.shape} for layers {unique_layers}')
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError('Nonfinite or negative per-head attention values')

    layer_to_axis = {int(l): idx for idx, l in enumerate(unique_layers)}
    out = {}
    for cfg in head_configs:
        axis = layer_to_axis[int(cfg['layer'])]
        heads = [int(h) for h in cfg['heads']]
        mean_map = arr[:, axis, heads, :].mean(axis=1)  # [B, 1536]
        out[cfg['name']] = mean_map.astype(np.float16)
    return out


def select_topk_indices(scores_2d: np.ndarray, k: int) -> np.ndarray:
    """Deterministic Top-K selection per row: break ties by lowest index, then sort ascending for original RoPE."""
    arr = np.asarray(scores_2d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != VISUAL:
        raise ValueError(f'Expected scores shape [N, {VISUAL}], got {arr.shape}')
    if not np.isfinite(arr).all():
        raise ValueError('Nonfinite values in head-subset scores')
    n = arr.shape[0]
    order = np.argsort(-arr, axis=1, kind='stable')[:, :k]
    order.sort(axis=1)
    return order.astype(np.uint16)


class ScoreShard:
    """Per-GPU shard writer for Stage 1 head-subset score arrays."""

    def __init__(self, root, run: dict, rank: int):
        self.root = safe_path(root, 'scores', 'shards', f'rank{rank}')
        self.root.mkdir(parents=True, exist_ok=True)
        self.run = run
        self.rank = int(rank)
        self.config_names = [c['name'] for c in run['experiment']['head_configs']]
        self.indices = shard_indices(int(run['experiment']['count']), self.rank, 2)
        self.n = len(self.indices)
        self.receipts = self.root / 'receipts'
        self.receipts.mkdir(exist_ok=True)

        self.arrays = {}
        for name in self.config_names:
            p = self.root / f'{name}.npy'
            if p.exists():
                arr = np.load(p, mmap_mode='r+', allow_pickle=False)
                if arr.shape != (self.n, VISUAL) or arr.dtype != np.float16:
                    raise ValueError(f'Score shard shape/dtype mismatch for {name}: {arr.shape}, {arr.dtype}')
            else:
                arr = np.lib.format.open_memmap(p, mode='w+', dtype=np.float16, shape=(self.n, VISUAL))
                arr.flush()
            self.arrays[name] = arr

        self.done = set()
        for rp in sorted(self.receipts.glob('*.json')):
            rec = read_json(rp)
            if rec.get('fingerprint') != run['fingerprint']:
                raise ValueError('Score shard receipt fingerprint mismatch')
            self.done.update(rec['rows'])

    def commit(self, local_start: int, batch_scores: dict):
        first = batch_scores[self.config_names[0]]
        bsz = int(first.shape[0])
        rows = list(range(local_start, local_start + bsz))
        hashes = {}
        for name in self.config_names:
            val = np.asarray(batch_scores[name], dtype=np.float16)
            if val.shape != (bsz, VISUAL) or not np.isfinite(val).all():
                raise ValueError(f'Invalid batch scores for {name}: {val.shape}')
            self.arrays[name][local_start:local_start + bsz] = val
            self.arrays[name].flush()
            hashes[name] = hashlib.sha256(val.tobytes()).hexdigest()
        atomic_json(
            self.receipts / f'batch_{local_start:06d}.json',
            dict(fingerprint=self.run['fingerprint'], rank=self.rank, rows=rows, hashes=hashes),
        )
        self.done.update(rows)


def finalize_scores_and_selections(root, run: dict) -> Path:
    """Merge GPU0 + GPU1 score shards into scores/export/{name}.npy and write per-config Top-K selection.npy."""
    root = Path(root).resolve()
    export_dir = safe_path(root, 'scores', 'export')
    manifest_path = export_dir / 'manifest.json'
    if manifest_path.exists():
        old = read_json(manifest_path)
        if old.get('fingerprint') == run['fingerprint']:
            return manifest_path
        raise ValueError('Existing score export manifest fingerprint mismatch')

    exp = run['experiment']
    count = int(exp['count'])
    k = int(exp['k'])
    config_names = [c['name'] for c in exp['head_configs']]
    export_dir.mkdir(parents=True, exist_ok=True)

    s0 = ScoreShard(root, run, 0)
    s1 = ScoreShard(root, run, 1)
    if s0.done != set(range(s0.n)) or s1.done != set(range(s1.n)):
        raise ValueError('Incomplete score shards; cannot finalize')

    files_meta = {}
    for name in config_names:
        merged = np.concatenate([np.asarray(s0.arrays[name]), np.asarray(s1.arrays[name])], axis=0)
        if merged.shape != (count, VISUAL) or not np.isfinite(merged).all():
            raise ValueError(f'Merged score array invalid for {name}: {merged.shape}')
        out_npy = export_dir / f'{name}.npy'
        tmp_npy = export_dir / f'{name}.tmp.npy'
        np.save(tmp_npy, merged)
        os.replace(tmp_npy, out_npy)
        files_meta[name] = dict(file=f'{name}.npy', sha256=digest(out_npy), shape=[count, VISUAL], dtype='float16')

        # Build and save Top-K selection for Stage 2 benchmark
        sel = select_topk_indices(merged, k)
        cfg_dir = safe_path(root, 'configs', config_folder_name(name, k))
        cfg_dir.mkdir(parents=True, exist_ok=True)
        sel_npy = cfg_dir / 'selection.npy'
        sel_tmp = cfg_dir / 'selection.tmp.npy'
        np.save(sel_tmp, sel)
        os.replace(sel_tmp, sel_npy)
        atomic_json(
            cfg_dir / 'selection.json',
            dict(
                fingerprint=run['fingerprint'],
                name=name,
                k=k,
                count=count,
                sha256=digest(sel_npy),
                source_score_sha256=files_meta[name]['sha256'],
            ),
        )

    atomic_json(
        manifest_path,
        dict(schema=exp['schema'], fingerprint=run['fingerprint'], count=count, k=k, files=files_meta),
    )

    # Free shard temp memmaps after verified export
    shards_dir = safe_path(root, 'scores', 'shards')
    del s0, s1
    if shards_dir.exists():
        shutil.rmtree(shards_dir, ignore_errors=True)
    return manifest_path


def read_config_selection(cfg_folder: Path, count: int, k: int) -> np.ndarray:
    meta = read_json(cfg_folder / 'selection.json')
    sel_path = cfg_folder / 'selection.npy'
    if digest(sel_path) != meta['sha256']:
        raise ValueError(f'Selection SHA256 mismatch in {cfg_folder}')
    arr = np.load(sel_path, allow_pickle=False)
    if arr.shape != (count, k) or arr.dtype != np.uint16:
        raise ValueError(f'Selection shape/dtype mismatch in {cfg_folder}: {arr.shape}, {arr.dtype}')
    return arr


class BatchStore:
    """Crash-resumable batch-level prediction store for one head-subset config."""

    def __init__(self, root, run: dict, cfg_name: str):
        exp = run['experiment']
        self.run = run
        self.cfg_name = str(cfg_name)
        self.count = int(exp['count'])
        self.batch_size = int(exp['batch_size'])
        self.k = int(exp['k'])
        self.folder = safe_path(root, 'configs', config_folder_name(self.cfg_name, self.k))
        self.batches = self.folder / 'batches'
        self.batches.mkdir(parents=True, exist_ok=True)

    def all_starts(self):
        return list(range(0, self.count, self.batch_size))

    def _batch_path(self, start: int) -> Path:
        return self.batches / f'batch_{start:06d}.jsonl'

    def _receipt_path(self, start: int) -> Path:
        return self.batches / f'batch_{start:06d}.json'

    def is_batch_complete(self, start: int) -> bool:
        rp = self._receipt_path(start)
        bp = self._batch_path(start)
        if not (rp.exists() and bp.exists()):
            return False
        rec = read_json(rp)
        return rec.get('fingerprint') == self.run['fingerprint'] and digest(bp) == rec.get('sha256')

    def load(self, start: int):
        if not self.is_batch_complete(start):
            return None
        return read_jsonl(self._batch_path(start))

    def commit(self, start: int, rows: list, timing: dict):
        bp = self._batch_path(start)
        atomic_jsonl(bp, rows)
        atomic_json(
            self._receipt_path(start),
            dict(
                fingerprint=self.run['fingerprint'],
                name=self.cfg_name,
                start=int(start),
                count=len(rows),
                sha256=digest(bp),
                timing=timing,
            ),
        )

    def complete_rows(self) -> list:
        all_rows = []
        timings = []
        for start in self.all_starts():
            if not self.is_batch_complete(start):
                raise ValueError(f'Missing batch {start} for {self.cfg_name}')
            all_rows.extend(read_jsonl(self._batch_path(start)))
            timings.append(read_json(self._receipt_path(start))['timing'])
        if len(all_rows) != self.count:
            raise ValueError(f'Expected {self.count} rows for {self.cfg_name}, got {len(all_rows)}')
        pred_path = self.folder / 'predictions.jsonl'
        atomic_jsonl(pred_path, all_rows)
        atomic_json(
            self.folder / 'complete.json',
            dict(
                fingerprint=self.run['fingerprint'],
                name=self.cfg_name,
                k=self.k,
                count=len(all_rows),
                predictions_sha256=digest(pred_path),
                batches=len(timings),
                elapsed_s=sum(float(t.get('elapsed_s', 0.0)) for t in timings),
            ),
        )
        return all_rows

    def finalized_rows(self) -> list:
        meta = read_json(self.folder / 'complete.json')
        pred_path = self.folder / 'predictions.jsonl'
        if meta.get('fingerprint') != self.run['fingerprint'] or digest(pred_path) != meta.get('predictions_sha256'):
            raise ValueError(f'Finalized predictions mismatch for {self.cfg_name}')
        return read_jsonl(pred_path)
