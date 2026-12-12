"""Durable 2-GPU sharded storage and finalization for full-test PriorTR scores (Q, P, S)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json, digest, identity, read_json

METRICS = ('prior_q', 'posterior_p', 'priortr_s')
PRIORTR_EPS = 1e-10


def atomic_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def array_hash(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def shard_indices(count: int, rank: int, shards: int = 2):
    if shards != 2 or rank not in (0, 1):
        raise ValueError('Expected two fixed shards (rank 0 and rank 1)')
    midpoint = (count + 1) // 2
    return list(range(0, midpoint)) if rank == 0 else list(range(midpoint, count))


def compute_priortr_batch(raw_prior: np.ndarray, raw_posterior: np.ndarray, eps: float = PRIORTR_EPS):
    """Exact FP32 PriorTR scoring matching CodeChildCZJ/PriorTR (InternVL), returned as float16 arrays."""
    q_raw = np.asarray(raw_prior, dtype=np.float32)
    p_raw = np.asarray(raw_posterior, dtype=np.float32)
    if q_raw.shape != p_raw.shape or q_raw.ndim != 3:
        raise ValueError(f'Expected matching [B, L, V] arrays, got {q_raw.shape} vs {p_raw.shape}')
    if not np.isfinite(q_raw).all() or not np.isfinite(p_raw).all():
        raise ValueError('Nonfinite raw attention values')
    if (q_raw < 0).any() or (p_raw < 0).any():
        raise ValueError('Negative raw attention values')

    q = q_raw / (q_raw.sum(axis=-1, keepdims=True) + eps)
    p = p_raw / (p_raw.sum(axis=-1, keepdims=True) + eps)
    s = p * np.log((p + eps) / (q + eps))
    s = np.nan_to_num(s, nan=0.0, posinf=1e6, neginf=-1e6)
    s = np.clip(s, -65000.0, 65000.0)

    out = {
        'prior_q': q.astype(np.float16),
        'posterior_p': p.astype(np.float16),
        'priortr_s': s.astype(np.float16),
    }
    for name, arr in out.items():
        if not np.isfinite(arr).all():
            raise ValueError(f'Nonfinite float16 values in {name}')
    return out


def validate_block(name: str, values: np.ndarray, shape):
    if values.dtype != np.float16 or values.shape != tuple(shape) or not np.isfinite(values).all():
        raise ValueError(f'Invalid {name} shape/dtype/values: {values.shape} {values.dtype}')
    if name in ('prior_q', 'posterior_p') and (values < 0).any():
        raise ValueError(f'Negative probability values in {name}')


class PriorTRShard:
    """Crash-resumable memmap shard holding 3 separate float16 arrays: prior_q, posterior_p, priortr_s."""

    def __init__(self, config: dict, rank: int):
        self.config = config
        self.rank = rank
        self.rows = shard_indices(config['count'], rank, config['shards'])
        self.shape = (len(self.rows), len(config['layers']), config['visual_tokens'])
        self.root = Path(config['output']) / 'shards'
        self.root.mkdir(parents=True, exist_ok=True)
        self.paths = {name: self.root / f'{name}-{rank}.npy' for name in METRICS}
        self.receipts = self.root / f'receipts-{rank}'
        self.receipts.mkdir(exist_ok=True)
        self.done = set()

        missing = [name for name, p in self.paths.items() if not p.exists()]
        if missing:
            if len(missing) != len(METRICS) or any(self.receipts.iterdir()):
                raise ValueError(f'Partial/missing committed shard payload for rank {rank}: {missing}')
            for p in self.paths.values():
                arr = np.lib.format.open_memmap(p, mode='w+', dtype=np.float16, shape=self.shape)
                arr.flush()
                del arr

        arrays = {name: np.load(p, mmap_mode='r', allow_pickle=False) for name, p in self.paths.items()}
        try:
            for name, arr in arrays.items():
                if arr.shape != self.shape or arr.dtype != np.float16:
                    raise ValueError(f'Shard geometry mismatch for {name}: {arr.shape} {arr.dtype}')
            for file in sorted(self.receipts.glob('*.json')):
                r = read_json(file)
                sig = r.pop('receipt_sha256')
                if identity(r) != sig:
                    raise ValueError(f'Shard receipt checksum mismatch: {file}')
                if r['fingerprint'] != config['fingerprint']:
                    raise ValueError(f'Shard identity mismatch: {file}')
                begin, end = int(r['start']), int(r['end'])
                if begin < 0 or end > len(self.rows) or end <= begin or self.done.intersection(range(begin, end)):
                    raise ValueError(f'Invalid/duplicate shard commit range {begin}:{end}')
                for name in METRICS:
                    block = np.asarray(arrays[name][begin:end])
                    validate_block(name, block, (end - begin, *self.shape[1:]))
                    if array_hash(block) != r['checksums'][name]:
                        raise ValueError(f'Shard payload checksum mismatch for {name} in {file}')
                self.done.update(range(begin, end))
        finally:
            arrays.clear()

    def commit(self, start: int, batch_arrays: dict):
        first = batch_arrays[METRICS[0]]
        count = len(first)
        end = start + count
        if start < 0 or end > len(self.rows) or not count or self.done.intersection(range(start, end)):
            raise ValueError(f'Invalid/duplicate shard commit {start}:{end}')
        checksums = {}
        for name in METRICS:
            val = np.asarray(batch_arrays[name], dtype=np.float16)
            validate_block(name, val, (count, *self.shape[1:]))
            arr = np.load(self.paths[name], mmap_mode='r+', allow_pickle=False)
            arr[start:end] = val
            arr.flush()
            del arr
            with self.paths[name].open('r+b') as stream:
                os.fsync(stream.fileno())
            checksums[name] = array_hash(val)
        receipt = dict(fingerprint=self.config['fingerprint'], start=start, end=end, checksums=checksums)
        atomic_json(self.receipts / f'{start:06d}.json', dict(receipt, receipt_sha256=identity(receipt)))
        self.done.update(range(start, end))


def finalize_priortr_exports(config: dict, rows: list, metadata: dict) -> dict:
    """Merge 2 GPU shards into 3 separate portable float16 .npy files + float32 summary.npz."""
    root = Path(config['output'])
    export_dir = root / 'export'
    export_dir.mkdir(parents=True, exist_ok=True)
    summary_path = root / 'summary.npz'
    complete_path = root / 'complete.json'

    if complete_path.exists():
        receipt = read_json(complete_path)
        if receipt.get('fingerprint') != config['fingerprint']:
            raise ValueError('Existing complete.json fingerprint mismatch')
        return read_json(root / 'summary.json')

    if len(rows) != config['count'] or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Sample coverage mismatch')

    shape = (config['count'], len(config['layers']), config['visual_tokens'])
    shards = [PriorTRShard(config, rank) for rank in range(config['shards'])]
    for rank, shard in enumerate(shards):
        if shard.done != set(range(len(shard.rows))):
            raise ValueError(f'Incomplete shard coverage on GPU {rank}: {len(shard.done)}/{len(shard.rows)}')

    sums = {name: np.zeros(shape[1:], dtype=np.float64) for name in METRICS}
    s_pos_sum = np.zeros(shape[1:], dtype=np.float64)
    file_hashes = {}

    for name in METRICS:
        target = export_dir / f'{name}.npy'
        out = np.lib.format.open_memmap(target, mode='w+', dtype=np.float16, shape=shape)
        offset = 0
        with tqdm(total=config['count'], desc=f'Finalize {name}', unit='sample') as bar:
            for shard in shards:
                src = np.load(shard.paths[name], mmap_mode='r', allow_pickle=False)
                n = len(shard.rows)
                for start in range(0, n, 256):
                    end = min(n, start + 256)
                    chunk = np.asarray(src[start:end])
                    out[offset + start:offset + end] = chunk
                    sums[name] += chunk.sum(axis=0, dtype=np.float64)
                    if name == 'priortr_s':
                        s_pos_sum += np.maximum(chunk.astype(np.float32), 0.0).sum(axis=0, dtype=np.float64)
                    bar.update(end - start)
                del src
                offset += n
        out.flush()
        del out
        with target.open('r+b') as stream:
            os.fsync(stream.fileno())
        file_hashes[f'export/{name}.npy'] = digest(target)

    count = float(config['count'])
    atomic_npz(
        summary_path,
        {
            'Q_mean': (sums['prior_q'] / count).astype(np.float32),
            'P_mean': (sums['posterior_p'] / count).astype(np.float32),
            'S_mean': (sums['priortr_s'] / count).astype(np.float32),
            'S_pos_mean': (s_pos_sum / count).astype(np.float32),
            'count': np.array(config['count'], dtype=np.int64),
        },
    )
    file_hashes['summary.npz'] = digest(summary_path)

    manifest = dict(
        schema='internvl-priortr-scores-v1',
        fingerprint=config['fingerprint'],
        count=config['count'],
        shape=list(shape),
        dtype='float16',
        eps=PRIORTR_EPS,
        files={name: f'{name}.npy' for name in METRICS},
        sha256=file_hashes,
        sample_ids=[r['sample_id'] for r in rows],
        metadata=metadata,
    )
    atomic_json(export_dir / 'manifest.json', manifest)
    file_hashes['export/manifest.json'] = digest(export_dir / 'manifest.json')

    summary = dict(
        schema='internvl-priortr-scores-v1',
        questions=config['count'],
        shape=list(shape),
        dtype='float16',
        exports={name: str((export_dir / f'{name}.npy').resolve()) for name in METRICS},
        summary_npz=str(summary_path.resolve()),
    )
    atomic_json(root / 'summary.json', summary)
    file_hashes['summary.json'] = digest(root / 'summary.json')
    atomic_json(complete_path, dict(complete=True, fingerprint=config['fingerprint'], files=file_hashes))
    return summary
