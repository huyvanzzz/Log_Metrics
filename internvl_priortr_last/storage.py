"""Stage-1 sharded score storage (only selected layers, e.g. [15, 17]) and Stage-2 atomic BatchStore."""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from filelock import FileLock
from tqdm.auto import tqdm

from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from internvl_priortr_benchmark.data import read_selection, topk_indices_signed
from .config import PRIORTR_EPS, SCHEMA, SCORE_METRICS, VISUAL, config_name, shard_indices


def array_hash(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def safe_path(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Unsafe output path')
    return path


def compute_priortr_last_batch(raw_prior: np.ndarray, raw_posterior_last: np.ndarray, eps: float = PRIORTR_EPS):
    """Exact FP32 PriorTR with query_aggregation='last', returned as float16 arrays [B, len(layers), 1536]."""
    q_raw = np.asarray(raw_prior, dtype=np.float32)
    p_raw = np.asarray(raw_posterior_last, dtype=np.float32)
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
        'posterior_p_last': p.astype(np.float16),
        'priortr_s_last': s.astype(np.float16),
    }
    for name, arr in out.items():
        if not np.isfinite(arr).all():
            raise ValueError(f'Nonfinite float16 values in {name}')
    return out


class ScoreShard:
    """Crash-resumable memmap shard for selected layers only (shape [shard_len, len(layers), 1536], float16)."""

    def __init__(self, root, run, rank: int):
        self.root = Path(root) / 'scores' / 'shards'
        self.root.mkdir(parents=True, exist_ok=True)
        self.run = run
        self.rank = rank
        exp = run['experiment']
        self.rows = shard_indices(exp['count'], rank, 2)
        self.shape = (len(self.rows), len(exp['layers']), VISUAL)
        self.paths = {m: self.root / f'{m}-{rank}.npy' for m in SCORE_METRICS}
        self.receipts = self.root / f'receipts-{rank}'
        self.receipts.mkdir(exist_ok=True)
        self.done = set()

        missing = [m for m, p in self.paths.items() if not p.exists()]
        if missing:
            if len(missing) != len(SCORE_METRICS) or any(self.receipts.iterdir()):
                raise ValueError(f'Partial score shard payload for rank {rank}: {missing}')
            for p in self.paths.values():
                arr = np.lib.format.open_memmap(p, mode='w+', dtype=np.float16, shape=self.shape)
                arr.flush()
                del arr

        arrays = {m: np.load(p, mmap_mode='r', allow_pickle=False) for m, p in self.paths.items()}
        try:
            for m, arr in arrays.items():
                if arr.shape != self.shape or arr.dtype != np.float16:
                    raise ValueError(f'Score shard geometry mismatch for {m}')
            for file in sorted(self.receipts.glob('*.json')):
                r = read_json(file)
                sig = r.pop('receipt_sha256')
                if identity(r) != sig or r['fingerprint'] != run['fingerprint']:
                    raise ValueError(f'Score shard receipt mismatch: {file}')
                begin, end = int(r['start']), int(r['end'])
                if begin < 0 or end > len(self.rows) or end <= begin or self.done.intersection(range(begin, end)):
                    raise ValueError(f'Invalid score shard range {begin}:{end}')
                for m in SCORE_METRICS:
                    block = np.asarray(arrays[m][begin:end])
                    if not np.isfinite(block).all() or array_hash(block) != r['checksums'][m]:
                        raise ValueError(f'Score shard checksum mismatch for {m}')
                self.done.update(range(begin, end))
        finally:
            arrays.clear()

    def commit(self, start: int, batch_arrays: dict):
        count = len(batch_arrays[SCORE_METRICS[0]])
        end = start + count
        if start < 0 or end > len(self.rows) or not count or self.done.intersection(range(start, end)):
            raise ValueError(f'Invalid/duplicate score shard commit {start}:{end}')
        checksums = {}
        for m in SCORE_METRICS:
            val = np.asarray(batch_arrays[m], dtype=np.float16)
            if val.shape != (count, *self.shape[1:]) or not np.isfinite(val).all():
                raise ValueError(f'Invalid score batch for {m}')
            arr = np.load(self.paths[m], mmap_mode='r+', allow_pickle=False)
            arr[start:end] = val
            arr.flush()
            del arr
            with self.paths[m].open('r+b') as stream:
                os.fsync(stream.fileno())
            checksums[m] = array_hash(val)
        receipt = dict(fingerprint=self.run['fingerprint'], start=start, end=end, checksums=checksums)
        atomic_json(self.receipts / f'{start:06d}.json', dict(receipt, receipt_sha256=identity(receipt)))
        self.done.update(range(start, end))


def finalize_scores_and_selections(root, run, rows):
    """Merge 2 score shards -> scores/export/{prior_q,posterior_p_last,priortr_s_last}.npy + Top-K selections."""
    root = Path(root)
    exp = run['experiment']
    export_dir = root / 'scores' / 'export'
    export_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = export_dir / 'manifest.json'
    layers = exp['layers']
    count = exp['count']
    k = exp['k']

    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest.get('fingerprint') != run['fingerprint']:
            raise ValueError('Score export fingerprint mismatch')
    else:
        shards = [ScoreShard(root, run, r) for r in (0, 1)]
        for r, sh in enumerate(shards):
            if sh.done != set(range(len(sh.rows))):
                raise ValueError(f'Incomplete score shard on GPU {r}: {len(sh.done)}/{len(sh.rows)}')
        shape = (count, len(layers), VISUAL)
        hashes = {}
        for m in SCORE_METRICS:
            target = export_dir / f'{m}.npy'
            out = np.lib.format.open_memmap(target, mode='w+', dtype=np.float16, shape=shape)
            offset = 0
            for sh in shards:
                src = np.load(sh.paths[m], mmap_mode='r', allow_pickle=False)
                n = len(sh.rows)
                for start in range(0, n, 256):
                    end = min(n, start + 256)
                    out[offset + start:offset + end] = np.asarray(src[start:end])
                del src
                offset += n
            out.flush()
            del out
            with target.open('r+b') as stream:
                os.fsync(stream.fileno())
            hashes[m] = digest(target)
        manifest = dict(
            schema=SCHEMA,
            fingerprint=run['fingerprint'],
            count=count,
            layers=layers,
            shape=list(shape),
            dtype='float16',
            eps=PRIORTR_EPS,
            posterior_mode='last',
            files={m: f'{m}.npy' for m in SCORE_METRICS},
            sha256=hashes,
            sample_ids=[r['sample_id'] for r in rows],
        )
        atomic_json(manifest_path, manifest)

    # Derive deterministic Top-K selections from priortr_s_last.npy for each layer
    s_arr = np.load(export_dir / 'priortr_s_last.npy', mmap_mode='r', allow_pickle=False)
    selections = {}
    for axis, layer in enumerate(layers):
        folder = root / 'configs' / config_name(layer, k)
        folder.mkdir(parents=True, exist_ok=True)
        sel_path = folder / 'selection.npy'
        sel_json = folder / 'selection.json'
        policy = dict(
            metric='priortr_s_last',
            posterior_mode='last',
            layer=layer,
            k=k,
            export_fingerprint=manifest['fingerprint'],
            score_sha256=manifest['sha256']['priortr_s_last'],
            method='global_stable_descending_signed_score_then_source_order',
        )
        if sel_json.exists():
            old = read_json(sel_json)
            if old['policy'] != policy:
                raise ValueError(f'Selection policy mismatch for layer {layer}')
            read_selection(folder, count, k)
            selections[layer] = old
            continue
        fd, name = tempfile.mkstemp(dir=folder, suffix='.npy')
        os.close(fd)
        try:
            out = np.lib.format.open_memmap(name, mode='w+', dtype=np.uint16, shape=(count, k))
            for start in tqdm(range(0, count, 256), desc=f'Top-{k} L{layer} (S_last)', unit='block'):
                out[start:start + 256] = topk_indices_signed(s_arr[start:start + 256, axis, :], k)
            out.flush()
            del out
            with open(name, 'r+b') as stream:
                os.fsync(stream.fileno())
            os.replace(name, sel_path)
        finally:
            Path(name).unlink(missing_ok=True)
        meta = dict(policy=policy, shape=[count, k], dtype='uint16', sha256=digest(sel_path))
        atomic_json(sel_json, meta)
        selections[layer] = meta
    del s_arr
    return manifest, selections


def read_run(root):
    root = Path(root)
    run = read_json(root / 'run.json')
    if run.get('schema') != SCHEMA or identity(run['experiment']) != run['fingerprint']:
        raise ValueError('Run identity mismatch')
    if digest(root / 'inputs.jsonl') != run['inputs_sha256']:
        raise ValueError('Input mapping checksum mismatch')
    return run


def initialize(root, experiment, rows, mode):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / 'prepare.lock')):
        if (root / 'run.json').exists():
            run = read_run(root)
            if mode == 'measure':
                raise FileExistsError('Run exists; use auto/resume or a new OUTPUT')
            if run['experiment'] != experiment or read_jsonl(root / 'inputs.jsonl') != rows:
                raise ValueError('Resume identity mismatch; choose a new OUTPUT')
        else:
            if mode == 'resume':
                raise FileNotFoundError('No run to resume')
            atomic_jsonl(root / 'inputs.jsonl', rows)
            run = dict(schema=SCHEMA, experiment=experiment, fingerprint=identity(experiment),
                       inputs_sha256=digest(root / 'inputs.jsonl'))
            atomic_json(root / 'run.json', run)
    return run


class BatchStore:
    def __init__(self, root, run, layer):
        self.root = Path(root)
        self.run = run
        self.layer = layer
        self.folder = self.root / 'configs' / config_name(layer, run['experiment']['k'])
        self.inputs = read_jsonl(self.root / 'inputs.jsonl')
        self.batch = run['experiment']['batch_size']
        self.count = len(self.inputs)
        self.spec = read_json(self.folder / 'selection.json') if (self.folder / 'selection.json').exists() else None
        self.fingerprint = identity(dict(experiment=run['fingerprint'], layer=layer, selection=self.spec))

    def all_starts(self):
        return list(range(0, self.count, self.batch))

    def expected(self, start):
        if type(start) is not int or start < 0 or start >= self.count or start % self.batch:
            raise ValueError('Invalid batch offset')
        return self.inputs[start:start + self.batch]

    def is_batch_complete(self, start):
        return (self.folder / 'batches' / f'{start:06d}.json').exists()

    def load(self, start):
        path = self.folder / 'batches' / f'{start:06d}.json'
        if not path.exists():
            return None
        value = read_json(path)
        payload = value['payload']
        if identity(payload) != value['sha256'] or payload['fingerprint'] != self.fingerprint:
            raise ValueError('Batch checksum/identity mismatch')
        self._check(start, payload['rows'])
        return payload

    def _check(self, start, rows):
        expected = self.expected(start)
        if len(rows) != len(expected) or any(any(row.get(k) != src[k] for k in ('sample_id', 'eval_id'))
                                              for row, src in zip(rows, expected)):
            raise ValueError('Batch sample IDs/order differ')
        for row, src in zip(rows, expected):
            if 'answer' in src and row.get('reference') != src['answer']:
                raise ValueError('Prediction reference differs')
            if 'question' in src and row.get('question') != src['question']:
                raise ValueError('Prediction question differs')

    def commit(self, start, rows, timing):
        self._check(start, rows)
        if self.load(start) is not None:
            raise ValueError('Batch already committed')
        payload = dict(fingerprint=self.fingerprint, start=start, rows=rows, timing=timing)
        atomic_json(self.folder / 'batches' / f'{start:06d}.json', dict(payload=payload, sha256=identity(payload)))

    def complete_rows(self):
        result = []
        for start in self.all_starts():
            val = self.load(start)
            if val is None:
                raise ValueError(f'Incomplete layer {self.layer}, batch {start}')
            result.extend(val['rows'])
        return result

    def finalized_rows(self):
        meta = read_json(self.folder / 'complete.json')
        path = self.folder / 'predictions.jsonl'
        if meta['fingerprint'] != self.fingerprint or digest(path) != meta['predictions_sha256']:
            raise ValueError('Final predictions checksum mismatch')
        rows = read_jsonl(path)
        if len(rows) != self.count or meta['count'] != self.count:
            raise ValueError('Final coverage differs')
        for start in self.all_starts():
            self._check(start, rows[start:start + self.batch])
        if (self.folder / 'batches').exists() and rows != self.complete_rows():
            raise ValueError('Final predictions differ from committed batches')
        return rows
