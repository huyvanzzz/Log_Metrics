"""Crash-resumable fp16 memmap of DriveMM image features with per-batch receipts, a fingerprint and a checked manifest.

Same scheme as internvl_lora/cache.py: one preallocated `features.npy`, rows written by GPU workers, a receipt (rows +
sha256 of each row) written after each durable batch, `manifest.json` with whole-file and per-frame hashes at the end.
Unlike that cache, the row-to-GPU assignment is not part of the identity, so a resumed run may use another GPU count.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from internvl_benchmark.cache import _json, _read, frame_key

SCHEMA = 'drivemm-vision-test-v1'
FEATURES = 'features.npy'
IDENTITY_KEYS = ('schema', 'frames', 'index', 'shape', 'model', 'sources', 'images', 'pipeline')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def row_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_config(path):
    config = _read(path) if not isinstance(path, dict) else path
    if config.get('fingerprint') != fingerprint({k: config[k] for k in IDENTITY_KEYS}):
        raise ValueError('Cache run configuration fingerprint mismatch')
    return config


def initialize(output, frames, *, geometry, model, sources, images, pipeline):
    """Create (or re-open with an identical identity) the run folder and the preallocated fp16 memmap."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    index = {frame_key(frame): row for row, frame in enumerate(frames)}
    if len(index) != len(frames):
        raise ValueError('Duplicate frames')
    if len(geometry) != 3 or geometry[0] != 6 or any(type(n) is not int or n < 1 for n in geometry):
        raise ValueError(f'Invalid geometry {geometry}')
    config = dict(schema=SCHEMA, frames=frames, index=index, shape=[len(frames), *geometry], model=model,
                  sources=sources, images=images, pipeline=pipeline)
    config['fingerprint'] = fingerprint(config)
    config['output'] = str(root)
    path = root / 'runconfig.json'
    if path.exists():
        old = _read(path)
        if old.get('fingerprint') != config['fingerprint']:
            raise ValueError('An existing cache run here has a different identity (model, frames, images or pipeline); '
                             'use a new OUTPUT folder. Nothing was overwritten.')
        return path
    if any(root.iterdir()):
        raise ValueError(f'{root} is not empty and holds no cache run; refusing to write into it')
    needed = int(np.prod(config['shape'])) * 2
    if shutil.disk_usage(root).free < needed + 64 * 1024 * 1024:
        raise OSError(f'Not enough free space for {needed / 2**30:.2f} GiB of features')
    array = np.lib.format.open_memmap(root / FEATURES, mode='w+', dtype=np.float16, shape=tuple(config['shape']))
    array.flush()
    del array
    (root / 'receipts').mkdir()
    _json(root / 'index.json', index)
    _json(path, config)
    return path


def committed(config):
    """{row: sha256} of every receipted row, each re-hashed against the memmap."""
    config = read_config(config)
    root = Path(config['output'])
    array = np.load(root / FEATURES, mmap_mode='r')
    if list(array.shape) != config['shape'] or array.dtype != np.float16:
        raise ValueError('Feature file geometry/dtype mismatch')
    seen = {}
    for path in sorted((root / 'receipts').glob('*.json')):
        receipt = _read(path)
        if receipt.get('fingerprint') != config['fingerprint']:
            raise ValueError(f'Receipt {path.name} belongs to another run')
        rows, hashes = receipt.get('rows', []), receipt.get('hashes', [])
        if not rows or len(rows) != len(hashes):
            raise ValueError(f'Malformed receipt {path.name}')
        for row, digest in zip(rows, hashes):
            if type(row) is not int or not 0 <= row < config['shape'][0] or row in seen:
                raise ValueError(f'Invalid or duplicate row {row} in {path.name}')
            if row_digest(array[row]) != digest:
                raise ValueError(f'Row {row} does not match its receipt (file changed after commit)')
            seen[row] = digest
    return seen


def commit(config, rows, values, *, worker, stats=None):
    """Write rows durably, then their receipt. Rows already receipted are refused."""
    config = read_config(config)
    root = Path(config['output'])
    rows = [int(r) for r in rows]
    if not rows or len(set(rows)) != len(rows) or any(not 0 <= r < config['shape'][0] for r in rows):
        raise ValueError('Invalid rows')
    if values.dtype != np.float16 or list(values.shape) != [len(rows), *config['shape'][1:]]:
        raise ValueError(f'Values must be fp16 {[len(rows), *config["shape"][1:]]}, got {values.dtype} {list(values.shape)}')
    if not np.isfinite(values).all():
        raise FloatingPointError('Refusing to commit non-finite features')
    name = f'{rows[0]:06d}-{rows[-1]:06d}.json'
    if (root / 'receipts' / name).exists():
        raise ValueError(f'Receipt {name} already exists')
    array = np.load(root / FEATURES, mmap_mode='r+')
    array[rows] = values
    array.flush()
    del array
    with (root / FEATURES).open('r+b') as handle:
        os.fsync(handle.fileno())
    _json(root / 'receipts' / name, dict(fingerprint=config['fingerprint'], rows=rows,
                                         hashes=[row_digest(v) for v in values], worker=worker, stats=stats or {}))


def finalize(config, *, runtime):
    """Check full coverage, write manifest.json (hashes, provenance, runtime) and README.md; return validate()."""
    config = read_config(config)
    root = Path(config['output'])
    seen = committed(config)
    if set(seen) != set(range(config['shape'][0])):
        raise ValueError(f'Incomplete cache: {config["shape"][0] - len(seen)} frames missing')
    stats = [_read(p).get('stats', {}) for p in sorted((root / 'receipts').glob('*.json'))]
    max_abs = max((s.get('max_abs', 0.0) for s in stats), default=0.0)
    manifest = {k: config[k] for k in ('schema', 'shape', 'model', 'sources', 'images', 'pipeline')}
    manifest.update(complete=True, dtype='float16', frame_sha256=[seen[i] for i in range(len(seen))],
                    features_sha256=file_digest(root / FEATURES), index_sha256=file_digest(root / 'index.json'),
                    max_abs=max_abs, runtime=runtime, run_fingerprint=config['fingerprint'])
    manifest['fingerprint'] = fingerprint(manifest)
    _json(root / 'manifest.json', manifest)
    (root / 'README.md').write_text(
        'DriveMM (DriveMM/DriveMM) vision tower + mm_projector output, fp16, for the 189 DriveLM test frames.\n'
        'features.npy: [frame, camera, 729, 4096]; camera order Front, Front-Left, Front-Right, Back, Back-Left, '
        'Back-Right; frame row via index.json (frame_key of the six camera paths).\n'
        'This is the output of encode_images, before the image_newline token is appended (DriveMM adds 1 per camera).\n'
        'No questions or answers are included. Source images: DriveLM / nuScenes; their terms apply.\n', encoding='utf-8')
    return validate(root)


def validate(directory, *, expect=None):
    """Full check of a finished cache folder (any machine). `expect` = optional dict of manifest fields that must match."""
    root = Path(directory).resolve()
    manifest = _read(root / 'manifest.json')
    if manifest.get('fingerprint') != fingerprint({k: v for k, v in manifest.items() if k != 'fingerprint'}):
        raise ValueError('manifest.json fingerprint mismatch')
    if manifest.get('schema') != SCHEMA or not manifest.get('complete'):
        raise ValueError('Not a complete DriveMM test feature cache')
    for key, value in (expect or {}).items():
        if manifest.get(key) != value:
            raise ValueError(f'Cache {key} differs from what this run expects')
    if file_digest(root / 'index.json') != manifest['index_sha256']:
        raise ValueError('index.json checksum mismatch')
    if file_digest(root / FEATURES) != manifest['features_sha256']:
        raise ValueError('features.npy checksum mismatch')
    array = np.load(root / FEATURES, mmap_mode='r', allow_pickle=False)
    if list(array.shape) != manifest['shape'] or array.dtype != np.float16:
        raise ValueError('features.npy geometry mismatch')
    for row, digest in enumerate(manifest['frame_sha256']):
        if row_digest(array[row]) != digest:
            raise ValueError(f'Frame {row} checksum mismatch')
    return manifest


class CacheReader:
    """Read-only access to a validated cache: reader[frame_paths_or_key] -> fp16 [6, 729, 4096] view."""

    def __init__(self, directory, *, check=True):
        self.root = Path(directory).resolve()
        self.manifest = validate(self.root) if check else _read(self.root / 'manifest.json')
        self.index = _read(self.root / 'index.json')
        self.features = np.load(self.root / FEATURES, mmap_mode='r', allow_pickle=False)

    def row(self, frame):
        key = frame if isinstance(frame, str) else frame_key(frame)
        return self.index[key]

    def __getitem__(self, frame):
        return self.features[self.row(frame)]

    def __len__(self):
        return self.features.shape[0]
