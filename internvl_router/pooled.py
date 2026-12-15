"""Mean-pooled projected visual features: one resumable fp16 memmap shared by train and test frames."""
import hashlib
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, read_json
from .config import CAMERAS, GRID, TOKENS_PER_CAMERA, validate_pool

SCHEMA = 'internvl-router-pooled-v1'


def pool_frame(frame, pool):
    """[6,256,2048] fp16 projected tokens (row-major 16x16 grid) -> [6,(16/pool)^2,2048] fp16, pooled in fp32."""
    pool = validate_pool(pool)
    frame = np.asarray(frame)
    if frame.shape != (CAMERAS, TOKENS_PER_CAMERA, 2048):
        raise ValueError('Projected frame geometry differs')
    side = GRID // pool
    grid = frame.astype(np.float32).reshape(CAMERAS, side, pool, side, pool, 2048)
    return grid.mean(axis=(2, 4)).reshape(CAMERAS, side * side, 2048).astype(np.float16)


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def build_pooled(output, reader, feature_indices, frame_keys, pool, *, chunk=64, progress=None):
    """Pool the frames `feature_indices` of a CacheReader into output/pooled.npy (+ pooled.json).

    Restart-safe: per-frame hashes of committed frames are re-checked before work resumes."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pool = validate_pool(pool)
    cells = (GRID // pool) ** 2
    count = len(feature_indices)
    if len(frame_keys) != count or len(set(frame_keys)) != count:
        raise ValueError('Pooled frames must be unique and keyed one-to-one')
    path, state_path = output / 'pooled.npy', output / 'pooled.json'
    identity = dict(schema=SCHEMA, pool=pool, count=count, frame_keys=list(frame_keys), source_index=[int(i) for i in feature_indices],
                    source_fingerprint=reader.manifest.get('fingerprint') or reader.manifest.get('payload_sha256'))
    shape = (count, CAMERAS, cells, 2048)
    hashes = []
    if state_path.exists():
        state = read_json(state_path)
        if state['identity'] != identity:
            raise ValueError('Pooled features exist for another identity; choose a new OUTPUT')
        hashes = state['frame_sha256']
        mapped = np.load(path, mmap_mode='r+', allow_pickle=False)
        if mapped.shape != shape or mapped.dtype != np.float16:
            raise ValueError('Pooled geometry differs')
        for i, h in enumerate(hashes):
            if _digest(mapped[i]) != h:
                raise ValueError('Committed pooled frame is corrupt; choose a new OUTPUT')
    else:
        if path.exists():
            raise ValueError('Orphan pooled.npy without state; remove it or choose a new OUTPUT')
        mapped = np.lib.format.open_memmap(path, mode='w+', dtype=np.float16, shape=shape)
    for start in range(len(hashes), count, chunk):
        stop = min(count, start + chunk)
        for i in range(start, stop):
            value = pool_frame(reader[int(feature_indices[i])], pool)
            if not np.isfinite(value).all():
                raise ValueError('Non-finite pooled frame')
            mapped[i] = value
            hashes.append(_digest(value))
        mapped.flush()
        atomic_json(state_path, dict(identity=identity, frame_sha256=hashes, complete=stop == count))
        if progress:
            progress(stop)
    if len(hashes) != count:
        raise ValueError('Pooled build did not cover every frame')
    atomic_json(state_path, dict(identity=identity, frame_sha256=hashes, complete=True))
    del mapped
    return dict(path=str(path), shape=list(shape), identity=identity)


def verify_pooled(output, *, expected_pool=None):
    output = Path(output)
    state = read_json(output / 'pooled.json')
    if not state.get('complete'):
        raise ValueError('Pooled features are incomplete')
    if expected_pool is not None and state['identity']['pool'] != expected_pool:
        raise ValueError('Pooled factor differs')
    mapped = np.load(output / 'pooled.npy', mmap_mode='r', allow_pickle=False)
    if mapped.shape[0] != len(state['frame_sha256']) or mapped.dtype != np.float16:
        raise ValueError('Pooled geometry differs from its receipt')
    for i, h in enumerate(state['frame_sha256']):
        if _digest(mapped[i]) != h:
            raise ValueError('Pooled frame checksum mismatch')
    return state


def verify_pooled_sample(output, *, every=64):
    """Cheap worker-side check: complete receipt, geometry, and every `every`-th frame checksum."""
    output = Path(output)
    state = read_json(output / 'pooled.json')
    if not state.get('complete'):
        raise ValueError('Pooled features are incomplete')
    mapped = np.load(output / 'pooled.npy', mmap_mode='r', allow_pickle=False)
    if mapped.shape[0] != len(state['frame_sha256']) or mapped.dtype != np.float16:
        raise ValueError('Pooled geometry differs from its receipt')
    for i in list(range(0, mapped.shape[0], every)) + [mapped.shape[0] - 1]:
        if _digest(mapped[i]) != state['frame_sha256'][i]:
            raise ValueError('Pooled frame checksum mismatch')
    return state
