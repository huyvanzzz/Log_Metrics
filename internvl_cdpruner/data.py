"""CDPruner selection persistence and validation."""
import os
from pathlib import Path
import tempfile
import time
import numpy as np
from internvl_benchmark.store import atomic_json, digest, identity, read_json
from .cdpruner import select_batch
from .config import DEFAULT_RELEVANCE_SIGN, VISUAL, config_name, normalize_layer


def save_cdpruner_selection(root, run, layer, rows, model, cache, *, select_fn=None, progress=lambda **k: None):
    """Compute and atomically persist CDPruner top-k visual indices for `layer`."""
    layer = normalize_layer(layer)
    exp = run['experiment']
    k = exp['k']
    batch_size = exp['batch_size']
    relevance_sign = exp.get('relevance_sign', DEFAULT_RELEVANCE_SIGN)
    folder = Path(root) / 'configs' / config_name(layer, k)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'selection.npy'
    receipt = folder / 'selection.json'
    policy = dict(
        layer=layer,
        k=k,
        relevance_sign=relevance_sign,
        mapping=exp['mapping'],
        method='cdpruner_conditional_diversity_dpp_v1',
    )
    if receipt.exists():
        old = read_json(receipt)
        if old['policy'] != policy or digest(path) != old['sha256']:
            raise ValueError('Selection identity/checksum mismatch')
        return old

    select_fn = select_fn or select_batch
    started = time.monotonic()
    fd, name = tempfile.mkstemp(dir=folder, suffix='.npy')
    os.close(fd)
    try:
        out = np.lib.format.open_memmap(name, mode='w+', dtype=np.uint16, shape=(len(rows), k))
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            features = [cache[r['feature_index']] for r in batch]
            if any(
                np.asarray(a).shape != (6, 256, 2048) or np.asarray(a).dtype != np.float16 or not np.isfinite(a).all()
                for a in features
            ):
                raise ValueError('Invalid projected cache batch')
            selected = select_fn(model, batch, features, layer, k, relevance_sign=relevance_sign)
            if selected.shape != (len(batch), k):
                raise ValueError(f'Unexpected selection shape: {selected.shape}')
            out[start:start + len(batch)] = selected
            progress(layer=layer, processed=start + len(batch), stage='selecting')
        out.flush()
        del out
        with open(name, 'r+b') as stream:
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)

    elapsed = time.monotonic() - started
    value = dict(
        policy=policy,
        shape=[len(rows), k],
        dtype='uint16',
        sha256=digest(path),
        selection_seconds=elapsed,
    )
    atomic_json(receipt, value)
    return value


def read_selection(folder, count, k):
    folder = Path(folder)
    meta = read_json(folder / 'selection.json')
    path = folder / 'selection.npy'
    if digest(path) != meta['sha256']:
        raise ValueError('Selection checksum mismatch')
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if a.shape != (count, k) or a.dtype != np.uint16 or (a >= VISUAL).any() or (np.diff(a.astype(np.int32), axis=1) <= 0).any():
        raise ValueError('Selection geometry/order differs')
    return a
