"""Prepared router dataset on disk (numpy only) and ragged question helpers."""
import hashlib
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, read_json

SCHEMA = 'internvl-router-dataset-v1'
FILES = ('dataset.npz', 'embedding.npy', 'vocab.npy')


def pack_ragged(sequences):
    offsets = np.zeros(len(sequences) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(s) for s in sequences])
    values = np.concatenate([np.asarray(s, dtype=np.int32) for s in sequences]) if len(sequences) else np.zeros(0, np.int32)
    return offsets, values


def padded_batch(offsets, values, rows, *, pad=0):
    """Rows of a packed ragged array -> ([B,L] int64 ids, [B,L] bool mask), L = longest row in the batch."""
    lengths = offsets[np.asarray(rows) + 1] - offsets[np.asarray(rows)]
    width = int(lengths.max()) if len(rows) else 0
    ids = np.full((len(rows), width), pad, dtype=np.int64)
    mask = np.zeros((len(rows), width), dtype=bool)
    for i, row in enumerate(rows):
        n = int(lengths[i])
        ids[i, :n] = values[offsets[row]:offsets[row] + n]
        mask[i, :n] = True
    return ids, mask


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def save_dataset(folder, arrays, embedding, vocab, meta):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / 'dataset.npz', **arrays)
    np.save(folder / 'embedding.npy', np.ascontiguousarray(embedding, dtype=np.float16))
    np.save(folder / 'vocab.npy', np.asarray(vocab, dtype=np.int32))
    manifest = dict(schema=SCHEMA, meta=meta, files={n: _sha(folder / n) for n in FILES})
    atomic_json(folder / 'manifest.json', manifest)
    return manifest


def load_dataset(folder, *, verify=True):
    folder = Path(folder)
    manifest = read_json(folder / 'manifest.json')
    if manifest.get('schema') != SCHEMA:
        raise ValueError('Not a router dataset')
    if verify:
        for name, checksum in manifest['files'].items():
            if _sha(folder / name) != checksum:
                raise ValueError(f'Router dataset checksum mismatch: {name}')
    with np.load(folder / 'dataset.npz', allow_pickle=False) as stored:
        arrays = {k: stored[k] for k in stored.files}
    embedding = np.load(folder / 'embedding.npy', allow_pickle=False)
    vocab = np.load(folder / 'vocab.npy', allow_pickle=False)
    if embedding.shape != (len(vocab), 2048) or embedding.dtype != np.float16 or not np.isfinite(embedding).all():
        raise ValueError('Embedding subset geometry differs')
    return dict(arrays=arrays, embedding=embedding, vocab=vocab, meta=manifest['meta'], manifest=manifest)
