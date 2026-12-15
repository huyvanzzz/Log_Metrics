"""Ragged per-row Top-K from one stable Sum24 ranking, and K-bucketed benchmark batches."""
import os
from pathlib import Path
import tempfile
import numpy as np
from internvl_benchmark.store import atomic_json, digest, identity, read_json
from .config import K_VALUES, VISUAL_TOKENS


def stable_order(values):
    """[N,1536] float32 Sum24 scores -> [N,1536] uint16 indices, best first, ties broken by source order.

    The Top-K of every K is the first K entries of this ranking (same rule as internvl_sum24.data.topk_indices)."""
    from internvl_sum24.data import validate_sum
    values = validate_sum(values)
    if values.ndim != 2:
        raise ValueError('Expected [N,1536] Sum24 scores')
    return np.argsort(-values, axis=-1, kind='stable').astype(np.uint16)


def row_selection(order_row, k):
    """Sorted original positions of the K best visual tokens (what fuse_and_compact expects)."""
    if k not in K_VALUES:
        raise ValueError('K is not an allowed budget')
    return np.sort(order_row[:k]).astype(np.uint16)


def selection_matrix(order, k):
    """[N,k] sorted selections for one budget (used by the numerical preflight at K_max)."""
    return np.sort(order[:, :k], axis=1).astype(np.uint16)


def validate_selection_rows(selection):
    selection = np.asarray(selection)
    if selection.ndim != 2 or (selection >= VISUAL_TOKENS).any() or (np.diff(selection.astype(np.int32), axis=1) <= 0).any():
        raise ValueError('Selection order or range differs')


def plan_batches(ks, prompt_length, batch_size):
    """Row ids grouped by K (ascending), then prompt length, then eval id; every batch has one K."""
    ks, prompt_length = np.asarray(ks), np.asarray(prompt_length)
    if len(ks) != len(prompt_length) or type(batch_size) is not int or batch_size < 1:
        raise ValueError('Invalid batch plan inputs')
    index = np.lexsort((np.arange(len(ks)), prompt_length, ks))
    batches = []
    for k in K_VALUES:
        rows = [int(i) for i in index if ks[i] == k]
        batches += [rows[s:s + batch_size] for s in range(0, len(rows), batch_size)]
    if sum(map(len, batches)) != len(ks):
        raise ValueError('Every row must have an allowed K')
    return batches


def build_selection(root, reader, classes, *, loss_names, fingerprint, expected_count=None):
    """Write order.npy (+ per-loss k arrays) once, atomically, with a checksum receipt.

    `classes[name]` is [N] int class ids (0..6) predicted by the router for the official test rows."""
    from .config import TEST_COUNT
    expected_count = TEST_COUNT if expected_count is None else expected_count
    folder = Path(root) / 'selection'
    receipt_path = folder / 'selection.json'
    policy = dict(prompt_fingerprint=reader.manifest['fingerprint'], fingerprint=fingerprint, method='stable_global_prefix_v1',
                  k_values=list(K_VALUES), losses=list(loss_names))
    ks = {name: np.asarray(K_VALUES, dtype=np.int16)[np.asarray(classes[name])] for name in loss_names}
    for name in loss_names:
        if len(ks[name]) != len(reader.samples) or len(reader.samples) != expected_count:
            raise ValueError('Router K must cover every official test row')
    if receipt_path.exists():
        old = read_json(receipt_path)
        if old['policy'] != policy:
            raise ValueError('Selection identity mismatch; choose a new OUTPUT')
        verify_selection(root, old)
        return old
    folder.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=folder, suffix='.npy')
    os.close(fd)
    try:
        out = np.lib.format.open_memmap(name, mode='w+', dtype=np.uint16, shape=(len(reader.samples), VISUAL_TOKENS))
        for start in range(0, len(out), 256):
            out[start:start + 256] = stable_order(reader.array[start:start + 256])
        out.flush()
        del out
        with open(name, 'r+b') as stream:
            os.fsync(stream.fileno())
        os.replace(name, folder / 'order.npy')
    finally:
        Path(name).unlink(missing_ok=True)
    for loss in loss_names:
        np.save(folder / f'k_{loss}.npy', ks[loss])
    files = {n: digest(folder / n) for n in ['order.npy'] + [f'k_{l}.npy' for l in loss_names]}
    receipt = dict(policy=policy, files=files, histogram={l: np.bincount(np.searchsorted(K_VALUES, ks[l]), minlength=len(K_VALUES)).tolist() for l in loss_names})
    atomic_json(receipt_path, receipt)
    return receipt


def verify_selection(root, receipt=None):
    folder = Path(root) / 'selection'
    receipt = receipt or read_json(folder / 'selection.json')
    for name, checksum in receipt['files'].items():
        if digest(folder / name) != checksum:
            raise ValueError('Selection checksum mismatch: ' + name)
    order = np.load(folder / 'order.npy', mmap_mode='r', allow_pickle=False)
    if order.ndim != 2 or order.shape[1] != VISUAL_TOKENS or order.dtype != np.uint16:
        raise ValueError('Selection geometry differs')
    return receipt


def load_selection(root, loss):
    folder = Path(root) / 'selection'
    order = np.load(folder / 'order.npy', mmap_mode='r', allow_pickle=False)
    ks = np.load(folder / f'k_{loss}.npy', allow_pickle=False)
    if len(ks) != len(order) or not np.isin(ks, K_VALUES).all():
        raise ValueError('Selection K array differs')
    return order, ks


def selection_identity(receipt):
    return identity(receipt['policy'] | dict(files=receipt['files']))
