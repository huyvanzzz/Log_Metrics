"""Continuous-K Top-K selection: any integer K in [1, 1536] per row, one stable layer-17 ranking, exact-K batches.

`internvl_router.selection` restricts K to its 7 discrete budgets, so this module owns the continuous variant. It writes the
same receipt layout (`selection/selection.json` with `files` = order.npy + k_<name>.npy) so the unchanged
`internvl_router.state.BenchmarkStore` can bind its journals to the exact K arrays and ranking."""
import os
from pathlib import Path
import tempfile
import numpy as np
from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_router.config import K_VALUES
from internvl_router.selection import stable_order
from .config import TEST_COUNT, VISUAL_TOKENS

METHOD = 'continuous_k_layer17_stable_global_prefix_v1'


def _check_k(k):
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= int(k) <= VISUAL_TOKENS:
        raise ValueError(f'K must be an integer in [1, {VISUAL_TOKENS}] (range)')
    return int(k)


def row_selection_any_k(order_row, k):
    """Sorted ORIGINAL positions of the K best visual tokens (fuse_and_compact keeps the original RoPE positions)."""
    k = _check_k(k)
    return np.sort(np.asarray(order_row)[:k]).astype(np.uint16)


def plan_batches_continuous(ks, prompt_length, batch_size):
    """Row ids grouped by exact K (ascending), then prompt length, then row id; every batch has a single K (no padding)."""
    ks, prompt_length = np.asarray(ks), np.asarray(prompt_length)
    if len(ks) != len(prompt_length) or type(batch_size) is not int or batch_size < 1:
        raise ValueError('Invalid batch plan inputs')
    for k in np.unique(ks):
        _check_k(k)
    index = np.lexsort((np.arange(len(ks)), prompt_length, ks))
    batches, start = [], 0
    while start < len(index):
        stop = start
        while stop < len(index) and ks[index[stop]] == ks[index[start]]:
            stop += 1
        rows = [int(i) for i in index[start:stop]]
        batches += [rows[s:s + batch_size] for s in range(0, len(rows), batch_size)]
        start = stop
    return batches


def k_statistics(ks):
    ks = np.asarray(ks, dtype=np.float64)
    return dict(mean_k=float(ks.mean()), min_k=int(ks.min()), max_k=int(ks.max()), std_k=float(ks.std()),
                unique_k_count=int(np.unique(ks).size))


def _online_padded_mean(ks, order, batch_size):
    total = 0.0
    for start in range(0, len(order), batch_size):
        chunk = ks[order[start:start + batch_size]]
        total += float(chunk.max()) * len(chunk)
    return total / len(order)


def compute_online_padding_overhead(ks, batch_size=8, seed=0):
    """Mean K per row if requests arrive in random order and each batch is padded to its largest K.

    Reported for the continuous K and for the same K snapped to the nearest of the 7 discrete budgets, with one shared
    random permutation, so the paper can state the padding price of continuous K next to the zero-padding K-grouped number."""
    ks = np.asarray(ks, dtype=np.float64)
    snapped = np.asarray(K_VALUES, dtype=np.float64)[np.abs(ks[:, None] - np.asarray(K_VALUES, dtype=np.float64)[None]).argmin(1)]
    order = np.random.default_rng(seed).permutation(len(ks))
    padded = _online_padded_mean(ks, order, batch_size)
    discrete = _online_padded_mean(snapped, order, batch_size)
    return dict(batch_size=int(batch_size), seed=int(seed), mean_k=float(ks.mean()), online_batch8_padded_mean_k=padded,
                overhead_ratio=padded / float(ks.mean()), discrete7_mean_k=float(snapped.mean()),
                discrete7_online_padded_mean_k=discrete, discrete7_overhead_ratio=discrete / float(snapped.mean()))


def build_continuous_selection(root, reader, ks_by_name, *, fingerprint, expected_count=TEST_COUNT):
    """Write order.npy (stable layer-17 ranking) and one k_<name>.npy per configuration once, atomically, with checksums."""
    names = tuple(ks_by_name)
    folder = Path(root) / 'selection'
    receipt_path = folder / 'selection.json'
    ks = {}
    for name in names:
        value = np.asarray(ks_by_name[name])
        if len(value) != len(reader.samples) or len(value) != expected_count:
            raise ValueError('K must cover every official test row')
        for k in np.unique(value):
            _check_k(k)
        ks[name] = value.astype(np.int16)
    policy = dict(prompt_fingerprint=reader.manifest['fingerprint'], fingerprint=fingerprint, method=METHOD, configs=list(names))
    if receipt_path.exists():
        old = read_json(receipt_path)
        if old['policy'] != policy:
            raise ValueError('Selection identity mismatch; choose a new OUTPUT')
        verify_continuous_selection(root, old)
        return old
    folder.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix='.npy')
    os.close(fd)
    try:
        out = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint16, shape=(len(reader.samples), VISUAL_TOKENS))
        for start in range(0, len(out), 256):
            out[start:start + 256] = stable_order(reader.array[start:start + 256])
        out.flush()
        del out
        with open(tmp, 'r+b') as stream:
            os.fsync(stream.fileno())
        os.replace(tmp, folder / 'order.npy')
    finally:
        Path(tmp).unlink(missing_ok=True)
    for name in names:
        np.save(folder / f'k_{name}.npy', ks[name])
    files = {n: digest(folder / n) for n in ['order.npy'] + [f'k_{name}.npy' for name in names]}
    receipt = dict(policy=policy, files=files, stats={name: k_statistics(ks[name]) for name in names})
    atomic_json(receipt_path, receipt)
    return receipt


def verify_continuous_selection(root, receipt=None):
    folder = Path(root) / 'selection'
    receipt = receipt or read_json(folder / 'selection.json')
    for name, checksum in receipt['files'].items():
        if digest(folder / name) != checksum:
            raise ValueError('Selection checksum mismatch: ' + name)
    order = np.load(folder / 'order.npy', mmap_mode='r', allow_pickle=False)
    if order.ndim != 2 or order.shape[1] != VISUAL_TOKENS or order.dtype != np.uint16:
        raise ValueError('Selection geometry differs')
    return receipt


def load_continuous_selection(root, name):
    folder = Path(root) / 'selection'
    order = np.load(folder / 'order.npy', mmap_mode='r', allow_pickle=False)
    ks = np.load(folder / f'k_{name}.npy', allow_pickle=False)
    if len(ks) != len(order) or ks.min() < 1 or ks.max() > VISUAL_TOKENS:
        raise ValueError('Selection K array differs')
    return order, ks
