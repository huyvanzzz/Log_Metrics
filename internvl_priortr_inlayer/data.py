"""Dual-metric score export loader (priortr_s + posterior_p) and per-metric Top-K selection storage."""
import os
import tempfile
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_priortr_benchmark.data import (
    align_rows,
    find_score_export,
    open_score_export,
    read_selection,
    topk_indices_signed,
)
from .config import COUNT, METRICS, config_name

__all__ = [
    'align_rows',
    'open_dual_exports',
    'read_metric_selection',
    'save_metric_selection',
    'topk_indices_signed',
]


def open_dual_exports(score_input='', *, expected_count=COUNT, extract_root=None, progress=False):
    """Open and validate both priortr_s and posterior_p from the same PriorTR score export."""
    exports = {}
    for metric in METRICS:
        folder = find_score_export(score_input, extract_root=extract_root, metric=metric)
        exports[metric] = open_score_export(folder, expected_count=expected_count, metric=metric, progress=progress)
    first, second = exports[METRICS[0]], exports[METRICS[1]]
    if first.manifest['fingerprint'] != second.manifest['fingerprint']:
        raise ValueError('priortr_s and posterior_p exports have different fingerprints')
    if first.manifest['sample_ids'] != second.manifest['sample_ids']:
        raise ValueError('priortr_s and posterior_p exports have different sample_ids')
    return exports


def _selection_policy(export, layer, k):
    return dict(
        metric=export.metric,
        layer=layer,
        k=k,
        prune_before=layer + 1,
        export_fingerprint=export.manifest['fingerprint'],
        score_sha256=export.score_sha256,
        method='global_stable_descending_score_then_source_order',
    )


def read_metric_selection(root, metric, layer, count, k):
    return read_selection(Path(root) / 'configs' / config_name(metric, layer, k), count, k)


def save_metric_selection(root, export, layer, k, block_size=256):
    folder = Path(root) / 'configs' / config_name(export.metric, layer, k)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'selection.npy'
    receipt = folder / 'selection.json'
    policy = _selection_policy(export, layer, k)
    count = export.array.shape[0]
    if receipt.exists():
        old = read_json(receipt)
        if old['policy'] != policy:
            raise ValueError('Selection identity mismatch; choose a new OUTPUT')
        read_selection(folder, count, k)
        return old
    fd, name = tempfile.mkstemp(dir=folder, suffix='.npy')
    os.close(fd)
    try:
        out = np.lib.format.open_memmap(name, mode='w+', dtype=np.uint16, shape=(count, k))
        for start in tqdm(range(0, count, block_size), desc=f'{export.metric} L{layer} Top-{k}', unit='block'):
            out[start:start + block_size] = topk_indices_signed(export.array[start:start + block_size, layer, :], k)
        out.flush()
        del out
        with open(name, 'r+b') as stream:
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    value = dict(policy=policy, shape=[count, k], dtype='uint16', sha256=digest(path))
    atomic_json(receipt, value)
    return value
