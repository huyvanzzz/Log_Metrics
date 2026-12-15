"""Read-only proof that the official-test frames of the all-splits cache equal the test-only cache the export was measured on.

Layer 1: per-frame sha256 (both manifests store sha256 of each frame's fp16 bytes, and both validators already checked them
against the payload). Equal hashes mean byte-identical frames. Layer 2, only for frames whose hashes differ: numeric error."""
import numpy as np


def _frame(receipt, index):
    from internvl_benchmark.cache import CacheReader
    return CacheReader(receipt)[index]


def compare_test_frames(test_receipt, all_receipt):
    for field in ('model_identity', 'camera_order', 'preprocessing'):
        if test_receipt['manifest'].get(field) != all_receipt['manifest'].get(field):
            raise ValueError(f'The two caches differ in {field}')
    keys = list(test_receipt['index'])
    missing = [k for k in keys if k not in all_receipt['index']]
    if missing:
        raise ValueError(f'{len(missing)} test frames are absent from the all-splits cache')
    test_hashes, all_hashes = test_receipt['manifest']['frame_sha256'], all_receipt['manifest']['frame_sha256']
    differing = [k for k in keys if test_hashes[test_receipt['index'][k]] != all_hashes[all_receipt['index'][k]]]
    report = dict(frames=len(keys), byte_identical=len(keys) - len(differing), differing=len(differing), layer='frame_sha256')
    if differing:
        stats = []
        for k in differing:
            a = np.asarray(_frame(test_receipt, test_receipt['index'][k]), dtype=np.float32)
            b = np.asarray(_frame(all_receipt, all_receipt['index'][k]), dtype=np.float32)
            norm = float(np.linalg.norm(a))
            stats.append(dict(max_abs=float(np.abs(a - b).max()), mean_abs=float(np.abs(a - b).mean()),
                              rel_l2=float(np.linalg.norm(a - b) / norm) if norm else float('inf'),
                              cosine=float((a * b).sum() / (norm * float(np.linalg.norm(b)))) if norm else 0.0,
                              equal_fraction=float((a == b).mean())))
        report.update(layer='numeric', max_abs=max(s['max_abs'] for s in stats), mean_abs=float(np.mean([s['mean_abs'] for s in stats])),
                      max_rel_l2=max(s['rel_l2'] for s in stats), min_cosine=min(s['cosine'] for s in stats),
                      min_equal_fraction=min(s['equal_fraction'] for s in stats))
    return report
