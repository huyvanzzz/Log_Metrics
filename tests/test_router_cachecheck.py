import json
import numpy as np
import pytest
from internvl_benchmark.cache import _signature
from internvl_router.cachecheck import compare_test_frames
import hashlib


def make_cache(folder, frames, keys, *, model='m', extra_keys=(), extra_frames=None):
    """A receipt shaped like validate_cache's result, with real files so CacheReader works."""
    folder.mkdir(parents=True)
    all_keys = list(keys) + list(extra_keys)
    array = frames if extra_frames is None else np.concatenate([frames, extra_frames])
    np.save(folder / 'projected.npy', array)
    for name in ('manifest.json', 'index.json'):
        (folder / name).write_text('{}')
    manifest = dict(model_identity=model, camera_order=['a'], preprocessing='p', frame_sha256=[hashlib.sha256(f.tobytes()).hexdigest() for f in array])
    return dict(path=str(folder), manifest=manifest, index={k: i for i, k in enumerate(all_keys)},
                signatures={n: _signature(folder / n) for n in ('manifest.json', 'index.json', 'projected.npy')})


def frames(seed=0, n=4):
    return np.random.default_rng(seed).normal(size=(n, 2, 3, 5)).astype(np.float16)


def test_identical_frames_are_proven_byte_identical_even_with_extra_splits(tmp_path):
    test = frames()
    keys = [f'k{i}' for i in range(4)]
    allsplits = make_cache(tmp_path / 'all', test[::-1].copy(), keys[::-1], extra_keys=['train0', 'val0'], extra_frames=frames(1, 2))
    report = compare_test_frames(make_cache(tmp_path / 'test', test, keys), allsplits)
    assert report == dict(frames=4, byte_identical=4, differing=0, layer='frame_sha256')


def test_small_numerical_differences_are_quantified(tmp_path):
    test = frames()
    other = test.copy()
    other[1] += np.float16(0.01)
    keys = [f'k{i}' for i in range(4)]
    report = compare_test_frames(make_cache(tmp_path / 'test', test, keys), make_cache(tmp_path / 'all', other, keys))
    assert report['differing'] == 1 and report['byte_identical'] == 3 and report['layer'] == 'numeric'
    assert 0.005 < report['max_abs'] < 0.02 and report['min_cosine'] > 0.99 and 0 < report['max_rel_l2'] < 0.05
    assert report['min_equal_fraction'] < 1


def test_missing_frames_and_different_models_are_rejected(tmp_path):
    test = frames()
    keys = [f'k{i}' for i in range(4)]
    receipt = make_cache(tmp_path / 'test', test, keys)
    with pytest.raises(ValueError, match='absent'):
        compare_test_frames(receipt, make_cache(tmp_path / 'a', test[:3].copy(), keys[:3]))
    with pytest.raises(ValueError, match='model_identity'):
        compare_test_frames(receipt, make_cache(tmp_path / 'b', test, keys, model='other'))
