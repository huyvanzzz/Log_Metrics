"""CPU-only tests for the isolated internvl_priortr_inlayer package."""
import pytest

from internvl_priortr_inlayer.config import (
    METRICS,
    build_dual_schedule,
    config_name,
    validate_options,
)


def test_validate_options_enforces_inlayer_bounds():
    assert validate_options([0, 10, 22], 64, 8) == ([0, 10, 22], 64, 8)
    for bad in ([], [23], [24], [-1], [2, 2], [True], ['10']):
        with pytest.raises(ValueError):
            validate_options(bad, 64, 8)
    for bad_k in (0, 1537, 64.0, True):
        with pytest.raises(ValueError):
            validate_options([2], bad_k, 8)
    with pytest.raises(ValueError):
        validate_options([2], 64, 0)
    assert config_name('priortr_s', 10, 64) == 'priortr_s_layer_10_top_0064'
    assert config_name('posterior_p', 2, 32) == 'posterior_p_layer_02_top_0032'


def test_build_dual_schedule_assigns_full_layers_per_metric():
    sched = build_dual_schedule({'priortr_s': [2, 10, 16], 'posterior_p': [2, 10, 16]})
    assert sched['mode'] == 'dual_metric_inlayer'
    assert sched['assignments'] == [
        {'rank': 0, 'metric': 'priortr_s', 'layers': [2, 10, 16]},
        {'rank': 1, 'metric': 'posterior_p', 'layers': [2, 10, 16]},
    ]
    # Single metric remaining on resume still preserves metric ownership
    partial = build_dual_schedule({'priortr_s': [], 'posterior_p': [16]})
    assert partial['assignments'] == [{'rank': 1, 'metric': 'posterior_p', 'layers': [16]}]
    assert build_dual_schedule({'priortr_s': [], 'posterior_p': []}) == {'mode': 'empty', 'assignments': []}
    assert METRICS == ('priortr_s', 'posterior_p')


import zipfile
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_priortr_inlayer import data as inlayer_data
from internvl_priortr_inlayer.config import LAYERS, VISUAL


def _make_dual_export(folder, count=6, seed=5):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    s_arr = rng.normal(0, 1, size=(count, LAYERS, VISUAL)).astype(np.float16)
    p_arr = rng.uniform(0.001, 1.0, size=(count, LAYERS, VISUAL)).astype(np.float16)
    np.save(folder / 'priortr_s.npy', s_arr)
    np.save(folder / 'posterior_p.npy', p_arr)
    manifest = dict(
        schema='internvl-priortr-scores-v1',
        fingerprint='fp-dual',
        count=count,
        shape=[count, LAYERS, VISUAL],
        dtype='float16',
        eps=1e-10,
        files={'priortr_s': 'priortr_s.npy', 'posterior_p': 'posterior_p.npy'},
        sha256={
            'export/priortr_s.npy': digest(folder / 'priortr_s.npy'),
            'export/posterior_p.npy': digest(folder / 'posterior_p.npy'),
        },
        sample_ids=[f's-{i}' for i in range(count)],
        metadata=dict(measurement=dict(model=dict(base={'model_id': 'b'}, adapter=None)), source_provenance={}),
    )
    atomic_json(folder / 'manifest.json', manifest)
    return s_arr, p_arr


def test_open_dual_exports_and_metric_selections_from_folder_and_zip(tmp_path):
    s_arr, p_arr = _make_dual_export(tmp_path / 'raw' / 'export', count=6)
    exports = inlayer_data.open_dual_exports(str(tmp_path / 'raw'), expected_count=6)
    assert set(exports) == {'priortr_s', 'posterior_p'}
    np.testing.assert_array_equal(np.asarray(exports['priortr_s'].array), s_arr)
    np.testing.assert_array_equal(np.asarray(exports['posterior_p'].array), p_arr)

    out = tmp_path / 'out'
    for m in ('priortr_s', 'posterior_p'):
        inlayer_data.save_metric_selection(out, exports[m], 10, 4)
        sel = inlayer_data.read_metric_selection(out, m, 10, 6, 4)
        assert sel.shape == (6, 4) and sel.dtype == np.uint16
    assert (out / 'configs' / 'priortr_s_layer_10_top_0004' / 'selection.npy').is_file()
    assert (out / 'configs' / 'posterior_p_layer_10_top_0004' / 'selection.npy').is_file()

    # Also test reading both metrics from priortr_exports.zip
    zpath = tmp_path / 'priortr_exports.zip'
    with zipfile.ZipFile(zpath, 'w') as zf:
        for fn in ('priortr_s.npy', 'posterior_p.npy', 'manifest.json'):
            zf.write(tmp_path / 'raw' / 'export' / fn, f'export/{fn}')
    zexports = inlayer_data.open_dual_exports(str(zpath), expected_count=6, extract_root=tmp_path / 'cache')
    assert set(zexports) == {'priortr_s', 'posterior_p'}
