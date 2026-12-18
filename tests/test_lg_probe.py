from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from internvl_lg_probe.metrics import (
    COORD_RE,
    compute_frame_global_scores,
    compute_local_divergences,
    fuse_local_global,
    histogram_24_layers,
    minmax_per_sample,
)
from internvl_lg_probe.runtime import (
    compute_lg_probe,
    new_frame_global_table,
    run_lg_probe,
    variant_names,
)

REPO = Path(__file__).resolve().parent.parent


def test_compute_frame_global_scores_g1_and_g2():
    rng = np.random.default_rng(0)
    # 64 normal tokens (norm ~ 1) + 2 high-norm V-sink outliers (norm ~ 20)
    v = rng.standard_normal((66, 32)).astype(np.float32)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    v[0] *= 20.0
    v[1] *= 20.0

    scores = compute_frame_global_scores(v, pca_iters=10)
    assert set(scores.keys()) == {'g1_norm', 'g1_outlier', 'g2_pca'}
    for k, arr in scores.items():
        assert arr.shape == (66,) and arr.dtype == np.float32
        assert np.isfinite(arr).all() and (arr >= 0).all()

    # Outlier mask must flag the 2 high-norm tokens
    assert scores['g1_outlier'][0] == 1.0 and scores['g1_outlier'][1] == 1.0
    assert scores['g1_outlier'][2:].sum() == 0.0

    # Two equal-norm outliers in random directions make the top-2 eigenvalues almost degenerate, so
    # 10 power steps are NOT converged here (see the clear-gap test below). The same algorithm run to
    # convergence must equal the exact SVD 1st right singular vector.
    vc = v - v.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(vc, full_matrices=False)
    exact_pca = np.abs(vc @ vt[0])
    converged = compute_frame_global_scores(v, pca_iters=2000)['g2_pca']
    np.testing.assert_allclose(converged, exact_pca, rtol=1e-3, atol=1e-3)


def test_g1_norm_and_outlier_exact_threshold():
    v = np.zeros((10, 4), dtype=np.float32)
    v[:, 0] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 30]
    s = compute_frame_global_scores(v, outlier_z=2.0)
    np.testing.assert_allclose(s['g1_norm'], np.abs(v[:, 0]), rtol=1e-6)
    norms = np.abs(v[:, 0])
    expected = (norms > norms.mean() + 2.0 * norms.std()).astype(np.float32)
    np.testing.assert_array_equal(s['g1_outlier'], expected)
    assert s['g1_outlier'].sum() == 1.0 and s['g1_outlier'][-1] == 1.0


def test_g2_pca_is_deterministic_and_matches_svd_with_clear_gap():
    rng = np.random.default_rng(3)
    # One dominant direction (clear eigengap) like real projected features.
    direction = rng.standard_normal(64).astype(np.float32)
    direction /= np.linalg.norm(direction)
    v = rng.standard_normal((300, 64)).astype(np.float32) * 0.3
    v += rng.standard_normal((300, 1)).astype(np.float32) * 4.0 * direction[None, :]
    a = compute_frame_global_scores(v, pca_iters=10)['g2_pca']
    b = compute_frame_global_scores(v.copy(), pca_iters=10)['g2_pca']
    np.testing.assert_array_equal(a, b)
    vc = v - v.mean(axis=0, keepdims=True)
    exact = np.abs(vc @ np.linalg.svd(vc, full_matrices=False)[2][0])
    np.testing.assert_allclose(a, exact, rtol=1e-3, atol=1e-3)


def test_global_scores_reject_bad_input():
    with pytest.raises(ValueError):
        compute_frame_global_scores(np.full((4, 3), np.nan, dtype=np.float32))
    with pytest.raises(ValueError):
        compute_frame_global_scores(np.ones((4, 3), dtype=np.float32), pca_iters=0)


def test_compute_local_divergences_and_fusion():
    # 2 samples, 4 layers, 8 tokens
    p = np.full((2, 4, 8), 1.0 / 8.0, dtype=np.float32)
    q = np.full((2, 4, 8), 1.0 / 8.0, dtype=np.float32)
    # Make layer 2 peaked on token 0, layer 3 peaked on token 1
    p[:, 2, :] = np.array([0.86, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float32)
    p[:, 3, :] = np.array([0.02, 0.86, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float32)

    kl, js = compute_local_divergences(p, q)
    assert kl.shape == (2, 4) and js.shape == (2, 4)
    assert np.allclose(kl[:, 0], 0.0, atol=1e-5)
    assert kl[0, 2] > 1.0 and js[0, 2] > 0.2

    # Global score favors layer 3 over layer 2
    g = np.array([[0.1, 0.1, 0.2, 0.9], [0.1, 0.1, 0.2, 0.9]], dtype=np.float32)
    l_star = fuse_local_global(kl, g)
    assert l_star.tolist() == [3, 3]


def test_kl_js_match_scipy_free_reference():
    rng = np.random.default_rng(5)
    p = rng.random((3, 5, 16)).astype(np.float32)
    q = rng.random((3, 5, 16)).astype(np.float32)
    kl, js = compute_local_divergences(p, q)
    ph = (p / p.sum(-1, keepdims=True)).astype(np.float64)
    qh = (q / q.sum(-1, keepdims=True)).astype(np.float64)
    m = 0.5 * (ph + qh)
    np.testing.assert_allclose(kl, (ph * np.log(ph / qh)).sum(-1), rtol=1e-3, atol=1e-5)
    ref_js = 0.5 * (ph * np.log(ph / m)).sum(-1) + 0.5 * (qh * np.log(qh / m)).sum(-1)
    np.testing.assert_allclose(js, ref_js, rtol=1e-3, atol=1e-5)
    assert (js >= 0).all() and (js <= np.log(2) + 1e-4).all()


def test_minmax_and_flat_curve_does_not_force_layer_zero():
    x = np.array([[1.0, 3.0, 2.0], [5.0, 5.0, 5.0]], dtype=np.float32)
    out = minmax_per_sample(x)
    np.testing.assert_allclose(out[0], [0.0, 1.0, 0.5], atol=1e-6)
    np.testing.assert_array_equal(out[1], [1.0, 1.0, 1.0])
    # Flat global curve (e.g. no outlier in frame) must leave the decision to Local.
    local = np.array([[0.0, 0.2, 1.0, 0.1]], dtype=np.float32)
    flat = np.zeros((1, 4), dtype=np.float32)
    assert fuse_local_global(local, flat).tolist() == [2]


def test_histogram_24_layers():
    l_star = np.array([16, 17, 17, 17], dtype=np.int64)
    is_coord = np.array([True, True, False, False], dtype=bool)
    hist = histogram_24_layers(l_star, is_coord, num_layers=24)
    assert hist['count'] == 4
    assert hist['layers'][17]['all'] == 3
    assert hist['layers'][17]['with_coords'] == 1
    assert hist['layers'][17]['no_cam_tag'] == 2
    assert hist['layers'][17]['pct'] == 75.0
    assert hist['layers'][17]['no_cam_tag_pct'] == 100.0
    assert hist['mean_l_star'] == 16.75 and hist['median_l_star'] == 17.0
    assert hist['with_coords_mean_l_star'] == 16.5 and hist['no_cam_tag_mean_l_star'] == 17.0
    assert sum(r['all'] for r in hist['layers'].values()) == 4
    with pytest.raises(ValueError):
        histogram_24_layers(np.array([24]), np.array([True]))


def test_coord_regex_matches_map_qcts():
    from internvl_map_qcts.qcts import COORD_RE as MAP_RE

    assert COORD_RE.pattern == MAP_RE.pattern
    assert COORD_RE.search('Is <c1,CAM_BACK,1015.8,520.8> a sign?')
    assert not COORD_RE.search('What is the weather?')


# ----- synthetic end-to-end -------------------------------------------------

N, L, V, D, F = 70, 24, 1536, 16, 4


def _synthetic(rng):
    """Frames with G1/G2 structure; layer 17 has the (planted) best Local+Global profile."""
    frame_indices = (np.arange(N) % F).astype(np.int64)
    embeds = rng.standard_normal((F, V, D)).astype(np.float32)
    embeds[:, :5] *= 15.0  # V-sink outliers in first tokens of every frame
    q = rng.random((N, L, V)).astype(np.float32) + 0.05
    q /= q.sum(-1, keepdims=True)
    p = rng.random((N, L, V)).astype(np.float32) * 0.2 + 0.01
    p[:, 16, 5:25] += 3.0      # strong Local, no sink mass
    p[:, 17, 5:25] += 3.0      # strong Local ...
    p[:, 17, :5] += 8.0        # ... plus sink mass (Global)
    p /= p.sum(-1, keepdims=True)
    p *= 0.9                   # visual mass < 1 like real P_last
    questions = [('<c1,CAM_FRONT,100.0,200.0> x' if i % 3 == 0 else 'no coords') for i in range(N)]
    return frame_indices, embeds, p, q, questions


def test_compute_lg_probe_end_to_end_plants_layer_17():
    rng = np.random.default_rng(11)
    fidx, embeds, p, q, questions = _synthetic(rng)
    table = new_frame_global_table(F - 1, V)
    for f in range(F):
        s = compute_frame_global_scores(embeds[f])
        for k in table:
            table[k][f] = s[k]
    is_coord = np.array([bool(COORD_RE.search(t)) for t in questions])
    ref = rng.random((F, L, V)).astype(np.float32)
    ref /= ref.sum(-1, keepdims=True)

    res = compute_lg_probe(p, q, fidx, table, is_coord, ref_attention=ref, ref_slots=fidx, chunk_size=16)
    assert list(res['l_star']) == variant_names(True)
    for name, ls in res['l_star'].items():
        assert ls.shape == (N,) and ls.min() >= 0 and ls.max() < L
        assert res['histograms'][name]['count'] == N
    # chunking must not change anything
    res_big = compute_lg_probe(p, q, fidx, table, is_coord, ref_attention=ref, ref_slots=fidx, chunk_size=1024)
    for name in res['l_star']:
        np.testing.assert_array_equal(res['l_star'][name], res_big['l_star'][name])
    for c in res['curves']:
        np.testing.assert_allclose(res['curves'][c], res_big['curves'][c], rtol=1e-5, atol=1e-6)
    # Layer 17 carries the sink mass -> every Global curve peaks there, and Dual picks it.
    for g in ('g1_norm', 'g1_outlier'):
        assert (np.argmax(res['curves'][g], axis=1) == 17).all()
    assert (res['l_star']['kl_pq_x_g1_norm'] == 17).all()
    assert (res['l_star']['js_pq_x_g1_outlier'] == 17).all()
    # no ref -> only KL/JS(P||Q) variants
    res_nr = compute_lg_probe(p, q, fidx, table, is_coord, chunk_size=32)
    assert list(res_nr['l_star']) == variant_names(False) and not res_nr['has_ref']


def test_compute_lg_probe_validates_inputs():
    rng = np.random.default_rng(1)
    fidx, embeds, p, q, questions = _synthetic(rng)
    table = new_frame_global_table(F - 1, V)
    is_coord = np.zeros(N, dtype=bool)
    with pytest.raises(ValueError):
        compute_lg_probe(p, q[:, :23], fidx, table, is_coord)
    with pytest.raises(ValueError):
        compute_lg_probe(p, q, fidx + 99, table, is_coord)
    bad = p.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        compute_lg_probe(bad, q, fidx, table, is_coord)
    with pytest.raises(ValueError):
        compute_lg_probe(p, q, fidx, table, is_coord, chunk_size=0)


def test_run_lg_probe_wrapper_with_fake_artifacts(tmp_path, monkeypatch, capsys):
    """Full run_lg_probe path: fake reader/cache/prior loaders, real compute + writers."""
    import internvl_analysis.cache as acache
    import internvl_analysis.runtime as aruntime
    import internvl_bias_swap.runtime as bruntime
    import internvl_topk_benchmark.data as tdata
    import internvl_benchmark.cache as bcache

    rng = np.random.default_rng(21)
    fidx, embeds, p, q, questions = _synthetic(rng)
    # reader.samples carries frame ids + questions; ids 0..F-1 in cache of F frames (6 cams x 256 tokens)
    samples = [dict(feature_index=int(f), question=t, row_index=i, eval_id=i) for i, (f, t) in enumerate(zip(fidx, questions))]
    cache_frames = np.zeros((F, 6, 256, D), dtype=np.float16)
    cache_frames[:] = embeds.reshape(F, 6, 256, D).astype(np.float16)

    class FakeReader:
        array = p
        metadata = dict(measurement=dict(model=dict(base='base-id'), cache='cache-id', prepared='prep-id'))

    FakeReader.samples = samples
    prior_path = tmp_path / 'prior_q.npy'
    full_q = np.empty((N, L, V), dtype=np.float16)
    full_q[:] = q.astype(np.float16)
    np.save(prior_path, full_q)

    class FakeCache:
        def __init__(self, receipt):
            pass

        def __getitem__(self, i):
            return cache_frames[i]

    monkeypatch.setattr(tdata, 'find_export', lambda path='': tmp_path)
    monkeypatch.setattr(tdata, 'open_export', lambda path: FakeReader)
    monkeypatch.setattr(aruntime, 'find_cache', lambda path='': tmp_path)
    monkeypatch.setattr(acache, 'validate_analysis_cache', lambda d, model_identity: dict(manifest=dict(shape=[F, 6, 256, D])))
    monkeypatch.setattr(acache, 'cache_identity', lambda receipt: 'cache-id')
    monkeypatch.setattr(bcache, 'CacheReader', FakeCache)
    monkeypatch.setattr(
        bruntime,
        'find_priortr_prior_q',
        lambda path='': (prior_path, dict(metadata=dict(measurement=dict(prior_anchor='img_end+1_newline', prepared='prep-id', cache='cache-id')))),
    )

    import internvl_lg_probe.runtime as rt

    monkeypatch.setattr(rt, 'VISUAL', V)
    out = tmp_path / 'out'
    ref_dir = tmp_path / 'ref'
    ref_dir.mkdir()
    ref = rng.random((F, L, V)).astype(np.float32)
    ref /= ref.sum(-1, keepdims=True)
    np.save(ref_dir / 'ref_attention.npy', ref)

    ret = run_lg_probe(out, ref_attention_input=str(ref_dir), chunk_size=25, verbose=True)
    text = capsys.readouterr().out
    assert '24-LAYER MEAN CURVES' in text and 'Pure Local KL(P||Q)' in text
    assert 'Dual JS(P||P_ref) x G2 (g2_pca)' in text and text.count('<-- mode') == len(variant_names(True))

    summary = json.loads((out / 'lg_probe_summary.json').read_text(encoding='utf-8'))
    assert summary['schema'] == 'internvl-lg-probe-v1'
    assert summary['count'] == N and summary['unique_frames'] == F
    assert summary['count_with_coords'] == sum(1 for t in questions if COORD_RE.search(t))
    assert summary['has_ref'] is True
    assert set(summary['histograms']) == set(variant_names(True))
    h = summary['histograms']['kl_pq_x_g1_norm']
    assert h['count'] == N and len(h['layers']) == 24
    assert sum(r['all'] for r in h['layers'].values()) == N
    assert h['layers']['17']['all'] == N

    with (out / 'lg_probe_curves.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 24 and rows[0]['layer'] == '0'
    assert 'mean_kl_pq' in rows[0] and 'hist_all_kl_pq_x_g2_pca' in rows[0] and 'mean_fused:kl_pq_x_g1_norm' in rows[0]
    assert sum(int(r['hist_all_local_kl_pq']) for r in rows) == N
    assert ret['summary_path'].endswith('lg_probe_summary.json')


def test_run_lg_probe_rejects_mismatched_cache_identity(tmp_path, monkeypatch):
    import internvl_analysis.cache as acache
    import internvl_analysis.runtime as aruntime
    import internvl_topk_benchmark.data as tdata

    class FakeReader:
        array = np.zeros((2, L, V), dtype=np.float32)
        metadata = dict(measurement=dict(model=dict(base='b'), cache='expected', prepared='p'))
        samples = []

    monkeypatch.setattr(tdata, 'find_export', lambda path='': tmp_path)
    monkeypatch.setattr(tdata, 'open_export', lambda path: FakeReader)
    monkeypatch.setattr(aruntime, 'find_cache', lambda path='': tmp_path)
    monkeypatch.setattr(acache, 'validate_analysis_cache', lambda d, model_identity: dict(manifest=dict(shape=[1, 6, 256, 4])))
    monkeypatch.setattr(acache, 'cache_identity', lambda receipt: 'other')
    with pytest.raises(ValueError, match='Cache identity'):
        run_lg_probe(tmp_path / 'o', verbose=False)


# ----- package isolation & notebook ----------------------------------------

def test_package_is_cpu_only_no_torch_import():
    import subprocess
    import sys

    code = (
        f'import sys; sys.path.insert(0, {str(REPO)!r}); sys.modules["torch"]=None; sys.modules["transformers"]=None\n'
        'import internvl_lg_probe, internvl_lg_probe.runtime\n'
        'from internvl_analysis.cache import cache_identity, validate_analysis_cache\n'
        'from internvl_analysis.runtime import find_cache\n'
        'from internvl_benchmark.cache import CacheReader\n'
        'from internvl_bias_swap.runtime import find_priortr_prior_q\n'
        'from internvl_topk_benchmark.data import find_export, open_export\n'
        'print("ok")\n'
    )
    done = subprocess.run([sys.executable, '-I', '-c', code], cwd=REPO, capture_output=True, text=True)
    assert done.returncode == 0 and 'ok' in done.stdout, done.stderr


def test_notebook_valid_and_wired():
    nb = json.loads((REPO / 'notebooks/kaggle_internvl_lg_layer_probe.ipynb').read_text(encoding='utf-8'))
    assert nb['nbformat'] == 4
    cells = nb['cells']
    assert [c['cell_type'] for c in cells] == ['markdown', 'code', 'code', 'code']  # 4 light CPU cells
    sources = [''.join(c['source']) for c in cells]
    for c, src in zip(cells, sources):
        if c['cell_type'] == 'code':
            ast.parse(src)
            assert c['outputs'] == [] and c['execution_count'] is None
    joined = '\n'.join(sources)
    assert 'G1' in sources[0] and 'G2' in sources[0]
    assert "internvl2-5-2b-benchmark" in sources[1] and 'sys.path' in sources[1]
    assert 'requirements.txt' not in sources[1] and 'constraints' not in sources[1]  # no heavy install / torch pinning
    assert "PRIORTR_EXPORT_INPUT = '/kaggle/input/datasets/huynguyn12123/prior-s/prior_q.npy'" in sources[2]
    assert "PROJECTED_CACHE_INPUT = '/kaggle/input/datasets/huynguyn12123/cache-internvl'" in sources[2]
    assert "PROMPT_ATTENTION_INPUT = ''" in sources[2] and "REF_ATTENTION_INPUT = ''" in sources[2]
    assert 'run_lg_probe(' in sources[3] and "REPORT['csv_path']" in sources[3] and 'FileLink' in sources[3]
    imported = set()
    for src in sources[1:]:
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                imported.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add((node.module or '').split('.')[0])
    assert not imported & {'torch', 'transformers', 'torchvision', 'peft'}
    assert 'CUDA_VISIBLE_DEVICES' not in joined
    for kw in ('priortr_export_input', 'attention_input', 'projected_cache_input', 'ref_attention_input'):
        assert kw in sources[3]
