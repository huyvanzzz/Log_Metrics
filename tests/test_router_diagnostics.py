"""Unit tests for Router Diagnostic Experiments 1-5 and the generated Kaggle notebook."""
import json
from pathlib import Path
import numpy as np
import pytest

from internvl_router_diagnostics import K_VALUES, PERTURBATIONS, RESIDUAL_VARIANTS
from internvl_router_diagnostics.analysis import (
    degradation_np,
    fit_mean_baselines,
    monotonicity_analysis,
    normalize_template,
    predict_mean_baselines,
    variance_decomposition,
)
from internvl_router_diagnostics.stability import (
    TOKENS,
    perturb_topk,
    select_stability_subset,
    summarize_stability,
    topk_sorted,
)

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / 'notebooks' / 'kaggle_router_layer17_diagnostics.ipynb'


def test_exp1_monotonicity_exact():
    # Row 0: strictly decreasing degradation (0 violations), 1 negative delta-NLL
    # Row 1: 2 violations (idx 0->1 and idx 3->4), 0 negative delta-NLL
    # Row 2: constant curve (0 violations, NaN Spearman)
    delta = np.array([
        [0.50, 0.40, 0.30, 0.20, 0.10, 0.05, -0.02],
        [0.10, 0.30, 0.20, 0.15, 0.25, 0.05, 0.01],
        [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00],
    ], dtype=np.float64)
    res = monotonicity_analysis(delta)
    s = res['summary']
    assert s['count'] == 3
    # 2 violations out of 3 * 6 = 18 adjacent pairs
    assert s['monotonic_violation_rate'] == pytest.approx(2.0 / 18.0)
    assert s['non_monotonic_sample_rate'] == pytest.approx(1.0 / 3.0)
    assert s['violation_magnitude_conditional'] > 0
    assert s['spearman_constant_curve_rate'] == pytest.approx(1.0 / 3.0)
    assert np.isfinite(s['spearman_mean']) and s['spearman_mean'] < 0
    assert s['negative_delta_nll_rate'] == pytest.approx(1.0 / 21.0)
    assert s['negative_delta_nll_sample_rate'] == pytest.approx(1.0 / 3.0)


def test_exp2_law_of_total_variance():
    rng = np.random.default_rng(7)
    y = rng.uniform(0.0, 0.5, size=(200, len(K_VALUES)))
    groups = rng.integers(0, 12, size=200)
    res = variance_decomposition(y, groups)
    for row in res['per_k']:
        assert row['between_var'] + row['within_var'] == pytest.approx(row['total_var'], rel=1e-12, abs=1e-12)
        assert row['between_share'] + row['within_share'] == pytest.approx(1.0, rel=1e-12, abs=1e-12)


def test_exp3_mean_baselines_and_fallback():
    train_d = np.array([
        [0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01],
        [0.2, 0.1, 0.1, 0.1, 0.05, 0.02, 0.01],
        [0.8, 0.7, 0.6, 0.5, 0.40, 0.30, 0.20],
    ])
    train_tasks = ['perception', 'perception', 'planning']
    train_tpls = ['tpl_a', 'tpl_b', 'tpl_c']
    base = fit_mean_baselines(train_d, train_tasks, train_tpls)
    preds = predict_mean_baselines(
        base,
        ['perception', 'perception', 'unseen_task'],
        ['tpl_a', 'unseen_tpl', 'unseen_tpl_2'],
    )
    np.testing.assert_allclose(preds['template_mean'][0], train_d[0])
    # unseen template with seen task falls back to task mean
    np.testing.assert_allclose(preds['template_mean'][1], train_d[:2].mean(axis=0))
    # unseen task + unseen template falls back to global mean
    np.testing.assert_allclose(preds['template_mean'][2], train_d.mean(axis=0))
    assert preds['unseen_templates'] == 2
    assert preds['unseen_tasks'] == 1


def test_exp4_perturbation_and_summary():
    assert [v[0] for v in PERTURBATIONS] == ['V0', 'V1', 'V2', 'V3']
    rng = np.random.default_rng(123)
    scores = rng.normal(size=TOKENS).astype(np.float32)
    for k in K_VALUES:
        v0 = topk_sorted(scores, k)
        assert len(v0) == k and np.all(np.diff(v0) > 0)
        for vname, frac in PERTURBATIONS:
            sel = perturb_topk(scores, k, frac, np.random.default_rng(99))
            assert len(sel) == k and np.all(np.diff(sel) > 0)
            diff_count = len(set(v0.tolist()) - set(sel.tolist()))
            expected = 0 if frac == 0.0 else max(1, int(round(frac * k)))
            assert diff_count == expected

    templates = [f'tpl_{i % 10}' for i in range(60)]
    subset = select_stability_subset(templates, n=25, seed=42)
    assert len(subset) == 25 and np.all(np.diff(subset) > 0)
    full_delta = rng.uniform(-0.02, 0.3, size=(60, len(K_VALUES)))
    nll_ref = rng.uniform(0.2, 1.0, size=25)
    nll_vars = nll_ref[:, None, None] + rng.uniform(0.0, 0.2, size=(25, len(PERTURBATIONS), len(K_VALUES)))
    summary = summarize_stability(nll_ref, nll_vars, subset, full_delta, templates)
    assert len(summary['per_k']) == len(K_VALUES)
    assert len(summary['per_variant']) == len(K_VALUES) * 3
    assert summary['summary']['repeats_per_variant'] == 1


def test_exp5_config_and_notebook_valid():
    assert RESIDUAL_VARIANTS == ('R0', 'R1', 'R2')
    assert normalize_template('What is <c1,CAM_FRONT,100,200>?') == 'what is <object>?'
    assert NB_PATH.is_file()
    nb = json.loads(NB_PATH.read_text(encoding='utf8'))
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code_cells) >= 8
    for cell in code_cells:
        compile(''.join(cell['source']), cell['id'], 'exec')
    setup_src = ''.join(code_cells[0]['source'])
    assert 'internvl_router_diagnostics' in setup_src
    assert 'internvl_router_crb' in setup_src


def test_find_target_npy_alpha07(tmp_path):
    from internvl_router_diagnostics.stability import find_target_npy
    ds = tmp_path / 'alpha07-router-cache-layer17' / 'target_last_layer17'
    ds.mkdir(parents=True)
    tfile = ds / 'targets.npy'
    np.save(tfile, np.zeros((2, TOKENS), dtype=np.float32))
    policy = dict(subset_id='sub1', target_schema='internvl-router-last-single-layer-v1', targets_sha256='abc')
    (ds / 'manifest.json').write_text(json.dumps(dict(
        policy=dict(layers=[17], subset_id='sub1', schema='internvl-router-last-single-layer-v1'),
        targets_sha256='abc',
    )), encoding='utf-8')
    assert find_target_npy('', policy=policy, root=tmp_path) == tfile
    assert find_target_npy(str(tmp_path / 'alpha07-router-cache-layer17'), policy=policy, root=tmp_path) == tfile

