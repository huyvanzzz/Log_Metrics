"""Numerical invariants for supervision transforms, discrete budgets and packaged notebook."""
import ast
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import isotonic_regression

from internvl_router_supervision.targets import K, allocate, oracle, isotonic, degradation, fit_stats, targets
from internvl_router_supervision.quality import score, build_quality, validate_quality

ROOT = Path(__file__).resolve().parents[1]


def test_pava_matches_scipy_and_keeps_valid_curves():
    y = np.random.default_rng(7).uniform(size=(50,7))
    expected = np.array([isotonic_regression(row,increasing=False).x for row in y])
    np.testing.assert_allclose(isotonic(y),expected)
    valid = np.sort(y,axis=1)[:,::-1]
    np.testing.assert_array_equal(isotonic(valid),valid)


def test_allocator_bound_brackets_exact_discrete_optimum():
    rng = np.random.default_rng(91)
    for budget in (8,16,32,64,512):
        for _ in range(3):
            cost = rng.normal(size=(3,7))
            chosen,report = allocate(cost,budget)
            optimum = min(sum(cost[i,j] for i,j in enumerate(labels))
                          for labels in itertools.product(range(7),repeat=3) if K[list(labels)].sum()<=3*budget)
            assert K[chosen].sum()<=3*budget
            assert report['dual_bound']<=optimum+1e-8
            assert report['objective']>=optimum-1e-8
            assert report['gap']>=-1e-8


def test_milp_is_exact_on_small_nonmonotonic_case():
    cost = np.random.default_rng(4).uniform(size=(4,7))
    chosen,report = oracle(cost,64,seconds=10)
    optimum = min(sum(cost[i,j] for i,j in enumerate(labels))
                  for labels in itertools.product(range(7),repeat=4) if K[list(labels)].sum()<=4*64)
    assert report['optimal']
    assert cost[np.arange(4),chosen].sum()==pytest.approx(optimum)


def test_stats_use_only_train_and_target_inverses():
    delta = np.random.default_rng(1).normal(size=(20,7))
    stats = fit_stats(delta,np.arange(10))
    changed = delta.copy()
    changed[10:] += 1e6
    other = fit_stats(changed,np.arange(10))
    for key in stats:
        np.testing.assert_array_equal(stats[key],other[key])
    y = targets(dict(method='T1b'),delta,stats)
    np.testing.assert_allclose(y*stats['std']+stats['mean'],delta,atol=1e-10)
    y = targets(dict(method='T1c'),delta,stats)
    np.testing.assert_allclose(np.sign(y)*np.expm1(np.abs(y))*stats['scale'],delta)
    assert np.isfinite(degradation(np.array([[-1e6,1e6]]))).all()


def test_utility_integral_preserves_allocation_and_soft_cost():
    delta = np.random.default_rng(2).normal(size=(12,7))
    stats = fit_stats(delta,np.arange(12))
    d = degradation(delta)
    u = targets(dict(method='T3a'),delta,stats)*stats['utility_scale']
    integrated = np.c_[np.cumsum((u*np.diff(K))[:,::-1],axis=1)[:,::-1],np.zeros(12)]
    np.testing.assert_allclose(integrated,d-d[:,-1:],atol=1e-10)
    spec = dict(method='T4c',mu=.0004,temperature=.01)
    q = targets(spec,delta,stats)
    recovered = -spec['temperature']*np.log(q)-spec['mu']*K
    np.testing.assert_allclose(recovered-recovered[:,:1],d-d[:,:1],atol=1e-9)


def test_quality_is_measured_and_alignment_checked(tmp_path):
    records = [dict(answer='yes'),dict(answer='no')]
    ids = np.array([0,1])
    files = {}
    for name in ['full',*map(str,K)]:
        values = [dict(eval_id=i,sample_id=str(i),reference=r['answer'],
                       prediction=r['answer'] if name=='full' else 'no') for i,r in enumerate(records)]
        path = tmp_path/f'{name}.jsonl'
        path.write_text('\n'.join(json.dumps(r) for r in values),encoding='utf8')
        files[name]=path
    output = tmp_path/'quality.npz'
    build_quality(output,records,ids,files,'exact','test-sha')
    validate_quality(output,2,'test-sha')
    with np.load(output) as f:
        np.testing.assert_array_equal(f['full_correct'],[True,True])
        assert f['correct'][0].sum()==0 and f['correct'][1].sum()==7
    with pytest.raises(ValueError,match='another NLL'):
        validate_quality(output,2,'wrong')
    assert score('YES!','yes','exact')==1
    assert score('red car','red bus','rouge_l_f1')==.5


def test_notebook_compiles_and_contains_grid_and_isolated_workers():
    nb=json.loads((ROOT/'notebooks/kaggle_router_layer17_supervision.ipynb').read_text(encoding='utf8'))
    for cell in nb['cells']:
        if cell['cell_type']=='code':
            compile(''.join(cell['source']),cell['id'],'exec')
            assert cell['outputs']==[]
    text='\n'.join(''.join(c['source']) for c in nb['cells'])
    for name in ('T0','T1a','T1b','T1c','T2a','T2b','T2c','T3a','T3b','T3c','T4a','T4b','T4c','T4d','T5a','T5b','T5c','T5d'):
        assert name in text
    assert "PRESET = 'full'" in text
    assert 'STAGES = (1, 2)' in text and 'SEEDS = (42,)' in text
    assert 'GPU_COUNT = 2' in text and 'torch.cuda.device_count() < 2' in text
    assert 'quality_cohort' in text and 'full_correct_cohort' in text
    runner=(ROOT/'internvl_router_supervision/runner.py').read_text()
    assert 'CUDA_VISIBLE_DEVICES=str(gpu)' in runner
    # Check full plan without importing CUDA/PyTorch.
    plan=next(''.join(c['source']) for c in nb['cells'] if 'def specifications(' in ''.join(c['source']))
    node=ast.parse(plan).body[0]
    ns={'QUALITY_INPUT':''}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'plan','exec'),ns)
    specs=ns['specifications']('full')
    assert sum(s['stage']==1 for s in specs)==9
    assert sum(s['stage']==2 for s in specs)==33
    assert {s['method'] for s in specs}>={'T1c','T2c','T3b','T4b','T4d','T5d'}
    add=next(n for n in ast.parse(plan).body if isinstance(n,ast.FunctionDef) and n.name=='add_jobs')
    ns.update(config={},SEEDS=(42,),hashlib=hashlib,json=json,jobs=[])
    exec(compile(ast.Module(body=[add],type_ignores=[]),'jobs','exec'),ns)
    for spec in specs:
        if spec['stage'] in (1,2):
            ns['add_jobs'](spec)
    jobs=ns['jobs']
    assert len(jobs)==43
    assert sum(j['mode']=='E0' for j in jobs)==1
    assert [(j['spec']['method'],j['mode']) for j in jobs[:2]]==[('T0','E0'),('T0','E1')]
    assert all(j['mode']=='E1' for j in jobs[2:])
