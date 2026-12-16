import ast
import json
from pathlib import Path
import numpy as np
import pytest
from internvl_benchmark.store import atomic_json, digest, identity, read_json
from internvl_router import selection
from internvl_router.bench_worker import configuration_plan
from internvl_router.benchmark import execute_benchmark
from internvl_router.config import K_VALUES
from internvl_router_reg import reporting, state
from internvl_router.training import DeviceData
from internvl_router_reg import runtime
from internvl_router_reg.config import LOSSES, OUTPUTS, SCHEMA, variant
from internvl_router_reg.train_worker import train_and_evaluate, train_loss
from test_router_prepare_reporting import FakeCache, Reader, build_run, fake_generate, fake_scorer
from test_router_training import RECIPE, tiny_dataset

N_TEST = 6
TARGET = 64.0


def reg_run(root, base, target=TARGET, *, pools=(2,), alpha=0.0):
    """What internvl_router_reg.runtime.prepare writes beside the base run (built by hand: prepare needs the real inputs)."""
    run = dict(schema=SCHEMA, policy=dict(recipe=base['policy']['recipe'], target_mean_k=target, losses=list(LOSSES), outputs=OUTPUTS,
                                          bench_batch=base['policy']['bench_batch'], test_count=base['policy']['test_count'], cells=64,
                                          pool=2, pools=list(pools), weight_alpha=alpha, pool_selection='lowest val_wmse'),
               base_fingerprint=base['fingerprint'], execution={},
               identities=dict(dataset='d', train={variant(l, p): 'fp-' + variant(l, p) for l in LOSSES for p in pools},
                               benchmark={l: 'bench-' + l for l in LOSSES}),
               files=dict(base['files']))
    run['fingerprint'] = identity(run)
    atomic_json(root / 'reg_run.json', run)
    return run


def trained_root(tmp_path, *, alpha=0.0):
    dataset = tiny_dataset(tmp_path)
    base = build_run(tmp_path, N_TEST)
    run = reg_run(tmp_path, base, alpha=alpha)
    for loss in LOSSES:
        train_loss(tmp_path, run, loss, dataset, 'cpu', lambda **kw: None, lambda: None)
    return run


def single_run(loss, *, epochs=2, target=TARGET, alpha=0.0):
    return dict(policy=dict(recipe=dict(RECIPE, epochs=epochs, batch_size=8), target_mean_k=target, weight_alpha=alpha),
                identities=dict(train={variant(loss, 2): 'fp-' + loss}))


def train_pool2(root, run, loss, dataset, update=lambda **kw: None):
    data = DeviceData(dataset, root / 'prepared' / 'pooled.npy', 'cpu')
    return train_and_evaluate(root, run, loss, 2, dataset, data, 'cpu', update, lambda: None)


# ---- worker body ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('loss', LOSSES)
def test_worker_body_trains_evaluates_and_calibrates_official_classes(tmp_path, loss):
    dataset = tiny_dataset(tmp_path)
    run = single_run(loss)
    events = []
    result = train_pool2(tmp_path, run, loss, dataset, lambda **kw: events.append(kw))
    folder = tmp_path / 'train' / variant(loss, 2)
    assert result['complete'] and result['offline']
    offline = json.loads((folder / 'offline.json').read_text())
    assert offline['best']['epoch'] in (1, 2) and offline['val']['rows'] == 6 and offline['test']['rows'] == 6
    assert set(offline['sweep']) == {'val', 'test'} == set(offline['oracle_sweep']) and len(offline['sweep']['val']) == 40
    assert offline['best']['mse'] == min(r['val_mse'] for r in offline['history'])     # alpha 0: weighted == plain
    assert offline['val']['wmse'] == offline['val']['mse'] and offline['val']['wloss'] == offline['val']['loss']
    assert offline['pool'] == 2 and offline['cells'] == 64 and offline['weight_alpha'] == 0.0 and offline['micro_batch'] == 8
    classes, logits = np.load(folder / 'official_classes.npy'), np.load(folder / 'official_logits.npy')
    assert classes.shape == (6,) and logits.shape == (6, 7) and classes.dtype == np.int8 and ((0 <= classes) & (classes <= 6)).all()
    calibration = json.loads((folder / 'lambda.json').read_text())
    assert calibration['mean_k'] == float(np.asarray(K_VALUES)[classes].mean()) and calibration['target_mean_k'] == TARGET
    assert calibration['histogram'] == np.bincount(classes, minlength=7).tolist() == offline['official']['histogram']
    assert calibration['lam'] > 0 and isinstance(calibration['reached'], bool) and calibration['rows'] == 6
    assert any(e.get('stage') == 'offline_eval' for e in events) and any('parameters' in e for e in events)
    for name in ('val', 'test'):
        saved = np.load(folder / f'offline_{name}.npz')
        assert saved['logits'].shape == (6, 7) and saved['d_hat'].min() >= 0 and saved['d_hat'].max() <= 1 and len(saved['rows']) == 6
    again = train_pool2(tmp_path, run, loss, dataset)
    assert again['complete']                                               # idempotent: a stored result is returned


def test_official_lambda_follows_the_target_mean_k(tmp_path):
    dataset = tiny_dataset(tmp_path)
    train_pool2(tmp_path, single_run('mse', epochs=1, target=8), 'mse', dataset)
    calibration = json.loads((tmp_path / 'train' / 'mse_pool2' / 'lambda.json').read_text())
    assert calibration['mean_k'] == 8.0 and calibration['reached'] and calibration['target_mean_k'] == 8   # a large lambda prunes to K=8
    assert np.load(tmp_path / 'train' / 'mse_pool2' / 'official_classes.npy').tolist() == [0] * 6


# ---- run identity -----------------------------------------------------------------------------------------------------------

def test_read_reg_run_checks_schema_fingerprint_files_and_the_base_run(tmp_path):
    tiny_dataset(tmp_path)
    base = build_run(tmp_path, N_TEST)
    run = reg_run(tmp_path, base)
    assert state.read_reg_run(tmp_path)['fingerprint'] == run['fingerprint'] == state.read_reg_run(tmp_path / 'reg_run.json')['fingerprint']
    with (tmp_path / 'inputs.jsonl').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='checksum'):
        state.read_reg_run(tmp_path)
    base = build_run(tmp_path, N_TEST)                                        # rewrites inputs.jsonl and run.json
    reg_run(tmp_path, base)
    atomic_json(tmp_path / 'reg_run.json', dict(read_json(tmp_path / 'reg_run.json'), policy=dict(target_mean_k=1)))
    with pytest.raises(ValueError, match='identity'):
        state.read_reg_run(tmp_path)
    run = reg_run(tmp_path, base)
    atomic_json(tmp_path / 'reg_run.json', dict(run, schema='other'))
    with pytest.raises(ValueError, match='regression'):
        state.read_reg_run(tmp_path)
    reg_run(tmp_path, base)
    other = dict(read_json(tmp_path / 'run.json'))
    other['policy'] = dict(other['policy'], bench_batch=other['policy']['bench_batch'] + 1)
    other['fingerprint'] = identity({k: v for k, v in other.items() if k != 'fingerprint'})
    atomic_json(tmp_path / 'run.json', other)
    with pytest.raises(ValueError, match='base run changed'):
        state.read_reg_run(tmp_path)


def test_execution_identity_covers_every_regression_source_and_the_base_sources():
    identity_ = state.execution_identity('train')
    package = Path(state.__file__).parent
    for file in package.glob('*.py'):
        assert identity_['sources'][f'internvl_router_reg/{file.name}'] == digest(file)
    assert any(name.startswith('internvl_router/') for name in identity_['sources']) and 'versions' in identity_
    assert state.execution_identity('benchmark') == state.execution_identity('benchmark')


# ---- reporting (fake generator and scorer) ----------------------------------------------------------------------------------

def test_reports_with_flops_columns_are_written_for_both_regressors(tmp_path):
    pytest.importorskip('matplotlib')
    run = trained_root(tmp_path)
    run = state.read_reg_run(tmp_path)
    assert all(reporting.train_complete(tmp_path, run, l) for l in LOSSES)
    rows = reporting.offline_report(tmp_path)
    assert len(rows) == 4 and {r['split'] for r in rows} == {'val', 'test'} and {r['loss'] for r in rows} == set(LOSSES)
    for r in rows:
        assert {'mse', 'mean_k', 'gain_vs_fixed_pct', 'lam', 'total_tflops', 'ratio_to_base', 'router_mflops'} <= set(r)
    for name in ('offline_summary.json', 'offline_summary.csv', 'curves.png', 'pareto.png'):
        assert (tmp_path / 'report' / name).stat().st_size > 0
    assert not (tmp_path / 'report' / 'confusion.png').exists()
    winners = runtime.write_winners(tmp_path, run)
    assert {l: w['pool'] for l, w in winners.items()} == {l: 2 for l in LOSSES}
    classes = {l: np.load(tmp_path / 'train' / variant(l, 2) / 'official_classes.npy') for l in LOSSES}
    selection.build_selection(tmp_path, Reader(N_TEST), classes, loss_names=LOSSES, fingerprint=run['fingerprint'], expected_count=N_TEST)
    for loss in LOSSES:
        rows_, order, ks, plan = configuration_plan(tmp_path, run, loss)
        assert (np.asarray(ks) == np.asarray(K_VALUES)[classes[loss]]).all()
        execute_benchmark(tmp_path, run, loss, rows_, None, None, FakeCache(), plan, order, ks, generate_fn=fake_generate, attempt='a1')
    results = reporting.score_benchmark(tmp_path, scorer=fake_scorer)
    assert [r['configuration'] for r in results] == list(LOSSES)
    for r, loss in zip(results, LOSSES):
        calibration = read_json(tmp_path / 'train' / variant(loss, 2) / 'lambda.json')
        assert r['variant'] == variant(loss, 2) and r['pool'] == 2
        assert r['mean_k'] == float(np.mean(np.asarray(K_VALUES)[classes[loss]])) == calibration['mean_k'] and r['questions'] == N_TEST
        assert r['lam'] == calibration['lam'] and r['target_mean_k'] == TARGET
        # the FLOPs are flat, directly displayable numbers (the old notebook hid its dict column)
        for key in ('total_tflops', 'llm_tflops', 'router_mflops', 'ratio_to_base', 'base_llm_tflops'):
            assert isinstance(r[key], float) and r[key] > 0, key
        assert r['total_tflops'] == pytest.approx(r['llm_tflops'] + r['router_mflops'] / 1e6)
        assert 0 < r['ratio_to_base'] < 1.2 and r['BLEU-1'] == float(N_TEST) and r['generated_tokens'] == 3 * N_TEST
        assert sum(r['k_histogram'].values()) == N_TEST
        shown = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        assert {'total_tflops', 'ratio_to_base', 'mean_k', 'CIDEr'} <= set(shown)
    scores = read_json(tmp_path / 'report' / 'benchmark_scores.json')
    assert set(scores['by_k']) == set(LOSSES)
    header = (tmp_path / 'report' / 'benchmark_summary.csv').read_text().splitlines()[0].split(',')
    assert {'configuration', 'mean_k', 'total_tflops', 'ratio_to_base', 'CIDEr'} <= set(header)
    reporting.score_benchmark(tmp_path, scorer=lambda *a, **k: (_ for _ in ()).throw(AssertionError('rescored')))     # metrics are cached
    reporting.figures_benchmark(tmp_path)
    assert (tmp_path / 'report' / 'k_histogram.png').stat().st_size > 0
    baseline = tmp_path / 'baseline.json'
    baseline.write_text(json.dumps(dict(results=[dict(configuration='top_k_64', **{'BLEU-1': .5})])))
    table = reporting.attach_baselines(tmp_path, baseline)
    assert [r['source'] for r in table] == ['baseline'] + ['router'] * 2


def test_offline_report_requires_both_trainings(tmp_path):
    tiny_dataset(tmp_path)
    reg_run(tmp_path, build_run(tmp_path, N_TEST))
    with pytest.raises(ValueError, match='incomplete'):
        reporting.offline_summary(tmp_path)


# ---- notebook ---------------------------------------------------------------------------------------------------------------

def code_cells(notebook):
    return [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']


def test_notebook_is_reproducible_single_and_output_free():
    from scripts.build_internvl_router_reg_notebook import make_notebook
    notebook = make_notebook()
    assert json.loads(Path('notebooks/kaggle_internvl_router_reg.ipynb').read_text(encoding='utf-8')) == notebook
    assert notebook['nbformat'] == 4 and notebook['nbformat_minor'] == 5 and notebook['cells'][0]['cell_type'] == 'markdown'
    cells = code_cells(notebook)
    assert len(cells) == 9
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))
            assert cell['execution_count'] is None and cell['outputs'] == []
    code = '\n'.join(cells)
    for token in ('TARGET_MEAN_K = 64', 'target_mean_k=TARGET_MEAN_K', 'from internvl_router_reg.runtime import prepare', 'launch_train', 'wait_train',
                  'finalize_train', 'offline_report', 'launch_benchmark', 'wait_benchmark', 'benchmark_report', 'make_bundle(OUTPUT)',
                  'PROJECTED_CACHE_INPUT', 'PROMPT_ATTENTION_INPUT', 'ROUTER_NLL', 'TAU = 0.95', 'BENCH_BATCH = 8',
                  'EPOCHS, TRAIN_BATCH, LR, WEIGHT_DECAY, GAMMA, SEED = 5, 64, 1e-4, 0.05, 0.9, 42', 'ACCEPT_CACHE_DIFFERENCE = True',
                  'accept_cache_difference=ACCEPT_CACHE_DIFFERENCE', 'test_cache_input=TEST_CACHE_INPUT', 'internvl_router_reg_outputs'):
        assert token in code, token
    assert 'internvl_router.runtime' not in code and 'confusion' not in code            # nothing of the classification controller
    intro = ''.join(notebook['cells'][0]['source'])
    assert 'layer-17' in intro and 'index 17' in intro and 'layer-17' in code.lower().replace('layer 17', 'layer-17')
    names = code.lower().replace('internvl_sum24', '').replace('internvl-sum24-processes', '')
    assert 'sum24' not in names and 'Sum24' not in intro      # only the benchmark-tool package and the shared process registry keep the name
    assert 'make_bundle' in cells[-1] and 'make_bundle' not in '\n'.join(cells[:-1])
    assert code.count('PROJECTED_CACHE_INPUT =') == 1 and code.count('TEST_CACHE_INPUT =') == 1 and code.count('TARGET_MEAN_K =') == 1


def test_setup_patches_the_router_template_in_memory_only():
    from scripts.build_internvl_router_reg_notebook import setup
    text = setup()
    assert 'internvl_router_reg_outputs' in text and 'internvl_router_outputs' not in text
    assert "'internvl_router', 'internvl_router_reg')" in text and 'internvl_router_reg/requirements.txt' in text
    assert 'internvl_router/requirements.txt' not in text and 'openjdk' in text
    from scripts.build_internvl_router_notebook import setup as router_setup
    original = router_setup()
    assert 'internvl_router_outputs' in original and 'internvl_router_reg' not in original      # the router builder is untouched
