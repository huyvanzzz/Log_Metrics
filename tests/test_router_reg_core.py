import json
import math
import numpy as np
import pytest
import torch
from internvl_router import checkpoint as store
from internvl_router.config import K_VALUES
from internvl_router.labels import degradation
from internvl_router.training import seed_everything
from internvl_router_reg import config, losses, metrics, policy
from internvl_router_reg.model import CurveRouter
from internvl_router_reg.training import train

SMALL = dict(d_in=24, d_model=16, heads=4, ffn=32, layers=2, bottleneck=8, dropout=0.1)
RECIPE = dict(epochs=3, batch_size=8, lr=3e-3, weight_decay=0.0, gamma=.9, clip=1.0, seed=42, precision='fp32', tf32=False)
CELLS, N = 4, 48


# ---- losses -----------------------------------------------------------------------------------------------------------------

def test_losses_match_hand_calculation():
    logits = torch.tensor([[0.0, 2.0], [-1.0, 0.5]])
    d = torch.tensor([[0.25, 0.9], [0.0, 0.5]])
    p = 1 / (1 + np.exp(-logits.numpy().astype(np.float64)))
    expected_bce = float((-(d.numpy() * np.log(p) + (1 - d.numpy()) * np.log(1 - p))).mean())
    assert float(losses.soft_bce(logits, d)) == pytest.approx(expected_bce, rel=1e-6)
    assert float(losses.mse(logits, d)) == pytest.approx(float(((p - d.numpy()) ** 2).mean()), rel=1e-6)
    assert losses.loss_fn('soft_bce') is losses.soft_bce and losses.loss_fn('mse') is losses.mse
    with pytest.raises(ValueError):
        losses.loss_fn('corn')


@pytest.mark.parametrize('name', ['soft_bce', 'mse'])
def test_gradients_are_finite_at_zero_and_one_targets(name):
    logits = torch.tensor([[-30.0, 0.0, 30.0]], requires_grad=True)
    for target in (0.0, 1.0):
        logits.grad = None
        losses.loss_fn(name)(logits, torch.full((1, 3), target)).backward()
        assert torch.isfinite(logits.grad).all()


def test_predict_numpy_is_a_stable_sigmoid():
    out = losses.predict_numpy(np.array([-1000.0, 0.0, 1000.0], dtype=np.float32))
    assert out.dtype == np.float64 and out.tolist() == [0.0, 0.5, 1.0]


# ---- model ------------------------------------------------------------------------------------------------------------------

def test_curve_router_has_seven_outputs_and_ignores_padding():
    seed_everything(0)
    model = CurveRouter(cells=CELLS, max_question=5, arch=SMALL).eval()
    g = np.random.default_rng(0)
    visual = torch.from_numpy(g.normal(size=(3, 6, CELLS, 24)).astype(np.float32))
    question = torch.from_numpy(g.normal(size=(3, 3, 24)).astype(np.float32))
    mask = torch.ones(3, 3, dtype=torch.bool)
    with torch.no_grad():
        out = model(visual, question, mask)
        padded = torch.cat([question, torch.from_numpy(g.normal(size=(3, 2, 24)).astype(np.float32))], 1)
        out_padded = model(visual, padded, torch.cat([mask, torch.zeros(3, 2, dtype=torch.bool)], 1))
    assert out.shape == (3, 7) and config.OUTPUTS == 7
    assert torch.allclose(out, out_padded, atol=1e-5)


# ---- policy -----------------------------------------------------------------------------------------------------------------

def test_cost_matrix_is_increasing_in_k_and_depends_on_the_prompt():
    cost = policy.cost_matrix([1700, 1700, 1900])
    assert cost.shape == (3, 7) and (np.diff(cost, axis=1) > 0).all()
    assert np.array_equal(cost[0], cost[1]) and (cost[2] > cost[0]).all()


def test_choose_prefers_the_smaller_k_on_ties():
    cost = np.tile(np.arange(1, 8, dtype=float) * 0.1, (2, 1))
    flat = np.zeros((2, 7))
    assert policy.choose(flat, cost, 0.0).tolist() == [0, 0]            # all scores equal -> first (smallest K)
    d_hat = np.array([[.5, .5, .1, .1, .1, .1, .1], [.9, .9, .9, .9, .9, .9, .9]])
    assert policy.choose(d_hat, np.zeros((2, 7)), 0.0).tolist() == [2, 0]      # equal best scores -> smallest index among the best


def test_choose_trades_degradation_against_cost():
    cost = np.tile(np.linspace(.5, 2.0, 7), (1, 1))
    d_hat = np.array([[.5, .3, .2, .1, .05, .02, .0]])
    ks = [int(policy.choose(d_hat, cost, lam)[0]) for lam in (0.0, 0.05, 0.2, 5.0)]
    assert ks[0] == 6 and ks[-1] == 0 and ks == sorted(ks, reverse=True)


def fake_predictions(n=400, seed=0):
    g = np.random.default_rng(seed)
    prompt = g.integers(1600, 1900, n)
    delta = np.abs(g.normal(size=(n, 7))) * np.linspace(1.0, 0.05, 7)            # larger saving at larger K
    d_hat = degradation(delta) * g.uniform(.8, 1.2, (n, 7))
    return prompt, delta, np.clip(d_hat, 0, 1)


def test_mean_k_never_increases_with_lambda():
    prompt, _, d_hat = fake_predictions()
    cost = policy.cost_matrix(prompt)
    values = [policy.mean_k(policy.choose(d_hat, cost, lam)) for lam in config.SWEEP_LAMBDAS]
    assert all(a >= b for a, b in zip(values, values[1:])) and values[0] > values[-1]


def test_calibrate_lambda_reaches_the_target_when_it_is_reachable():
    prompt, _, d_hat = fake_predictions()
    cost = policy.cost_matrix(prompt)
    for target in (24, 64, 128):
        result = policy.calibrate_lambda(d_hat, cost, target)
        assert result['bracketed'] and result['reached'] and abs(result['mean_k'] - target) <= 1.0
        assert result['mean_k'] == policy.mean_k(result['classes']) and result['target'] == target
        assert np.array_equal(result['classes'], policy.choose(d_hat, cost, result['lam']))


def test_calibrate_lambda_returns_the_closest_point_when_the_target_is_unreachable():
    cost = policy.cost_matrix(np.full(50, 1700))
    always_small = np.tile(np.linspace(0, 0, 7), (50, 1))                       # no degradation anywhere: cheapest K always wins
    result = policy.calibrate_lambda(always_small, cost, 256)
    assert not result['bracketed'] and not result['reached'] and result['mean_k'] == 8.0
    only_largest_is_good = np.tile(np.array([1, 1, 1, 1, 1, 1, 0.0]), (50, 1))   # K=512 is the only budget without degradation
    result = policy.calibrate_lambda(only_largest_is_good, cost, 600)           # above the largest reachable mean K
    assert not result['bracketed'] and not result['reached'] and result['mean_k'] == 512.0
    result = policy.calibrate_lambda(only_largest_is_good, cost, 4)             # below the smallest reachable mean K
    assert not result['bracketed'] and not result['reached'] and result['mean_k'] == 8.0


def test_flops_summary_has_router_llm_and_ratio():
    prompt = np.full(10, 1700)
    full = policy.flops_summary(prompt, np.full(10, 512), np.full(10, 20), cells=64)
    small = policy.flops_summary(prompt, np.full(10, 8), np.full(10, 20), cells=64)
    assert full['llm'] > small['llm'] and small['router'] > 0 and full['total'] == pytest.approx(full['router'] + full['llm'])
    assert small['ratio_to_base'] < full['ratio_to_base'] < 1.0 and full['base_llm'] == small['base_llm']
    assert policy.flops_summary(prompt, np.full(10, 8), np.full(10, 20), cells=64, with_router=False)['router'] == 0.0


# ---- metrics ----------------------------------------------------------------------------------------------------------------

def test_curve_metrics_oracle_is_not_worse_than_the_router_and_fixed_curve_is_monotone():
    prompt, delta, d_hat = fake_predictions()
    q = np.full(len(prompt), 20)
    m = metrics.curve_metrics(d_hat, delta, prompt, q, cells=64, target_mean_k=64)
    assert m['rows'] == 400 and m['mse'] >= 0 and len(m['mse_per_k']) == 7 and len(m['r2_per_k']) == 7
    assert m['oracle']['deg_pct'] <= m['router']['deg_pct'] and sum(m['histogram']) == 400
    fixed = [m['fixed_k'][str(k)]['deg_pct'] for k in K_VALUES]
    assert fixed == sorted(fixed, reverse=True)
    assert m['router']['flops']['router'] > 0 and m['oracle']['flops']['router'] == 0.0
    perfect = metrics.curve_metrics(degradation(delta), delta, prompt, q, cells=64, target_mean_k=64)
    assert perfect['mse'] == pytest.approx(0.0, abs=1e-12) and perfect['router']['deg_pct'] == pytest.approx(perfect['oracle']['deg_pct'])


def test_gain_vs_fixed_is_positive_when_below_the_fixed_curve():
    fixed = {str(k): dict(deg_pct=100.0 / (j + 1), flops=dict(total=float(j + 1))) for j, k in enumerate(K_VALUES)}
    assert metrics.gain_vs_fixed(dict(deg_pct=10.0, flops=dict(total=1.0)), fixed) == pytest.approx(90.0)
    assert metrics.gain_vs_fixed(dict(deg_pct=100.0, flops=dict(total=1.0)), fixed) == pytest.approx(0.0)


def test_sweeps_cover_the_lambda_grid():
    prompt, delta, d_hat = fake_predictions(120)
    q = np.full(len(prompt), 20)
    sweep = metrics.lambda_sweep(d_hat, delta, prompt, q, cells=64)
    oracle = metrics.oracle_sweep(delta, prompt, q, cells=64)
    assert len(sweep) == len(oracle) == len(config.SWEEP_LAMBDAS)
    assert [s['mean_k'] for s in sweep] == sorted((s['mean_k'] for s in sweep), reverse=True)
    assert all(o['flops']['router'] == 0.0 for o in oracle) and all(s['flops']['router'] > 0 for s in sweep)


def test_r2_per_k_handles_constant_targets():
    d = np.zeros((10, 7))
    d[:, 0] = np.linspace(0, 1, 10)
    r2 = metrics.r2_per_k(d.copy(), d)
    assert r2[0] == pytest.approx(1.0) and math.isnan(r2[1])


def test_target_validation():
    assert config.validate_target_mean_k(64) == 64.0
    for bad in (7, 513, True, float('nan'), 'x', None):
        with pytest.raises(ValueError):
            config.validate_target_mean_k(bad)


# ---- training ---------------------------------------------------------------------------------------------------------------

def toy(seed=0):
    g = np.random.default_rng(seed)
    visual = g.normal(size=(N, 6, CELLS, 24)).astype(np.float32)
    base = g.uniform(0, 1, (N, 1))
    visual[:, :, :, 0] += base[:, :, None] * 3                       # the target level is recoverable from the visual tokens
    question = g.normal(size=(N, 3, 24)).astype(np.float32)
    target = np.clip(base * np.linspace(1.0, 0.1, 7)[None, :], 0, 1).astype(np.float32)
    return visual, question, target


def make_model():
    seed_everything(42)
    return CurveRouter(cells=CELLS, max_question=3, arch=SMALL)


def batch_fn(visual, question):
    return lambda rows: (torch.from_numpy(visual[rows]), torch.from_numpy(question[rows]), torch.ones(len(rows), 3, dtype=torch.bool))


def mse_evaluate(fn, val, target, loss_name):
    def evaluate(model):
        with torch.no_grad():
            logits = model(*fn(val))
        d = torch.from_numpy(target[val])
        loss, mse = float(losses.loss_fn(loss_name)(logits, d)), float(((torch.sigmoid(logits) - d) ** 2).mean())
        return dict(loss=loss, mse=mse, wloss=loss, wmse=mse, deg_pct=1.0, gain_pct=0.0, mean_k=64.0)
    return evaluate


def run_training(folder, loss='soft_bce', *, stop_after=None, model=None, recipe=RECIPE, fingerprint='fp', evaluate=None, fn=None):
    visual, question, target = toy()
    model = model or make_model()
    fn = fn or batch_fn(visual, question)
    rows, val = np.arange(40), np.arange(40, N)
    evaluate = evaluate or mse_evaluate(fn, val, target, loss)
    return model, train(folder, loss_name=loss, model=model, batch_fn=fn, train_rows=rows, train_targets=target[rows], evaluate=evaluate,
                        recipe=recipe, fingerprint=fingerprint, stop_after=stop_after)


@pytest.mark.parametrize('loss', ['soft_bce', 'mse'])
def test_training_learns_and_writes_checkpoints(tmp_path, loss):
    _, result = run_training(tmp_path, loss, recipe=dict(RECIPE, epochs=8))
    assert result['complete'] and len(result['history']) == 8
    assert result['history'][-1]['train_loss'] < result['history'][0]['train_loss']
    for name in ('latest.pt', 'best.pt'):
        assert (tmp_path / 'checkpoints' / name).exists()
    lines = (tmp_path / 'training.jsonl').read_text().splitlines()
    assert len(lines) == 8 and json.loads(lines[0])['epoch'] == 1 and {'val_mse', 'val_gain_pct'} <= set(json.loads(lines[0]))
    assert result['best']['epoch'] == min(result['history'], key=lambda r: (r['val_wmse'], r['val_wloss']))['epoch']
    assert (tmp_path / 'training_complete.json').exists()
    assert [r['lr'] for r in result['history']][:3] == pytest.approx([3e-3 * .9 ** k for k in (1, 2, 3)])


def test_resume_after_cooperative_stop_is_bit_exact(tmp_path):
    full_model, full = run_training(tmp_path / 'full')
    _, partial = run_training(tmp_path / 'split', stop_after=1)
    assert partial == dict(complete=False, epochs_done=1)
    fresh = make_model()
    torch.manual_seed(999)                                  # must be overwritten by the restored RNG state
    resumed_model, resumed = run_training(tmp_path / 'split', model=fresh)
    strip = lambda history: [{k: v for k, v in row.items() if k != 'seconds'} for row in history]
    assert resumed['complete'] and strip(resumed['history']) == strip(full['history'])
    for (name, a), (_, b) in zip(full_model.state_dict().items(), resumed_model.state_dict().items()):
        assert torch.equal(a, b), name
    assert full['best'] == resumed['best']


def test_best_checkpoint_is_selected_by_weighted_validation_mse_then_weighted_loss(tmp_path):
    # (wmse, wloss, mse, loss): the plain MSE would pick epoch 1; the weighted MSE picks epoch 3 (tie on wmse -> lower wloss)
    script = iter([(.5, 1.0, .1, .1), (.3, 2.0, .2, .2), (.3, 1.5, .3, .3), (.4, .1, .05, .05)])

    def evaluate(model):
        wmse, wloss, mse, loss = next(script)
        return dict(loss=loss, mse=mse, wloss=wloss, wmse=wmse, deg_pct=1., gain_pct=0., mean_k=64.)

    _, result = run_training(tmp_path, recipe=dict(RECIPE, epochs=4), evaluate=evaluate)
    assert result['best'] == dict(epoch=3, wmse=.3, wloss=1.5, mse=.3, loss=.3)    # later worse epochs ignored
    assert store.load(tmp_path / 'checkpoints' / 'best.pt')['metrics'] == dict(wmse=.3, wloss=1.5, mse=.3, loss=.3)
    assert store.load(tmp_path / 'checkpoints' / 'best.pt')['epoch'] == 3
    assert store.load(tmp_path / 'checkpoints' / 'latest.pt')['epochs_done'] == 4


def test_nonfinite_loss_raises_before_any_update(tmp_path):
    visual, question, _ = toy()
    visual = visual.copy()
    visual[:8] = np.nan
    model = make_model()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with pytest.raises(FloatingPointError):
        run_training(tmp_path, model=model, fn=batch_fn(visual, question), recipe=dict(RECIPE, batch_size=40))
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert not (tmp_path / 'checkpoints' / 'latest.pt').exists()


def test_identity_mismatch_and_invalid_recipe(tmp_path):
    run_training(tmp_path, stop_after=1)
    with pytest.raises(ValueError, match='identity'):
        run_training(tmp_path, fingerprint='other')
    run_training(tmp_path)
    assert run_training(tmp_path)[1]['complete']
    with pytest.raises(ValueError, match='another identity'):
        run_training(tmp_path, fingerprint='other')
    with pytest.raises(ValueError):
        run_training(tmp_path / 'bad', recipe=dict(RECIPE, precision='bf16'))
