"""Weighted losses, gradient accumulation, POOL=1 frames read from the cache, pool winners per loss."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from internvl_benchmark.cache import CacheReader, _signature
from internvl_benchmark.store import atomic_json, read_json
from internvl_router import pooled
from internvl_router.training import DeviceData, seed_everything
from internvl_router_reg import config, losses, reporting, runtime
from internvl_router_reg.config import LOSSES, variant
from internvl_router_reg.frames import CacheBatches, CacheFrames, verify_frames
from internvl_router_reg.model import CurveRouter
from internvl_router_reg.training import train
from internvl_router_reg.train_worker import train_loss
from test_router_reg_core import RECIPE, toy
from test_router_reg_pipeline import N_TEST, reg_run
from test_router_prepare_reporting import build_run
from test_router_training import FakeReader, tiny_dataset

NO_DROPOUT = dict(d_in=24, d_model=16, heads=4, ffn=32, layers=2, bottleneck=8, dropout=0.0)


# ---- losses -----------------------------------------------------------------------------------------------------------------

def test_weighted_losses_match_hand_calculation_and_default_to_the_plain_mean():
    logits = torch.tensor([[0.3, -1.2, 2.0], [0.0, 0.7, -0.4]])
    d = torch.tensor([[0.0, 0.5, 1.0], [0.2, 0.9, 0.1]])
    w = losses.weights(d, 5.0)
    assert torch.allclose(w, 1 + 5 * d)
    assert torch.equal(losses.weights(d, 0.0), torch.ones_like(d))
    p = torch.sigmoid(logits)
    bce = -(d * torch.log(p) + (1 - d) * torch.log(1 - p))
    sq = (p - d) ** 2
    assert float(losses.soft_bce(logits, d, weight=w)) == pytest.approx(float((w * bce).mean()), rel=1e-6)
    assert float(losses.mse(logits, d, weight=w)) == pytest.approx(float((w * sq).mean()), rel=1e-6)
    assert float(losses.mse(logits, d, weight=w, normalizer=12)) == pytest.approx(float((w * sq).sum() / 12), rel=1e-6)
    assert float(losses.soft_bce(logits, d, normalizer=6)) == pytest.approx(float(bce.mean()), rel=1e-6)
    for fn in (losses.soft_bce, losses.mse):                      # weight=None: exactly the original unweighted call
        assert torch.equal(fn(logits, d), fn(logits, d, weight=None, normalizer=None))
    assert np.allclose(losses.weights(np.array([0.0, 0.4]), 5), [1.0, 3.0])


def test_option_validation():
    assert config.validate_weight_alpha(5) == 5.0 and config.validate_weight_alpha(0) == 0.0
    for bad in (-1, float('nan'), float('inf'), True, '5', None):
        with pytest.raises(ValueError):
            config.validate_weight_alpha(bad)
    assert config.validate_router_pools((2, 1), 2) == (2, 1) and config.validate_router_pools([2], 2) == (2,)
    assert config.validate_router_pools((1,), 1) == (1,)
    for bad in ((1, 2), (2, 4), (2, 2), (), (2, 1.0), 2, (1, 1)):
        with pytest.raises(ValueError):
            config.validate_router_pools(bad, 2)
    assert config.micro_batch(1, 64) == 32 and config.micro_batch(2, 64) == 64 and config.micro_batch(1, 8) == 8
    assert config.eval_batch(1) == 32 and config.eval_batch(2) == 128 and variant('mse', 1) == 'mse_pool1'


# ---- gradient accumulation --------------------------------------------------------------------------------------------------

def accumulate(folder, *, loss='mse', alpha=0.0, micro=None, batch=16, epochs=2, stream=False, rows=40, grads=None):
    visual, question, target = toy()
    seed_everything(42)
    model = CurveRouter(cells=4, max_question=3, arch=NO_DROPOUT)
    fn = lambda r: (torch.from_numpy(visual[r]), torch.from_numpy(question[r]), torch.ones(len(r), 3, dtype=torch.bool))
    seen = []

    def feed(chunks):
        seen.append([len(c) for c in chunks])
        return (fn(c) for c in chunks)

    def evaluate(m):
        return dict(loss=0., mse=0., wloss=0., wmse=0., deg_pct=0., gain_pct=0., mean_k=64.)

    train_rows = np.arange(rows)
    result = train(folder, loss_name=loss, model=model, batch_fn=fn, train_rows=train_rows, train_targets=target[train_rows],
                   evaluate=evaluate, recipe=dict(RECIPE, batch_size=batch, epochs=epochs), fingerprint='fp', alpha=alpha,
                   micro_batch=micro, batch_stream=feed if stream else None)
    return model, result, seen


def first_step_gradients(monkeypatch, folder, **options):
    """Gradients seen by the clip of the first optimizer step (same initial weights in every call)."""
    captured = []
    clip = torch.nn.utils.clip_grad_norm_

    def spy(params, *args, **kwargs):
        params = list(params)
        if not captured:
            captured.append([p.grad.detach().clone() for p in params])
        return clip(params, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', spy)
    _, result, seen = accumulate(folder, epochs=1, **options)
    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', clip)
    return captured[0], result, seen


@pytest.mark.parametrize('loss', LOSSES)
@pytest.mark.parametrize('alpha', [0.0, 5.0])
@pytest.mark.parametrize('rows, expected', [(40, [6, 6, 4, 6, 6, 4, 6, 2]), (8, [6, 2])])    # 8 rows: one uneven batch 8 = 6 + 2
def test_micro_batches_accumulate_to_the_full_batch_gradient(tmp_path, monkeypatch, loss, alpha, rows, expected):
    full, full_result, _ = first_step_gradients(monkeypatch, tmp_path / 'full', loss=loss, alpha=alpha, rows=rows)
    split, split_result, seen = first_step_gradients(monkeypatch, tmp_path / 'split', loss=loss, alpha=alpha, rows=rows, micro=6, stream=True)
    assert seen[0] == expected                              # every batch split in order, the last one uneven
    assert len(full) == len(split)
    for a, b in zip(full, split):
        assert torch.allclose(a, b, atol=1e-7, rtol=1e-4)
    if rows == 8:                                           # one step: the epoch's train loss is that batch's (weighted) mean
        assert split_result['history'][0]['train_loss'] == pytest.approx(full_result['history'][0]['train_loss'], rel=1e-6)


def test_weights_change_the_update_and_alpha_zero_keeps_the_plain_path(tmp_path):
    plain, _, _ = accumulate(tmp_path / 'a0', alpha=0.0)
    explicit, _, _ = accumulate(tmp_path / 'a0-micro', alpha=0.0, micro=16)          # micro == batch: still the plain path
    weighted, _, _ = accumulate(tmp_path / 'a5', alpha=5.0)
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), explicit.state_dict().values()))
    assert not all(torch.allclose(a, b) for a, b in zip(plain.state_dict().values(), weighted.state_dict().values()))
    with pytest.raises(ValueError, match='micro_batch'):
        accumulate(tmp_path / 'bad', micro=17)


# ---- POOL=1 frames from the cache -------------------------------------------------------------------------------------------

def fake_cache(folder, frames, positions, size):
    """A projected cache of `size` frames where frame i of `frames` sits at cache index positions[i]; returns its receipt."""
    folder.mkdir(parents=True)
    array = np.lib.format.open_memmap(folder / 'projected.npy', mode='w+', dtype=np.float16, shape=(size, 6, 256, 2048))
    array[:] = 0
    for frame, position in zip(frames, positions):
        array[position] = frame
    array.flush()
    del array
    return dict(path=str(folder), index={}, manifest={'fingerprint': 'cache-fp'},
                signatures={'projected.npy': _signature(folder / 'projected.npy')})


SOURCE = [3, 0, 5, 1, 6, 2]                    # pooled frame row i is cache frame SOURCE[i]


def cached_dataset(tmp_path):
    """tiny_dataset with its pooled.npy rebuilt from a cache whose frame order differs from the pooled order."""
    dataset = tiny_dataset(tmp_path)
    receipt = fake_cache(tmp_path / 'cache', FakeReader(6).frames, SOURCE, 7)
    for name in ('pooled.npy', 'pooled.json'):
        (tmp_path / 'prepared' / name).unlink()
    pooled.build_pooled(tmp_path / 'prepared', CacheReader(receipt), SOURCE, [f'f{i}' for i in range(6)], 2)
    return dataset, receipt


def test_cache_frames_follow_the_pooled_source_index_and_never_pickle_the_reader(tmp_path):
    import pickle
    _, receipt = cached_dataset(tmp_path)
    frames = CacheFrames(receipt, SOURCE)
    reference = FakeReader(6).frames
    assert len(frames) == 6 and all(np.array_equal(frames.frame(i), reference[i]) for i in range(6))
    assert frames.reader is not None and pickle.loads(pickle.dumps(frames)).reader is None
    assert verify_frames(frames, tmp_path / 'prepared', 2, every=1) == 6
    assert verify_frames(frames, tmp_path / 'prepared', 2, every=4) == 3            # rows 0, 4 and the last one


def test_a_cache_that_differs_from_pooled_is_refused(tmp_path):
    dataset, receipt = cached_dataset(tmp_path)
    wrong = CacheFrames(receipt, [0, 3, 5, 1, 6, 2])                                 # two frames swapped
    with pytest.raises(ValueError, match='does not match pooled'):
        verify_frames(wrong, tmp_path / 'prepared', 2, every=1)
    with pytest.raises(ValueError, match='length'):
        verify_frames(CacheFrames(receipt, SOURCE[:5]), tmp_path / 'prepared', 2)


@pytest.mark.parametrize('workers', [0, 2])
def test_cache_batches_match_device_data_at_full_resolution(tmp_path, workers):
    dataset, receipt = cached_dataset(tmp_path)
    data = CacheBatches(dataset, receipt, tmp_path / 'prepared', 'cpu', workers=workers, verify_every=1)
    pooled_data = DeviceData(dataset, tmp_path / 'prepared' / 'pooled.npy', 'cpu')
    reference = torch.from_numpy(np.stack(FakeReader(6).frames))
    arrays = dataset['arrays']
    assert data.cells == 256 and data.checked == 6
    chunks = [np.array([0, 5, 4, 1]), np.array([7, 3]), np.array([2, 2, 9])]
    streamed = list(data.stream(chunks, 'router'))
    assert len(streamed) == 3
    for rows, (visual, question, mask) in zip(chunks, streamed):
        direct = data.batch(rows, 'router')
        assert torch.equal(visual, reference[arrays['frame_row'][rows]]) and torch.equal(visual, direct[0])
        _, q_ref, m_ref = pooled_data.batch(rows, 'router')
        assert torch.equal(question, q_ref) and torch.equal(mask, m_ref) and visual.dtype == torch.float16
    test_rows = np.arange(N_TEST)
    visual, _, _ = next(data.stream([test_rows], 'test'))
    assert torch.equal(visual, reference[arrays['test_frame_row'][test_rows]])
    assert list(data.stream([], 'router')) == []


# ---- worker body with two pools, winners, reports ---------------------------------------------------------------------------

def two_pool_root(tmp_path, alpha=5.0):
    dataset, receipt = cached_dataset(tmp_path)
    base = build_run(tmp_path, N_TEST)
    run = reg_run(tmp_path, base, pools=(2, 1), alpha=alpha)
    events = []
    for loss in LOSSES:
        train_loss(tmp_path, run, loss, dataset, 'cpu', lambda **kw: events.append(kw), lambda: None, cache_receipt=receipt, workers=0)
    two_pool_root.last = (dataset, receipt)
    return run, events


def test_each_loss_trains_both_pools_with_their_own_resolution_and_weighted_criterion(tmp_path):
    run, events = two_pool_root(tmp_path)
    for loss in LOSSES:
        for pool, cells in ((2, 64), (1, 256)):
            folder = tmp_path / 'train' / variant(loss, pool)
            offline = read_json(folder / 'offline.json')
            assert offline['pool'] == pool and offline['cells'] == cells and offline['weight_alpha'] == 5.0
            assert offline['micro_batch'] == 8 and offline['variant'] == variant(loss, pool)          # batch 8 <= 32
            assert offline['val']['wmse'] > offline['val']['mse'] and offline['val']['alpha'] == 5.0
            assert offline['best']['wmse'] == min(r['val_wmse'] for r in offline['history'])
            assert np.load(folder / 'official_logits.npy').shape == (N_TEST, 7)
            # router FLOPs follow the variant's cells
            assert offline['val']['router']['flops']['router'] > 0
        small = read_json(tmp_path / 'train' / variant(loss, 2) / 'offline.json')['val']['router']['flops']['router']
        large = read_json(tmp_path / 'train' / variant(loss, 1) / 'offline.json')['val']['router']['flops']['router']
        assert large > small
        assert reporting.train_complete(tmp_path, run, loss)
    steps = [e['processed'] for e in events if e.get('stage') == 'train' and 'processed' in e]
    assert max(steps) == 2 * 4 * 2                       # 28 train rows / 8 = 4 steps x 2 epochs, two pools on one rank
    dataset, receipt = two_pool_root.last                 # resume: finished variants are skipped, nothing is retrained
    assert train_loss(tmp_path, run, 'mse', dataset, 'cpu', lambda **kw: None, lambda: None, cache_receipt=receipt, workers=0) == {}


def test_pool_winner_is_the_lowest_weighted_val_mse_with_ties_to_the_prepared_pool(tmp_path):
    run, _ = two_pool_root(tmp_path)
    folder = lambda loss, pool: tmp_path / 'train' / variant(loss, pool) / 'offline.json'
    for loss, (w2, w1) in zip(LOSSES, ((0.2, 0.1), (0.3, 0.3))):         # soft_bce: POOL=1 wins; mse: tie -> POOL=2
        for pool, value in ((2, w2), (1, w1)):
            offline = read_json(folder(loss, pool))
            offline['val'] = dict(offline['val'], wmse=value, mse=1.0 - value)           # the plain MSE would pick the other pool
            atomic_json(folder(loss, pool), offline)
    winners = reporting.choose_winners(tmp_path, run)
    assert winners['soft_bce']['pool'] == 1 and winners['mse']['pool'] == 2
    assert [c['pool'] for c in winners['soft_bce']['candidates']] == [2, 1]
    written = runtime.write_winners(tmp_path, run)
    assert {l: w['pool'] for l, w in written.items()} == dict(soft_bce=1, mse=2)
    record = read_json(tmp_path / 'selection' / 'winners.json')
    assert record['fingerprint'] == run['fingerprint'] and record['winners']['soft_bce']['classes_sha256']
    assert runtime.write_winners(tmp_path, run) == written                       # idempotent
    offline = read_json(folder('mse', 1))
    offline['val'] = dict(offline['val'], wmse=0.01)
    atomic_json(folder('mse', 1), offline)
    with pytest.raises(ValueError, match='changed'):
        runtime.write_winners(tmp_path, run)
    np.save(tmp_path / 'train' / variant('soft_bce', 1) / 'official_classes.npy', np.zeros(N_TEST, np.int8))
    with pytest.raises(ValueError, match='classes changed'):
        reporting.read_winners(tmp_path, run)


def test_offline_report_covers_every_variant_and_marks_the_winners(tmp_path):
    pytest.importorskip('matplotlib')
    run, _ = two_pool_root(tmp_path)
    rows = reporting.offline_report(tmp_path)
    assert len(rows) == 8 and {r['variant'] for r in rows} == {variant(l, p) for l in LOSSES for p in (2, 1)}
    winners = reporting.choose_winners(tmp_path, run)
    for r in rows:
        assert r['winner'] == (winners[r['loss']]['pool'] == r['pool']) and {'wmse', 'mse', 'pool', 'weight_alpha'} <= set(r)
    assert sum(r['winner'] for r in rows) == 4                              # one winner per loss, val + test rows
    summary = read_json(tmp_path / 'report' / 'offline_summary.json')
    assert set(summary['detail']) == {variant(l, p) for l in LOSSES for p in (2, 1)} and set(summary['winners']) == set(LOSSES)
    for name in ('curves.png', 'pareto.png'):
        assert (tmp_path / 'report' / name).stat().st_size > 0


def test_offline_summary_requires_every_variant(tmp_path):
    dataset = tiny_dataset(tmp_path)
    run = reg_run(tmp_path, build_run(tmp_path, N_TEST), pools=(2, 1))
    for loss in LOSSES:
        train_loss(tmp_path, dict(run, policy=dict(run['policy'], pools=[2])), loss, dataset, 'cpu', lambda **kw: None, lambda: None)
    assert not reporting.train_complete(tmp_path, run, 'mse')
    with pytest.raises(ValueError, match='mse_pool1 training is incomplete|soft_bce_pool1 training is incomplete'):
        reporting.offline_summary(tmp_path)


# ---- runtime.prepare and notebook -------------------------------------------------------------------------------------------

def test_runtime_prepare_records_alpha_pools_and_variant_identities(tmp_path, monkeypatch):
    from test_router_reg_layer import stub_base_prepare
    calls = []
    monkeypatch.setattr(runtime.reg_prepare, 'prepare', stub_base_prepare(calls))
    for bad in (dict(weight_alpha=-1), dict(router_pools=(1, 2)), dict(router_pools=(2, 1), pool=1)):
        with pytest.raises(ValueError):
            runtime.prepare(tmp_path, **bad)
    assert calls == []
    path = runtime.prepare(tmp_path, weight_alpha=5, router_pools=(2, 1), pool=2)
    run = json.loads(Path(path).read_text())
    policy = run['policy']
    assert policy['weight_alpha'] == 5.0 and policy['pools'] == [2, 1] and policy['pool'] == 2
    assert policy['micro_batch'] == {'2': 64, '1': 32} and policy['eval_batch'] == {'2': 128, '1': 32}
    assert 'val_wmse' in policy['checkpoint'] and 'val_wmse' in policy['pool_selection']
    assert set(run['identities']['train']) == {variant(l, p) for l in LOSSES for p in (2, 1)}
    assert len(set(run['identities']['train'].values())) == 4 and set(run['identities']['benchmark']) == set(LOSSES)
    with pytest.raises(ValueError, match='identity changed'):
        runtime.prepare(tmp_path, weight_alpha=0, router_pools=(2, 1), pool=2)


def test_notebook_sets_alpha_five_and_both_pools():
    from test_router_reg_pipeline import code_cells
    from scripts.build_internvl_router_reg_notebook import make_notebook
    cells = code_cells(make_notebook())
    assert len(cells) == 9
    assert 'ROUTER_POOLS = (2, 1)' in cells[1] and 'WEIGHT_ALPHA = 5' in cells[1]
    assert 'weight_alpha=WEIGHT_ALPHA, router_pools=ROUTER_POOLS' in cells[2]
    assert "'winners.json'" in cells[4] and 'finalize_train(RUN_CONFIG)' in cells[4]
