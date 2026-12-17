"""CPU tests of the router diagnostics: tiny routers and data, no GPU, no downloads."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from internvl_benchmark.store import atomic_json
from internvl_router import checkpoint as store
from internvl_router.labels import degradation
from internvl_router.training import DeviceData
from internvl_router_diag import config, data as diag_data, measures, model as diag_model, runtime
from internvl_router_reg.losses import predict_numpy
from internvl_router_reg.model import CurveRouter

CELLS, MAXQ, VOCAB, ROWS, FRAMES = 4, 6, 24, 48, 8


def make_arrays(seed=0):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(2, MAXQ + 1, ROWS)
    # a few rows share one question (same tokens) with different frames
    tokens = [rng.integers(0, VOCAB, n).astype(np.int32) for n in lengths]
    for first, last in ((0, 7), (32, 38)):
        for i in range(first + 1, last):
            tokens[i] = tokens[first].copy()
    offsets = np.zeros(ROWS + 1, np.int64)
    offsets[1:] = np.cumsum([len(t) for t in tokens])
    split = np.array([0] * 24 + [1] * 8 + [2] * 16, dtype=np.int8)
    frame_row = np.concatenate([rng.integers(0, 4, 24), rng.integers(4, 6, 8), rng.integers(6, 8, 16)]).astype(np.int32)
    delta = rng.normal(0.0, 0.5, (ROWS, 7))
    return dict(split=split, qtype=rng.integers(0, 3, ROWS).astype(np.int8), delta=delta,
                prompt_length=rng.integers(1600, 1700, ROWS).astype(np.int32), q_offsets=offsets, q_tokens=np.concatenate(tokens),
                frame_row=frame_row, cls=np.zeros(ROWS, np.int8))


@pytest.fixture()
def world(tmp_path):
    arrays = make_arrays()
    rng = np.random.default_rng(1)
    pooled = (rng.normal(0, 1, (FRAMES, 6, CELLS, 2048))).astype(np.float16)
    np.save(tmp_path / 'pooled.npy', pooled)
    embedding = rng.normal(0, 1, (VOCAB, 2048)).astype(np.float16)
    dataset = dict(arrays=arrays, embedding=embedding, vocab=np.arange(VOCAB), meta=dict(cells=CELLS, max_question=MAXQ, qtypes=['a', 'b', 'c']))
    torch.manual_seed(0)
    router = CurveRouter(cells=CELLS, max_question=MAXQ).eval()
    return dict(arrays=arrays, dataset=dataset, data=DeviceData(dataset, tmp_path / 'pooled.npy', 'cpu'), model=router, path=tmp_path)


def test_diverse_rows_is_deterministic_spread_and_distinct_first():
    arrays = make_arrays()
    rows = np.flatnonzero(arrays['split'] == 0)
    a, b = diag_data.diverse_rows(arrays, rows, 10, seed=3), diag_data.diverse_rows(arrays, rows, 10, seed=3)
    assert (a == b).all() and len(a) == 10 and (np.diff(a) > 0).all() and set(a) <= set(rows)
    assert not (a == diag_data.diverse_rows(arrays, rows, 10, seed=4)).all()
    keys = diag_data.question_keys(arrays, a)
    all_keys = diag_data.question_keys(arrays, rows)
    assert len(set(keys)) == min(10, len(set(all_keys)))                     # distinct questions are used before a repeated one
    with pytest.raises(ValueError):
        diag_data.diverse_rows(arrays, rows, len(rows) + 1)
    assert len(diag_data.diverse_rows(arrays, rows, len(rows))) == len(rows)


def test_check_prepared_accepts_run2_and_rejects_anything_else(tmp_path):
    files = dict(config.RUN2_FILES['required'], **{'dataset.npz': 'x' * 64})
    atomic_json(tmp_path / 'manifest.json', dict(meta=dict(config.RUN2_META), files=files))
    receipt = diag_data.check_prepared(tmp_path)
    assert receipt['identity'] == 'run2' and receipt['bytes_equal'] == {'dataset.npz': False}
    for key, value in (('split_identity', '0' * 64), ('pool', 1), ('rows', 5)):
        atomic_json(tmp_path / 'manifest.json', dict(meta=dict(config.RUN2_META, **{key: value}), files=files))
        with pytest.raises(ValueError, match=key):
            diag_data.check_prepared(tmp_path)
    atomic_json(tmp_path / 'manifest.json', dict(meta=dict(config.RUN2_META), files=dict(files, **{'embedding.npy': '0' * 64})))
    with pytest.raises(ValueError, match='embedding'):
        diag_data.check_prepared(tmp_path)


def test_check_arrays_demands_run2_sizes():
    with pytest.raises(ValueError):
        diag_data.check_arrays(make_arrays())


def save_checkpoint(path, router, *, loss='soft_bce', epoch=5):
    store.atomic_save(dict(epoch=epoch, fingerprint='f', loss=loss, metrics=dict(mse=0.1), model=router.state_dict()), path)


def test_load_router_checks_loss_epoch_parameters_and_weights(world, monkeypatch):
    path = world['path'] / 'best.pt'
    save_checkpoint(path, world['model'])
    monkeypatch.setattr(diag_model, 'PARAMETERS', sum(p.numel() for p in world['model'].parameters()))
    loaded, info = diag_model.load_router(path, 'soft_bce', cells=CELLS, max_question=MAXQ, device='cpu')
    assert not loaded.training and info['epoch'] == 5
    for a, b in zip(loaded.state_dict().values(), world['model'].state_dict().values()):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match='loss'):
        diag_model.load_router(path, 'mse', cells=CELLS, max_question=MAXQ, device='cpu')
    save_checkpoint(path, world['model'], epoch=4)
    with pytest.raises(ValueError, match='epoch'):
        diag_model.load_router(path, 'soft_bce', cells=CELLS, max_question=MAXQ, device='cpu')
    save_checkpoint(path, world['model'])
    with pytest.raises(ValueError, match='parameters'):
        monkeypatch.setattr(diag_model, 'PARAMETERS', 1)
        diag_model.load_router(path, 'soft_bce', cells=CELLS, max_question=MAXQ, device='cpu')
    store.atomic_save(dict(model={}), world['path'] / 'other.pt')
    with pytest.raises(ValueError, match='not a router checkpoint'):
        diag_model.load_router(world['path'] / 'other.pt', 'soft_bce', cells=CELLS, max_question=MAXQ, device='cpu')


def test_logits_gate_passes_on_equal_and_fails_on_difference_or_other_rows(world):
    arrays, router, data = world['arrays'], world['model'], world['data']
    rows = np.flatnonzero(arrays['split'] == 2)
    logits = diag_model.predict_logits(router, data, rows)
    reference = world['path'] / 'offline_test.npz'
    np.savez(reference, rows=rows, logits=logits, d_hat=predict_numpy(logits))
    receipt = diag_model.logits_gate(router, data, arrays, reference)
    assert receipt['max_abs_logit_difference'] == 0.0 and receipt['rows'] == len(rows)
    np.savez(reference, rows=rows, logits=logits + 1e-3, d_hat=predict_numpy(logits))
    with pytest.raises(ValueError, match='differ'):
        diag_model.logits_gate(router, data, arrays, reference)
    np.savez(reference, rows=rows[::-1], logits=logits, d_hat=predict_numpy(logits))
    with pytest.raises(ValueError, match='rows'):
        diag_model.logits_gate(router, data, arrays, reference)


def test_predict_mixed_uses_each_rows_own_question_and_image(world):
    arrays, router, data = world['arrays'], world['model'], world['data']
    rows = np.arange(8)
    same = measures.predict_mixed(router, data, rows, rows)
    assert np.allclose(same, diag_model.predict_logits(router, data, rows), atol=1e-6)
    # mixing: the question of row 0 with the image of the frame of row 10 == a row of a batch built by hand
    mixed = measures.predict_mixed(router, data, [0], [10])
    image = data.batch([10])[0]
    _, question, mask = data.batch([0])
    with torch.no_grad():
        assert np.allclose(mixed, router(image, question, mask).numpy(), atol=1e-6)
    mean_image = measures.train_mean_visual(data, arrays)
    pooled = data.pooled.float()[np.unique(arrays['frame_row'][arrays['split'] == 0])]
    assert torch.allclose(mean_image, pooled.mean(0), atol=1e-4)
    assert measures.train_mean_question(data, arrays).shape == (2048,)


def ignore_image(router):
    """A copy whose image tokens carry no image content (projection weights zero): the image cannot matter."""
    import copy
    blind = copy.deepcopy(router)
    with torch.no_grad():
        blind.visual_proj.weight.zero_()
    return blind


def test_perceptual_score_is_zero_for_a_model_that_ignores_the_image_and_positive_otherwise(world):
    arrays, data = world['arrays'], world['data']
    rows = np.flatnonzero(arrays['split'] == 2)
    router = world['model']
    # targets the router predicts exactly (degradation(delta) = its own d_hat): base mse 0, so the constant predictor is the worse one
    d_hat = predict_numpy(diag_model.predict_logits(router, data, np.arange(ROWS)))
    arrays['delta'] = -np.log(1.0 - d_hat)
    seeing = measures.perceptual(router, data, arrays, rows, CELLS, seeds=range(2))
    assert seeing['base']['mse'] == pytest.approx(0.0, abs=1e-12) and seeing['constant']['mse'] > 0
    assert seeing['image_permuted']['score_mean'] > 0 and seeing['question_permuted']['score_mean'] > 0
    assert seeing['image_mean']['score_mean'] > 0 and len(seeing['image_permuted']['runs']) == 2
    assert 0.0 <= seeing['image_permuted']['same_frame_fraction'] <= 1.0
    # an image-blind copy of the router: whatever image it gets, the same prediction -> permuting or averaging the image changes nothing
    blind = ignore_image(router)
    arrays['delta'] = -np.log(1.0 - predict_numpy(diag_model.predict_logits(blind, data, np.arange(ROWS))))
    unseen = measures.perceptual(blind, data, arrays, rows, CELLS, seeds=range(2))
    assert unseen['image_permuted']['score_mean'] == pytest.approx(0.0, abs=1e-9)
    assert unseen['image_mean']['score_mean'] == pytest.approx(0.0, abs=1e-9)
    assert unseen['question_permuted']['score_mean'] > 0


def test_perceptual_score_is_undefined_when_the_router_is_worse_than_the_constant(world):
    arrays, data = world['arrays'], world['data']
    rows = np.flatnonzero(arrays['split'] == 2)
    arrays['delta'] = np.zeros_like(arrays['delta'])                                  # d = 0 everywhere: the constant is exact
    result = measures.perceptual(world['model'], data, arrays, rows, CELLS, seeds=range(1))
    assert result['constant']['mse'] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(result['image_permuted']['score_mean'])


def test_perceptual_is_reproducible(world):
    arrays, data = world['arrays'], world['data']
    rows = np.flatnonzero(arrays['split'] == 2)
    a = measures.perceptual(world['model'], data, arrays, rows, CELLS, seeds=range(2))
    b = measures.perceptual(world['model'], data, arrays, rows, CELLS, seeds=range(2))
    assert a['image_permuted']['mse_mean'] == b['image_permuted']['mse_mean']


def synthetic_grid(q, f, interaction):
    rng = np.random.default_rng(5)
    grid = rng.normal(0, 1, (q, 1, 7)) + rng.normal(0, 1, (1, f, 7)) - 2.0
    return grid + interaction * rng.normal(0, 1, (q, f, 7))


def test_emap_of_an_additive_model_reproduces_it_and_a_model_with_interaction_does_not():
    arrays = make_arrays()
    rows = np.flatnonzero(arrays['split'] == 2)[:10]
    own = np.arange(10) % 5
    additive = measures.emap_report(synthetic_grid(10, 5, 0.0), own, arrays, rows, CELLS)
    for scale in ('logit', 'd_hat'):
        scored = additive[scale]['scored']
        assert scored['additive']['mse'] == pytest.approx(scored['original']['mse'], abs=1e-12) or scale == 'd_hat'
        assert np.allclose(additive[scale]['variance_share']['interaction'], 0.0, atol=1e-9) or scale == 'd_hat'
    assert additive['logit']['scored']['additive']['mse'] == pytest.approx(additive['logit']['scored']['original']['mse'], abs=1e-12)
    inter = measures.emap_report(synthetic_grid(10, 5, 2.0), own, arrays, rows, CELLS)
    assert np.mean(inter['logit']['variance_share']['interaction']) > 0.3
    for scale in ('logit', 'd_hat'):
        share = inter[scale]['variance_share']
        total = np.array(share['question']) + np.array(share['image']) + np.array(share['interaction'])
        assert np.allclose(total, 1.0)
    assert set(inter['logit']['scored']) == {'original', 'additive', 'question_only', 'image_only', 'constant'}
    assert inter['questions'] == 10 and inter['frames'] == 5 and inter['pairs'] == 50


def test_grid_logits_matches_pairwise_prediction(world):
    arrays, router, data = world['arrays'], world['model'], world['data']
    rows, frames = np.array([0, 3, 30]), np.array([1, 4, 6])
    grid = measures.grid_logits(router, data, rows, frames, chunk=2)
    assert grid.shape == (3, 3, 7)
    for i, row in enumerate(rows):
        for j, frame in enumerate(frames):
            other = np.flatnonzero(arrays['frame_row'] == frame)[0]
            expected = measures.predict_mixed(router, data, [row], [other])
            assert np.allclose(grid[i, j], expected[0], atol=1e-5)


def test_integrated_gradients_complete_and_zero_at_the_baseline(world):
    arrays, router, data = world['arrays'], world['model'], world['data']
    rows = np.flatnonzero(arrays['split'] == 2)[:3]
    base_v, base_q = measures.train_mean_visual(data, arrays), measures.train_mean_question(data, arrays)
    ig = measures.integrated_gradients(router, data, rows, base_v, base_q, steps=64, row_batch=2)
    report = measures.ig_report(ig, 6 * CELLS)
    delta = ig['f_x'] - ig['f_base']
    assert np.allclose(ig['visual_sum'] + ig['question_sum'], delta, atol=2e-3 + 0.05 * np.abs(delta).max())
    assert max(report['completeness_relative_error']) < 0.2
    assert (np.array(report['image_share_of_abs_mean']) > 0).all() and (np.array(report['image_share_of_abs_mean']) < 1).all()
    assert (ig['question_tokens'] == arrays['q_offsets'][rows + 1] - arrays['q_offsets'][rows]).all()
    # a model whose image tokens ignore the image has no image attribution
    blind = measures.integrated_gradients(ignore_image(router), data, rows, base_v, base_q, steps=8, row_batch=3)
    assert np.allclose(blind['visual_abs'], 0.0, atol=1e-9) and (blind['question_abs'] > 0).all()


def test_integrated_gradients_is_zero_when_the_input_is_the_baseline(world):
    arrays, router, data = world['arrays'], world['model'], world['data']
    rows = np.array([30])
    visual = data.batch(rows)[0][0].float()
    question = data.batch(rows)[1][0].float()
    # use the row's own image as the image baseline and its first token embedding is NOT constant, so only the image part vanishes
    ig = measures.integrated_gradients(router, data, rows, visual, question.mean(0), steps=4, row_batch=1)
    assert np.allclose(ig['visual_abs'], 0.0, atol=1e-9) and (ig['question_abs'] > 0).all()


def reference_forward(model, visual, question, mask):
    """Router forward written out with explicit attention probabilities: the independent oracle for `block_attention`."""
    import torch.nn.functional as F
    b = visual.shape[0]
    v = model.visual_proj(model.visual_norm(visual.float()))
    v = v + model.camera.weight[None, :, None, :] + model.cell.weight[None, None, :, :] + model.kind.weight[1]
    v = v.reshape(b, 6 * model.cells, -1)
    q = model.question_proj(model.question_norm(question.float())) + model.position.weight[None, :question.shape[1]] + model.kind.weight[2]
    x = torch.cat([(model.cls + model.kind.weight[0]).expand(b, -1, -1), v, q], 1)
    attend = torch.cat([torch.ones(b, 1 + 6 * model.cells, dtype=torch.bool), mask], 1)
    probabilities = []
    for block in model.blocks:
        n, d = x.shape[1], x.shape[2]
        qq, kk, vv = block.qkv(block.norm1(x)).view(b, n, 3, block.heads, d // block.heads).permute(2, 0, 3, 1, 4)
        scores = qq @ kk.transpose(-1, -2) / (d // block.heads) ** 0.5
        probs = scores.masked_fill(~attend[:, None, None, :], float('-inf')).softmax(-1)
        probabilities.append(probs)
        x = x + block.out((probs @ vv).transpose(1, 2).reshape(b, n, d))
        x = x + block.down(F.gelu(block.up(block.norm2(x))))
    return model.head(x[:, 0]), probabilities


def test_block_attention_equals_the_attention_the_router_really_uses(world):
    router, data = world['model'], world['data']
    rows = np.array([0, 8, 9, 10, 12, 13])
    visual, question, mask = data.batch(rows)
    assert not mask.all()                                              # padded rows are part of the test
    matrices = measures.block_attention(router, visual, question, mask)
    logits, reference = reference_forward(router, visual, question, mask)
    with torch.no_grad():
        assert torch.allclose(logits, router(visual, question, mask), atol=1e-5)   # the oracle is the router
    assert len(matrices) == 2
    for got, want in zip(matrices, reference):
        assert torch.allclose(got, want, atol=1e-6)
        assert torch.allclose(got.sum(-1), torch.ones_like(got.sum(-1)), atol=1e-5)
    padded = ~torch.cat([torch.ones(len(rows), 1 + 6 * CELLS, dtype=torch.bool), mask], 1)
    assert (matrices[0][:, :, 0, :][padded[:, None, :].expand(-1, 4, -1)] == 0).all()
    router.train()
    with pytest.raises(ValueError, match='eval'):
        measures.block_attention(router, visual, question, mask)
    router.eval()


def test_block_attention_leaves_the_router_untouched(world):
    router, data = world['model'], world['data']
    visual, question, mask = data.batch(np.arange(4))
    before = {k: v.clone() for k, v in router.state_dict().items()}
    with torch.no_grad():
        first = router(visual, question, mask)
    measures.block_attention(router, visual, question, mask)
    assert all(not block._forward_pre_hooks for block in router.blocks)
    with torch.no_grad():
        assert torch.equal(first, router(visual, question, mask))
    assert all(torch.equal(before[k], v) for k, v in router.state_dict().items())


def test_attention_report_masses_are_distributions(world):
    router, data = world['model'], world['data']
    report = measures.attention_report(router, data, np.arange(10), batch_size=4)
    mass = np.array(report['mass'])
    assert mass.shape == (2, 4, 3) and np.allclose(mass.sum(-1), 1.0, atol=1e-5)
    assert np.allclose(np.sum(report['rollout_mass']), 1.0, atol=1e-5)
    assert report['rows'] == 10 and report['visual_tokens'] == 6 * CELLS
    assert (np.array(report['mass_per_token']) >= 0).all()
    # equal results for another batch size
    other = measures.attention_report(router, data, np.arange(10), batch_size=10)
    assert np.allclose(report['mass'], other['mass'], atol=1e-5) and np.allclose(report['rollout_mass'], other['rollout_mass'], atol=1e-5)


def test_pair_analysis_perfect_and_blind_predictions():
    rng = np.random.default_rng(2)
    keys = [b'a'] * 5 + [b'b'] * 4 + [b'c'] * 3 + [b'd']
    d = rng.uniform(0, 1, (len(keys), 7))
    perfect = measures.pair_analysis(d.copy(), d, keys)
    assert perfect['groups'] == 3 and perfect['rows'] == 12
    assert np.allclose(perfect['r2_within'], 1.0) and np.allclose(perfect['correlation_within'], 1.0) and np.allclose(perfect['pred_to_true_within_ratio'], 1.0)
    group_mean = np.stack([d[[i for i, k in enumerate(keys) if k == key]].mean(0) for key in keys])
    blind = measures.pair_analysis(group_mean, d, keys)
    assert np.allclose(blind['pred_to_true_within_ratio'], 0.0) and np.allclose(blind['r2_within'], 0.0, atol=1e-12)
    assert all(np.isnan(blind['correlation_within']))
    assert 0 < np.mean(blind['true_within_share']) < 1
    with pytest.raises(ValueError):
        measures.pair_analysis(d[:3], d[:3], [b'x', b'y', b'z'])


def test_question_lookup_uses_train_means_with_a_global_fallback():
    arrays = make_arrays()
    rows = np.arange(ROWS)
    pred, coverage = measures.question_lookup(arrays, rows)
    d = degradation(arrays['delta'])
    train = np.flatnonzero(arrays['split'] == 0)
    keys = diag_data.question_keys(arrays, rows)
    train_keys = diag_data.question_keys(arrays, train)
    first = keys[0]
    members = [r for r, k in zip(train, train_keys) if k == first]
    assert np.allclose(pred[0], d[members].mean(0))
    unseen = [i for i, k in enumerate(keys) if k not in set(train_keys)]
    assert unseen and np.allclose(pred[unseen[0]], d[train].mean(0))
    assert coverage == pytest.approx(1 - len(unseen) / ROWS)


def test_jsonable_handles_numpy_and_nan():
    value = runtime.jsonable(dict(a=np.arange(3), b=np.float32(1.5), c=[np.nan, np.inf, 2.0], d=(np.int64(1),)))
    assert value == dict(a=[0, 1, 2], b=1.5, c=[None, None, 2.0], d=[1])
    json.dumps(value, allow_nan=False)


def test_run_diagnostics_end_to_end_writes_every_result_and_reuses_them(world, monkeypatch):
    arrays, router = world['arrays'], world['model']
    root = world['path'] / 'out'
    (root / 'prepared').mkdir(parents=True)
    np.save(root / 'prepared' / 'pooled.npy', np.load(world['path'] / 'pooled.npy'))
    meta = dict(world['dataset']['meta'])
    monkeypatch.setattr(runtime, 'check_prepared', lambda folder: dict(identity='run2', meta={}, bytes_equal={}))
    monkeypatch.setattr(runtime, 'check_arrays', lambda a: dict(ok=True))
    monkeypatch.setattr(runtime, 'verify_pooled_sample', lambda folder: None)
    monkeypatch.setattr(runtime, 'load_dataset', lambda folder, verify=True: dict(world['dataset'], meta=meta))
    monkeypatch.setattr(diag_model, 'PARAMETERS', sum(p.numel() for p in router.parameters()))
    checkpoints = world['path'] / 'checkpoints'
    rows = np.flatnonzero(arrays['split'] == 2)
    for loss in config.LOSSES:
        (checkpoints / loss).mkdir(parents=True)
        save_checkpoint(checkpoints / loss / 'best.pt', router, loss=loss)
        logits = diag_model.predict_logits(router, world['data'], rows)
        np.savez(checkpoints / loss / 'offline_test.npz', rows=rows, logits=logits, d_hat=predict_numpy(logits))
    options = dict(device='cpu', emap_questions=12, ig_rows=3, attention_rows=5, ig_steps=4, perceptual_seeds=2, log=lambda *a: None)
    monkeypatch.setattr(runtime, 'EMAP_FRAME_CHUNK', 2)
    out = runtime.run_diagnostics(root, checkpoints, **options)
    for loss in config.LOSSES:
        for name in ('gate',) + runtime.STEPS:
            assert (out / loss / f'{name}.json').is_file(), (loss, name)
        assert (out / loss / 'emap_grid.npz').is_file()
    table = runtime.summary_table(root)
    assert [r['loss'] for r in table] == list(config.LOSSES)
    assert all(np.isfinite([v for k, v in r.items() if k != 'loss' and v is not None]).all() for r in table)
    first = (out / 'soft_bce' / 'emap.json').stat().st_mtime_ns
    runtime.run_diagnostics(root, checkpoints, **options)                      # resume: nothing recomputed
    assert (out / 'soft_bce' / 'emap.json').stat().st_mtime_ns == first
    with pytest.raises(ValueError, match='another'):
        runtime.run_diagnostics(root, checkpoints, **dict(options, ig_steps=5))
    with pytest.raises(FileNotFoundError):
        runtime.run_diagnostics(root, world['path'], **options)


def test_detail_tables_and_bundle_after_a_run(world, monkeypatch):
    root = world['path'] / 'out2'
    (root / 'prepared').mkdir(parents=True)
    np.save(root / 'prepared' / 'pooled.npy', np.load(world['path'] / 'pooled.npy'))
    arrays, router = world['arrays'], world['model']
    monkeypatch.setattr(runtime, 'check_prepared', lambda folder: dict(identity='run2', meta={}, bytes_equal={}))
    monkeypatch.setattr(runtime, 'check_arrays', lambda a: dict(ok=True))
    monkeypatch.setattr(runtime, 'verify_pooled_sample', lambda folder: None)
    monkeypatch.setattr(runtime, 'load_dataset', lambda folder, verify=True: world['dataset'])
    monkeypatch.setattr(diag_model, 'PARAMETERS', sum(p.numel() for p in router.parameters()))
    monkeypatch.setattr(runtime, 'EMAP_FRAME_CHUNK', 3)
    checkpoints = world['path'] / 'checkpoints2'
    rows = np.flatnonzero(arrays['split'] == 2)
    for loss in config.LOSSES:
        (checkpoints / loss).mkdir(parents=True)
        save_checkpoint(checkpoints / loss / 'best.pt', router, loss=loss)
        logits = diag_model.predict_logits(router, world['data'], rows)
        np.savez(checkpoints / loss / 'offline_test.npz', rows=rows, logits=logits, d_hat=predict_numpy(logits))
    seen = []
    runtime.run_diagnostics(root, checkpoints, device='cpu', emap_questions=10, ig_rows=2, attention_rows=3, ig_steps=4, perceptual_seeds=1,
                            log=lambda *a: None, progress=lambda *a: seen.append(a))
    assert {a[1] for a in seen} == {'emap', 'ig', 'attention'}
    tables = runtime.detail_tables(root)
    assert set(tables) == {'baselines', 'perceptual', 'emap', 'emap_variance', 'ig', 'attention', 'pairs'}
    assert len(tables['ig']) == 14 and len(tables['perceptual']) == 8 and len(tables['emap']) == 20
    assert {r['layer'] for r in tables['attention']} == {0, 1, 'rollout'}
    atomic_json(root / 'run.json', dict(x=1))
    import zipfile
    names = set(zipfile.ZipFile(runtime.make_bundle(root)).namelist())
    assert 'diag/summary.json' in names and 'diag/soft_bce/emap.json' in names and 'run.json' in names
    assert not any(n.startswith('prepared') for n in names)


def test_find_prepared_wants_exactly_one_complete_folder_and_run_diagnostics_can_read_it_in_place(world, monkeypatch, tmp_path):
    mount = tmp_path / 'mount'
    folder = mount / 'nested' / 'prepared'
    folder.mkdir(parents=True)
    with pytest.raises(ValueError, match='found 0'):
        runtime.find_prepared(mount)
    assert runtime.find_prepared(mount, required=False) is None
    for name in runtime.PREPARED_FILES:
        (folder / name).write_bytes(b'x')
    assert runtime.find_prepared(mount) == folder and runtime.find_prepared(folder) == folder
    other = mount / 'second'
    other.mkdir()
    for name in runtime.PREPARED_FILES:
        (other / name).write_bytes(b'x')
    with pytest.raises(ValueError, match='found 2'):
        runtime.find_prepared(mount)
    with pytest.raises(ValueError, match='found 2'):
        runtime.find_prepared(mount, required=False)
    (other / 'pooled.npy').unlink()
    assert runtime.find_prepared(mount) == folder
    # run_diagnostics reads `prepared` where it is and writes only under OUTPUT
    np.save(folder / 'pooled.npy', np.load(world['path'] / 'pooled.npy'))
    seen = []
    monkeypatch.setattr(runtime, 'check_prepared', lambda f: seen.append(Path(f)) or dict(identity='run2', meta={}, bytes_equal={}))
    monkeypatch.setattr(runtime, 'check_arrays', lambda a: dict(ok=True))
    monkeypatch.setattr(runtime, 'verify_pooled_sample', lambda f: None)
    monkeypatch.setattr(runtime, 'load_dataset', lambda f, verify=True: world['dataset'])
    monkeypatch.setattr(diag_model, 'PARAMETERS', sum(p.numel() for p in world['model'].parameters()))
    monkeypatch.setattr(runtime, 'EMAP_FRAME_CHUNK', 3)
    checkpoints, rows = tmp_path / 'ck', np.flatnonzero(world['arrays']['split'] == 2)
    for loss in config.LOSSES:
        (checkpoints / loss).mkdir(parents=True)
        save_checkpoint(checkpoints / loss / 'best.pt', world['model'], loss=loss)
        logits = diag_model.predict_logits(world['model'], world['data'], rows)
        np.savez(checkpoints / loss / 'offline_test.npz', rows=rows, logits=logits, d_hat=predict_numpy(logits))
    out = tmp_path / 'fresh' / 'output'
    runtime.run_diagnostics(out, checkpoints, prepared=folder, device='cpu', emap_questions=10, ig_rows=2, attention_rows=2, ig_steps=2,
                            perceptual_seeds=1, log=lambda *a: None)
    assert seen[0] == folder.resolve() and (out / 'diag' / 'summary.json').is_file() and not (out / 'prepared').exists()
