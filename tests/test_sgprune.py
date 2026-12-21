"""CPU tests for the SGPrune adaptation (internvl_sgprune)."""
import math
import urllib.request

import numpy as np
import pytest
import torch

REVISION = '573169ee54df216786bb9a189e9a32a060a008cf'
BASE_URL = f'https://huggingface.co/OpenGVLab/InternVL2_5-2B/resolve/{REVISION}/'


@pytest.fixture(scope='module')
def native_dir(tmp_path_factory):
    p = tmp_path_factory.mktemp('sgprune_native')
    for name in ('modeling_internlm2.py', 'configuration_internlm2.py'):
        (p / name).write_bytes(urllib.request.urlopen(BASE_URL + name, timeout=60).read())
    return p


@pytest.fixture(scope='module')
def internlm(native_dir):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    model = get_class_from_dynamic_module('modeling_internlm2.InternLM2ForCausalLM', str(native_dir))
    cfg = get_class_from_dynamic_module('configuration_internlm2.InternLM2Config', str(native_dir))
    return model, cfg


@pytest.fixture(scope='module')
def real_geometry_attention(internlm):
    """One attention module with the real 2B geometry (rope_theta=1e6, dynamic x2, 16/8 heads)."""
    import importlib
    model_cls, cfg_cls = internlm
    module = importlib.import_module(model_cls.__module__)
    cfg = cfg_cls(vocab_size=64, hidden_size=2048, intermediate_size=64, num_hidden_layers=1,
                  num_attention_heads=16, num_key_value_heads=8, max_position_embeddings=32768,
                  rope_theta=1000000, rope_scaling={'type': 'dynamic', 'factor': 2.0})
    return module.InternLM2Attention(cfg)


# ----------------------------------------------------------------------------- config

def test_config_constants():
    from internvl_sgprune import config as c
    assert (c.LAYER, c.TOP_HEADS, c.NUM_HEADS, c.HEAD_DIM) == (17, 12, 16, 128)
    assert c.VISUAL_TOKENS == 1536 == c.CAMERAS * c.TOKENS_PER_CAM
    assert (c.K, c.BETA, c.TOP_M, c.SUBSPACE_DIM, c.CALIB_PAIRS) == (64, 2.0, 50, 64, 5000)
    assert c.TEST_COUNT == 16817 and c.TRAIN_FRAMES == 3673 and c.TRAIN_COUNT == 341381
    assert 'post-projector' in c.__doc__ and 'pre-projector' in c.__doc__


# ----------------------------------------------------------------------------- RoPE bias (Eq. 3)

def test_rope_pi_table_matches_closed_form_real_geometry(real_geometry_attention):
    from internvl_sgprune.rope_bias import rope_pi_table, pi_stats
    table = rope_pi_table(real_geometry_attention, 2048)
    assert table.shape == (2049,) and table.dtype == torch.float32
    assert table[0].item() == pytest.approx(math.sqrt(128), rel=1e-6)
    d = 128
    inv = 1.0 / (1e6 ** (np.arange(0, d, 2) / d))
    expected = 2 * np.cos(np.outer(np.arange(2049), inv)).sum(1) / math.sqrt(d)
    np.testing.assert_allclose(table.numpy(), expected, rtol=1e-4, atol=1e-4)
    stats = pi_stats(table)
    assert stats['min'] == pytest.approx(3.1418, abs=1e-3)
    assert stats['max'] == pytest.approx(11.3137, abs=1e-3)
    assert stats['frac_le_zero'] == 0.0


def test_pi_for_uses_absolute_relative_distance():
    from internvl_sgprune.rope_bias import pi_for
    table = torch.arange(10, dtype=torch.float32)
    q = torch.tensor([5, 7])
    k = torch.tensor([1, 4, 8])
    out = pi_for(table, q, k)
    assert out.shape == (2, 3)
    assert out.tolist() == [[4, 1, 3], [6, 3, 1]]
    with pytest.raises(ValueError):
        pi_for(table, torch.tensor([20]), torch.tensor([0]))


def test_correct_attention_never_nan_inf_or_sign_flip():
    from internvl_sgprune.rope_bias import correct_attention, pi_stats
    attn = torch.rand(4, 3, 5)
    pi = torch.tensor([[2.0, 1.0, 0.0, -1.0, 1e-12]] * 3)
    out = correct_attention(attn, pi, floor=1e-6)
    assert torch.isfinite(out).all() and (out >= 0).all()
    torch.testing.assert_close(out[..., 0], attn[..., 0] / 2.0)
    torch.testing.assert_close(out[..., 2], attn[..., 2] / 1e-6)
    stats = pi_stats(pi, floor=1e-6)
    assert stats['frac_le_zero'] == pytest.approx(2 / 5)
    assert stats['frac_below_floor'] == pytest.approx(3 / 5)
    assert set(stats) >= {'min', 'max', 'frac_le_zero', 'frac_below_floor', 'p01', 'p50', 'p99'}


# ----------------------------------------------------------------------------- text filter (Eq. 1-2)

def test_select_text_tokens_matches_hand_computation():
    from internvl_sgprune.subspace import select_text_tokens
    g = torch.Generator().manual_seed(0)
    z = torch.randn(7, 5, generator=g)
    t = torch.randn(4, 5, generator=g)
    keep, a, fallback = select_text_tokens(z, t)
    probs = torch.softmax(z.double() @ t.double().T, dim=1)
    expected = probs.mean(0)
    np.testing.assert_allclose(a.numpy(), expected.numpy(), rtol=1e-5, atol=1e-6)
    assert keep.tolist() == [j for j in range(4) if expected[j] > expected.mean()]
    assert not fallback and a.sum().item() == pytest.approx(1.0, abs=1e-5)


def test_select_text_tokens_all_equal_falls_back_to_every_candidate():
    from internvl_sgprune.subspace import select_text_tokens
    z = torch.randn(6, 4)
    t = torch.zeros(3, 4)
    keep, a, fallback = select_text_tokens(z, t)
    assert keep.tolist() == [0, 1, 2] and fallback


def test_select_text_tokens_is_numerically_stable_for_large_logits():
    from internvl_sgprune.subspace import select_text_tokens
    z = torch.full((4, 3), 300.0)
    t = torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [0.5, 0.5, 0.5]])
    keep, a, fallback = select_text_tokens(z, t)
    assert torch.isfinite(a).all() and keep.tolist() == [1]


# ----------------------------------------------------------------------------- head/token scoring (Eq. 4-6)

def test_score_visual_tokens_head_selection_and_top_m():
    from internvl_sgprune.subspace import score_visual_tokens
    H, R, V = 6, 3, 12
    attn = torch.zeros(H, R, V)
    attn[1, :, 3] = 5.0   # head 1: biggest total
    attn[4, :, 9] = 4.0   # head 4: second
    attn[2, :, 0] = 1.0   # head 2: third (dropped when top_heads=2)
    out = score_visual_tokens(attn, top_heads=2, top_m=2, cameras=2)
    assert sorted(out['heads'].tolist()) == [1, 4]
    expected = (attn[[1, 4]].sum((0, 1))) / (2 * R)
    torch.testing.assert_close(out['scores'], expected)
    # camera 0 = tokens 0..5 -> {3, then tie among zeros: any}; camera 1 = 6..11 -> {9, ...}
    assert out['indices'].shape == (2, 2)
    assert 3 in out['indices'][0].tolist() and 9 in out['indices'][1].tolist()
    assert (out['indices'][0] < 6).all() and (out['indices'][1] >= 6).all()


def test_score_visual_tokens_is_per_head_not_averaged_first():
    from internvl_sgprune.subspace import score_visual_tokens
    # Head 0 peaks on token 0, head 1 peaks on token 5. Averaging heads first would
    # tie both; selecting heads first must keep only the stronger head.
    attn = torch.zeros(2, 1, 6)
    attn[0, 0, 0] = 2.0
    attn[1, 0, 5] = 1.0
    out = score_visual_tokens(attn, top_heads=1, top_m=1, cameras=1)
    assert out['heads'].tolist() == [0] and out['indices'].tolist() == [[0]]


# ----------------------------------------------------------------------------- streaming PCA (Eq. 8-10)

def _projector(u):
    return u.T @ u


def _structured(n, d, seed):
    rng = np.random.default_rng(seed)
    scales = np.concatenate([np.array([10, 6, 4, 2.5]), np.full(d - 4, 0.1)])
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return (rng.standard_normal((n, d)) * scales) @ q.T + rng.standard_normal(d) * 3


def test_streaming_pca_matches_svd_in_chunks_and_shard_merge():
    from internvl_sgprune.subspace import StreamingPCA
    d, c = 12, 3
    x0, x1 = _structured(300, d, 1), _structured(220, d, 2)
    full = np.concatenate([x0, x1])
    _, _, vt = np.linalg.svd(full - full.mean(0), full_matrices=False)
    expected = _projector(vt[:c])

    chunked = StreamingPCA(cameras=1, dim=d)
    for part in np.array_split(full, 3):
        chunked.update(0, part)
    basis = chunked.finalize(c)
    assert basis['U'].shape == (1, c, d)
    np.testing.assert_allclose(_projector(basis['U'][0].astype(np.float64)), expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(basis['U'][0] @ basis['U'][0].T, np.eye(c), atol=1e-5)

    a, b = StreamingPCA(1, d), StreamingPCA(1, d)
    a.update(0, x0)
    b.update(0, x1)
    a.merge(b)
    merged = a.finalize(c)
    np.testing.assert_allclose(merged['U'], basis['U'], atol=1e-5)
    np.testing.assert_allclose(merged['mean'][0], full.mean(0), atol=1e-9)
    s = np.linalg.svd(full - full.mean(0), compute_uv=False)
    np.testing.assert_allclose(merged['explained_variance_ratio'][0], (s ** 2 / (s ** 2).sum())[:c], rtol=1e-6)


def test_streaming_pca_npz_roundtrip_and_validation(tmp_path):
    from internvl_sgprune.subspace import StreamingPCA
    pca = StreamingPCA(2, 5)
    pca.update(0, np.random.default_rng(0).standard_normal((9, 5)))
    pca.update(1, np.random.default_rng(1).standard_normal((7, 5)))
    path = tmp_path / 'shard.npz'
    pca.save(path, extra=dict(rows=16))
    loaded = StreamingPCA.load(path)
    assert loaded.count.tolist() == [9, 7]
    np.testing.assert_array_equal(loaded.sum_xxT, pca.sum_xxT)
    with pytest.raises(ValueError):
        pca.merge(StreamingPCA(2, 6))
    with pytest.raises(ValueError):
        StreamingPCA(1, 5).finalize(2)       # no data
    with pytest.raises(ValueError):
        pca.finalize(8)                       # more components than dims


# ----------------------------------------------------------------------------- Algorithm 2 (Eq. 11-16)

def _frame(d=24, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((6, 256, d)).astype(np.float32)


def _basis(d=24, c=4, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(6):
        q, _ = np.linalg.qr(rng.standard_normal((d, c)))
        out.append(q.T)
    return np.stack(out).astype(np.float32)


def _literal_algorithm_2(frame, basis, k, beta, eps=1e-6):
    """Paper text, evaluated literally: Eq. 11, 12, 13, then Eq. 14-15 from scratch each step."""
    f = frame.reshape(-1, frame.shape[-1]).astype(np.float64)
    view = np.repeat(np.arange(6), 256)
    e = np.array([np.linalg.norm(basis[view[q]].astype(np.float64) @ f[q]) / max(np.linalg.norm(f[q]), eps)
                  for q in range(len(f))])
    order = np.argsort(e, kind='stable')
    rank = np.empty(len(f))
    rank[order] = np.arange(len(f))
    g = np.exp(beta * (rank / (len(f) - 1) - 0.5))

    def cos(a, b):
        return f[a] @ f[b] / (max(np.linalg.norm(f[a]), eps) * max(np.linalg.norm(f[b]), eps))
    chosen = [int(np.argmax(g))]
    while len(chosen) < k:
        best, best_score = None, -np.inf
        for q in range(len(f)):
            if q in chosen:
                continue
            d = min(1.0 - cos(q, s) for s in chosen)
            if g[q] * d > best_score:
                best, best_score = q, g[q] * d
        chosen.append(best)
    return np.array(sorted(chosen)), g, e


def test_rank_weights_range_and_monotone():
    from internvl_sgprune.pruner import rank_weights
    e = np.array([0.5, 0.1, 0.9, 0.3])
    g = rank_weights(e, beta=2.0)
    ranks = np.array([2, 0, 3, 1])
    np.testing.assert_allclose(g, np.exp(2.0 * (ranks / 3 - 0.5)))
    assert g.min() == pytest.approx(math.exp(-1.0)) and g.max() == pytest.approx(math.e)


def test_subspace_relevance_in_unit_interval_and_eps_floor():
    from internvl_sgprune.pruner import subspace_relevance
    frame, basis = _frame(), _basis()
    e = subspace_relevance(frame, basis)
    assert e.shape == (1536,) and (e >= 0).all() and (e <= 1 + 1e-5).all()
    zero = np.zeros((6, 256, 24), dtype=np.float32)
    assert np.isfinite(subspace_relevance(zero, basis)).all()
    inside = (basis[0].T @ np.ones(4, dtype=np.float32))[None]
    full = np.broadcast_to(inside, (6, 256, 24)).copy()
    assert subspace_relevance(full, basis)[0] == pytest.approx(1.0, abs=1e-5)


def test_numpy_selection_equals_literal_algorithm_text():
    from internvl_sgprune.pruner import select_sgprune_single
    frame, basis = _frame(seed=3), _basis()
    out = select_sgprune_single(frame, basis, k=16, beta=2.0)
    expected, _, _ = _literal_algorithm_2(frame, basis, 16, 2.0)
    assert out['selection'].tolist() == expected.tolist()
    assert out['selection'].dtype == np.uint16
    assert (np.diff(out['selection'].astype(int)) > 0).all()
    assert out['per_view'].sum() == 16 and out['per_view'].shape == (6,)
    np.testing.assert_array_equal(out['per_view'], np.bincount(out['selection'] // 256, minlength=6))


def test_first_token_is_highest_weight_and_beta_zero_is_pure_fps():
    from internvl_sgprune.pruner import select_sgprune_single, subspace_relevance, rank_weights
    frame, basis = _frame(seed=5), _basis()
    g = rank_weights(subspace_relevance(frame, basis), 2.0)
    out = select_sgprune_single(frame, basis, k=8, beta=2.0)
    assert int(np.argmax(g)) in out['selection'].tolist()
    expected, _, _ = _literal_algorithm_2(frame, basis, 8, 0.0)
    assert select_sgprune_single(frame, basis, k=8, beta=0.0)['selection'].tolist() == expected.tolist()


def test_k_64_unique_in_range_and_sums():
    from internvl_sgprune.pruner import select_sgprune_single
    out = select_sgprune_single(_frame(seed=7), _basis(), k=64, beta=2.0)
    sel = out['selection']
    assert sel.shape == (64,) and len(set(sel.tolist())) == 64 and sel.max() < 1536
    assert out['per_view'].sum() == 64


def test_torch_selection_matches_numpy_reference():
    from internvl_sgprune.pruner import select_sgprune_single, select_sgprune_torch
    for seed in (11, 12, 13):
        frame, basis = _frame(seed=seed), _basis(seed=seed + 100)
        ref = select_sgprune_single(frame, basis, k=64, beta=2.0)
        got = select_sgprune_torch(torch.from_numpy(frame), torch.from_numpy(basis), k=64, beta=2.0)
        assert got['selection'].tolist() == ref['selection'].tolist()
        assert got['per_view'].tolist() == ref['per_view'].tolist()


def test_select_frames_and_row_expansion():
    from internvl_sgprune.pruner import select_sgprune_frames, expand_to_rows, view_allocation_stats
    frames = np.stack([_frame(seed=s) for s in (21, 22, 23)]).astype(np.float16)
    basis = _basis()
    out = select_sgprune_frames(lambda i: frames[i], [0, 1, 2], basis, k=16, beta=2.0, use_torch=False)
    assert out['selection'].shape == (3, 16) and out['selection'].dtype == np.uint16
    assert out['per_view'].shape == (3, 6) and out['ms_per_frame'] > 0
    rows = [dict(feature_index=2), dict(feature_index=0), dict(feature_index=2)]
    per_row = expand_to_rows(rows, [0, 1, 2], out['selection'])
    assert per_row.shape == (3, 16)
    np.testing.assert_array_equal(per_row[0], out['selection'][2])
    np.testing.assert_array_equal(per_row[1], out['selection'][0])
    with pytest.raises(KeyError):
        expand_to_rows([dict(feature_index=9)], [0, 1, 2], out['selection'])
    stats = view_allocation_stats(out['per_view'])
    assert len(stats) == 6 and set(stats[0]) == {'mean', 'std', 'min', 'max'}
    assert sum(s['mean'] for s in stats) == pytest.approx(16.0)


# ----------------------------------------------------------------------------- calibration rows

def _train_rows(frames=12, per_frame=lambda f: 3 + f % 4):
    rows = []
    for f in range(frames):
        for q in range(per_frame(f)):
            rows.append(dict(camera_paths={c: f'frame{f}/{c}.jpg' for c in
                                           ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')},
                             question=f'q{f}-{q}', split='train'))
    return rows


def test_select_calibration_rows_covers_every_frame_first_without_duplicates():
    from internvl_sgprune.calibration import select_calibration_rows
    from internvl_benchmark.cache import frame_key
    rows = _train_rows()
    total_frames = len({frame_key(r['camera_paths']) for r in rows})
    chosen = select_calibration_rows(rows, calib_pairs=total_frames + 9, seed=42)
    assert len(chosen) == len(set(chosen)) == total_frames + 9
    first_pass = [frame_key(rows[i]['camera_paths']) for i in chosen[:total_frames]]
    assert len(set(first_pass)) == total_frames           # one row per frame before any frame repeats
    keys = [(frame_key(rows[i]['camera_paths']), rows[i]['question']) for i in chosen]
    assert len(set(keys)) == len(keys)
    assert select_calibration_rows(rows, total_frames + 9, 42) == chosen            # deterministic
    assert select_calibration_rows(rows, total_frames + 9, 43) != chosen            # seed matters


def test_select_calibration_rows_small_budget_and_errors():
    from internvl_sgprune.calibration import select_calibration_rows
    from internvl_benchmark.cache import frame_key
    rows = _train_rows()
    few = select_calibration_rows(rows, calib_pairs=5, seed=1)
    assert len(few) == 5 and len({frame_key(rows[i]['camera_paths']) for i in few}) == 5
    with pytest.raises(ValueError):
        select_calibration_rows(rows, calib_pairs=len(rows) + 1, seed=1)
    with pytest.raises(ValueError):
        select_calibration_rows(rows + [dict(rows[0], split='val')], calib_pairs=3, seed=1)


def test_tokenize_selected_builds_native_geometry_with_fake_tokenizer():
    from internvl_sgprune.calibration import tokenize_selected
    from internvl_benchmark.cache import frame_key
    rows = _train_rows(frames=3)
    index = {frame_key(r['camera_paths']): n for n, r in enumerate({frame_key(r['camera_paths']): r for r in rows}.values())}

    class Tok:
        def __call__(self, text, add_special_tokens=True, truncation=False):
            ids = [1] + [92546] * 1536 + [5, 6, 7, 2]
            return dict(input_ids=ids)
    out = tokenize_selected(rows, [0, 4], Tok(), lambda q: q, index)
    assert [r['source_index'] for r in out] == [0, 4]
    assert len(out[0]['image_positions']) == 1536 and out[0]['feature_index'] == index[frame_key(rows[0]['camera_paths'])]
    assert out[0]['input_ids'][-1] == 2 and out[1]['source_index'] == 4
    class Bad(Tok):
        def __call__(self, text, **kw):
            return dict(input_ids=[1, 92546, 2])
    with pytest.raises(ValueError):
        tokenize_selected(rows, [0], Bad(), lambda q: q, index)
    with pytest.raises(ValueError):
        tokenize_selected(rows, [0], Tok(), lambda q: q, {})


# ----------------------------------------------------------------------------- per-head observer

@pytest.fixture(scope='module')
def tiny(internlm):
    model_cls, cfg_cls = internlm
    torch.manual_seed(3)
    cfg = cfg_cls(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=128)
    return model_cls(cfg).eval()


def _tiny_batch():
    return dict(input_ids=torch.tensor([[0, 1, 5, 5, 5, 5, 8, 9, 10], [1, 4, 5, 5, 5, 5, 7, 9, 11]]),
                attention_mask=torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1]]),
                position_ids=torch.tensor([[0, 0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7, 8]]))


def test_per_head_observer_matches_eager_attention_oracle(tiny):
    from internvl_sgprune.calibration import PerHeadObserver
    from internvl_sgprune.rope_bias import rope_pi_table, pi_for, correct_attention
    from internvl_sgprune.subspace import score_visual_tokens
    b = _tiny_batch()
    images = [[2, 3, 4, 5], [2, 3, 4, 5]]
    queries = [[7, 8], [7, 8]]
    with torch.inference_mode():
        oracle = tiny.model(input_ids=b['input_ids'], attention_mask=b['attention_mask'], position_ids=b['position_ids'],
                            output_attentions=True, return_dict=True, use_cache=False).attentions
    layer = 1
    with PerHeadObserver(tiny, layer, images, queries, b['attention_mask'], b['position_ids'],
                         top_heads=2, top_m=1, cameras=2, keep_attention=True) as observer:
        with torch.inference_mode():
            observer.run(dict(input_ids=b['input_ids'], attention_mask=b['attention_mask'], position_ids=b['position_ids']))
    table = rope_pi_table(tiny.model.layers[layer].attention, 16)
    for row in range(2):
        raw = oracle[layer][row][:, queries[row]][:, :, images[row]]                  # [H, |R|, |P|] per head
        pos = b['position_ids'][row]
        pi = pi_for(table, pos[queries[row]], pos[images[row]])
        expected = correct_attention(raw, pi)
        torch.testing.assert_close(observer.results[row]['corrected'], expected, atol=1e-5, rtol=1e-4)
        ref = score_visual_tokens(expected, top_heads=2, top_m=1, cameras=2)
        assert observer.results[row]['heads'].tolist() == ref['heads'].tolist()
        assert observer.results[row]['indices'].tolist() == ref['indices'].tolist()
        assert observer.results[row]['indices'].shape == (2, 1)
    assert observer.tracker.count == 2 * 2 * 4 and observer.tracker.le_zero == 0


def test_per_head_observer_stops_after_target_layer_and_cleans_hooks(tiny):
    from internvl_sgprune.calibration import PerHeadObserver
    b = _tiny_batch()
    reached = []
    handle = tiny.model.layers[2].attention.register_forward_pre_hook(lambda m, a, kw: reached.append(1), with_kwargs=True)
    try:
        with PerHeadObserver(tiny, 1, [[2, 3, 4, 5]] * 2, [[7, 8]] * 2, b['attention_mask'], b['position_ids'],
                             top_heads=2, top_m=1, cameras=2) as observer:
            with torch.inference_mode():
                observer.run(dict(input_ids=b['input_ids'], attention_mask=b['attention_mask'], position_ids=b['position_ids']))
        assert not reached
        assert not tiny.model.layers[1].attention.wqkv._forward_hooks
    finally:
        handle.remove()
    with pytest.raises(RuntimeError):
        with PerHeadObserver(tiny, 1, [[2, 3, 4, 5]] * 2, [[7, 8]] * 2, b['attention_mask'], b['position_ids'],
                             top_heads=2, top_m=1, cameras=2) as observer:
            observer.results  # never run -> finishing without a capture must fail loudly
            observer.require_complete()


# ----------------------------------------------------------------------------- calibrator end to end (tiny model)

def _tiny_rows(n, hidden=32, seed=0):
    rng = np.random.default_rng(seed)
    rows, feats = [], []
    for i in range(n):
        ids = [1, 3] + [5] * 8 + [10, 11, 12, 13, 2]
        rows.append(dict(sample_id=f'calib-{i}', input_ids=ids, image_positions=list(range(2, 10)),
                         question_positions=[10, 11, 12], feature_index=i))
        feats.append(rng.standard_normal((2, 4, hidden)).astype(np.float16))
    return rows, feats


@pytest.fixture(scope='module')
def tiny_adapter(internlm):
    from internvl_benchmark.adapter import build_adapter
    model_cls, cfg_cls = internlm
    torch.manual_seed(5)
    cfg = cfg_cls(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=128)
    return build_adapter(model_cls(cfg).eval())


def test_calibrator_accumulates_selected_projected_tokens(tiny_adapter):
    from internvl_sgprune.calibration import Calibrator
    from internvl_sgprune.subspace import StreamingPCA
    rows, feats = _tiny_rows(5)
    pca = StreamingPCA(2, 32)
    cal = Calibrator(tiny_adapter, layer=1, top_heads=2, top_m=2, cameras=2, pca=pca)
    cal.process(rows[:3], feats[:3])
    cal.process(rows[3:], feats[3:])
    assert pca.count.tolist() == [5 * 2, 5 * 2]
    s = cal.stats
    assert s['rows'] == 5 and s['candidates'] == 15 and 5 <= s['retained'] <= 15
    assert s['fallbacks'] >= 0 and len(s['head_hist']) == 4 and sum(s['head_hist']) == 5 * 2
    assert cal.tracker.count > 0
    # collected vectors are real projected tokens of the right camera
    flat = {tuple(np.round(feats[i][c, t].astype(np.float64), 3)) for i in range(5) for c in range(2) for t in range(4)}
    assert pca.sum_x.shape == (2, 32) and np.isfinite(pca.sum_xxT).all()
    fresh = StreamingPCA(2, 32)
    cal2 = Calibrator(tiny_adapter, layer=1, top_heads=2, top_m=2, cameras=2, pca=fresh)
    cal2.process(rows, feats)
    np.testing.assert_allclose(fresh.sum_x, pca.sum_x, atol=1e-4)      # batching/padding does not change the result
    np.testing.assert_allclose(fresh.sum_xxT, pca.sum_xxT, atol=1e-3)


def test_merge_shards_equals_single_pass(tmp_path):
    from internvl_sgprune.calibration import merge_shards
    from internvl_sgprune.subspace import StreamingPCA
    from internvl_sgprune.rope_bias import PiTracker
    rng = np.random.default_rng(0)
    data = [rng.standard_normal((40, 6)) * np.array([5, 3, 1, .5, .2, .1]) for _ in range(2)]
    paths = []
    for r, x in enumerate(data):
        pca = StreamingPCA(1, 6)
        pca.update(0, x)
        tracker = PiTracker()
        tracker.update(torch.tensor([3.0, 4.0 + r]))
        paths.append(pca.save(tmp_path / f'calib_shard{r}.npz',
                              extra=dict(stats_json=__import__('json').dumps(dict(rows=20, candidates=60, retained=30,
                                         fallbacks=1, head_hist=[1, 2, 3, 4], seconds=1.5, tracker=tracker.as_dict())))))
    merged = merge_shards(paths, subspace_dim=2)
    full = StreamingPCA(1, 6)
    full.update(0, np.concatenate(data))
    ref = full.finalize(2)
    np.testing.assert_allclose(merged['basis']['U'], ref['U'], atol=1e-5)
    assert merged['stats']['rows'] == 40 and merged['stats']['head_hist'] == [2, 4, 6, 8]
    assert merged['tracker'].count == 4 and merged['tracker'].max == 5.0


# ----------------------------------------------------------------------------- 2-GPU batch sharding (copied from bias_swap sharded_single)

def test_split_batch_starts_matches_bias_swap_logic():
    from internvl_sgprune.runtime import split_batch_starts
    shards = split_batch_starts(16817, 8, 2)
    flat = shards[0] + shards[1]
    assert flat == list(range(0, 16817, 8)) and len(flat) == 2103
    assert (len(shards[0]), len(shards[1])) == (1051, 1052)
    assert split_batch_starts(10, 8, 1) == [[0, 8]]
    from internvl_bias_swap.runtime import _split_batch_starts as reference
    assert shards == reference(16817, 8, 2)


def _fake_rows(n):
    return [dict(sample_id=f'test-{i}', eval_id=i, question=f'q{i}', answer=f'a{i}', feature_index=i % 3,
                 input_ids=[1, 2, 3], image_positions=[1]) for i in range(n)]


class _FakeReader:
    def __getitem__(self, index):
        return np.zeros((2, 2, 2), dtype=np.float16)


def test_execute_shard_writes_batches_and_resumes(tmp_path):
    from internvl_sgprune.bench_worker import execute_shard
    rows = _fake_rows(20)
    selection = np.arange(20 * 4, dtype=np.uint16).reshape(20, 4)
    calls = []

    def fake_generate(model, tokenizer, batch, projected):
        calls.append([r['eval_id'] for r in batch])
        assert all(r['selection'] == selection[r['eval_id']].tolist() for r in batch)
        return [dict(prediction=f'p{r["eval_id"]}', generated_ids=[1, 2], generated_length=2, stop_reason='eos') for r in batch]
    done = execute_shard(tmp_path, rows=rows, selection=selection, model=None, tokenizer=None, reader=_FakeReader(),
                         batch_size=8, starts=[0, 8], attempt='a1', rank=0, generate_fn=fake_generate)
    assert done == 16 and calls == [list(range(0, 8)), list(range(8, 16))]
    first = sorted((tmp_path / 'benchmark' / 'batches').glob('batch_*.jsonl'))
    assert [p.name for p in first] == ['batch_000000.jsonl', 'batch_000008.jsonl']
    record = __import__('json').loads(first[0].read_text(encoding='utf-8').splitlines()[0])
    assert record['sample_id'] == 'test-0' and record['reference'] == 'a0' and record['prediction'] == 'p0'
    calls.clear()
    done = execute_shard(tmp_path, rows=rows, selection=selection, model=None, tokenizer=None, reader=_FakeReader(),
                         batch_size=8, starts=[0, 8, 16], attempt='a2', rank=0, generate_fn=fake_generate)
    assert done == 20 and calls == [[16, 17, 18, 19]]      # earlier batches were skipped, the tail ran


def _write_batches(root, count, batch_size, rank_of):
    import json
    folder = root / 'benchmark' / 'batches'
    folder.mkdir(parents=True, exist_ok=True)
    for start in range(0, count, batch_size):
        recs = [dict(sample_id=f'test-{i}', eval_id=i, question='q', reference=f'a{i}', prediction=f'p{i}',
                     generated_ids=[1], generated_length=1, stop_reason='eos') for i in range(start, min(start + batch_size, count))]
        (folder / f'batch_{start:06d}.jsonl').write_text('\n'.join(json.dumps(r) for r in reversed(recs)) + '\n', encoding='utf-8')
        (folder / f'batch_{start:06d}.timing.json').write_text(json.dumps(dict(start=start, count=len(recs), elapsed_s=2.0,
                                                                            rank=rank_of(start))), encoding='utf-8')


def _run_json(root, count, batch_size=8):
    import json
    (root / 'run.json').write_text(json.dumps(dict(schema='internvl-sgprune-v1', k=64, beta=2.0, count=count,
                                                   batch_size=batch_size, fingerprint='f')), encoding='utf-8')


def test_build_report_merges_in_eval_order_scores_and_zips(tmp_path):
    from internvl_sgprune.runtime import build_report
    import zipfile
    _run_json(tmp_path, 20)
    _write_batches(tmp_path, 20, 8, lambda s: 0 if s < 8 else 1)
    (tmp_path / 'selection_stats.json').write_text('{}', encoding='utf-8')
    seen = {}

    def score(rows, expected):
        seen['ids'] = [r['eval_id'] for r in rows]
        seen['expected'] = expected
        return dict(metrics={'BLEU-1': 0.5, 'CIDEr': 1.25}, diagnostics={})
    report = build_report(tmp_path, score_fn=score)
    assert seen['ids'] == list(range(20)) and seen['expected'] == 20
    assert report['summary']['metrics']['CIDEr'] == 1.25 and report['summary']['count'] == 20
    assert report['summary']['elapsed_s_by_rank'] == {'0': 2.0 * 1, '1': 2.0 * 2}
    with zipfile.ZipFile(report['zip_path']) as z:
        names = set(z.namelist())
    assert {'predictions.jsonl', 'sgprune_summary.json', 'run.json', 'selection_stats.json'} <= names


def test_build_report_rejects_missing_or_duplicate_rows(tmp_path):
    from internvl_sgprune.runtime import build_report
    _run_json(tmp_path, 20)
    _write_batches(tmp_path, 16, 8, lambda s: 0)
    with pytest.raises((FileNotFoundError, ValueError)):
        build_report(tmp_path, score_fn=lambda rows, n: dict(metrics={}))


# ----------------------------------------------------------------------------- calibration finalize + online selection

def _fake_cache(root, frames, dim, seed=0):
    from internvl_benchmark.cache import _signature
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    np.save(root / 'projected.npy', rng.standard_normal((frames, 6, 256, dim)).astype(np.float16))
    return dict(path=str(root), index={f'k{i}': i for i in range(frames)}, manifest={},
                signatures={'projected.npy': _signature(root / 'projected.npy')})


def test_finalize_calibration_writes_subspaces_and_report(tmp_path):
    import json
    from internvl_sgprune.runtime import finalize_calibration
    from internvl_sgprune.subspace import StreamingPCA
    from internvl_sgprune.rope_bias import PiTracker
    rng = np.random.default_rng(0)
    (tmp_path / 'run.json').write_text(json.dumps(dict(
        schema='internvl-sgprune-v1', layer=1, top_heads=2, top_m=2, subspace_dim=3, calib_pairs=8, seed=1, fingerprint='fp',
        batch_size=8, feature_dim=6, cameras=2)), encoding='utf-8')
    (tmp_path / 'calib_inputs.jsonl').write_text('\n'.join(json.dumps(dict(feature_index=i % 4)) for i in range(8)) + '\n', encoding='utf-8')
    for r in range(2):
        pca = StreamingPCA(2, 6)
        for cam in range(2):
            pca.update(cam, rng.standard_normal((30, 6)) * np.array([4, 3, 2, 1, .5, .1]))
        tracker = PiTracker()
        tracker.update(torch.tensor([3.1, 5.0, 11.3]))
        pca.save(tmp_path / f'calib_shard{r}.npz', extra=dict(stats_json=json.dumps(dict(
            rows=4, candidates=40, retained=16, fallbacks=0, head_hist=[2, 2, 2, 2], seconds=3.0 + r, max_delta=100,
            pi_table=dict(min=3.14, max=11.3, frac_le_zero=0.0), tracker=tracker.as_dict()))))
    report = finalize_calibration(tmp_path)
    data = np.load(tmp_path / 'subspaces.npz')
    assert data['U'].shape == (2, 3, 6) and data['mean'].shape == (2, 6) and data['counts'].tolist() == [60, 60]
    saved = json.loads((tmp_path / 'calibration_report.json').read_text(encoding='utf-8'))
    assert saved['rows'] == 8 and saved['frames_covered'] == 4 and saved['mean_candidates'] == 10.0
    assert saved['rope_pi']['used']['frac_le_zero'] == 0.0 and saved['rope_pi']['table']['min'] == 3.14
    assert saved['fingerprint'] == 'fp' and len(saved['explained_variance_ratio_sum']) == 2
    assert 'post-projector' in saved['feature_space'] and report['rows'] == 8


def test_run_online_selection_end_to_end_with_fake_cache(tmp_path):
    import json
    from internvl_sgprune.runtime import run_online_selection
    from internvl_benchmark.store import atomic_jsonl
    dim = 16
    cache = _fake_cache(tmp_path / 'cache', 3, dim)
    atomic_jsonl(tmp_path / 'inputs.jsonl', [dict(sample_id=f'test-{i}', eval_id=i, feature_index=i % 3) for i in range(7)])
    (tmp_path / 'execution.json').write_text(json.dumps(dict(cache_receipt=cache, model_dir='x')), encoding='utf-8')
    (tmp_path / 'run.json').write_text(json.dumps(dict(schema='internvl-sgprune-v1', k=16, beta=2.0, count=7, eps=1e-6,
                                                       fingerprint='fp', batch_size=8)), encoding='utf-8')
    np.savez(tmp_path / 'subspaces.npz', U=_basis(dim, 4), mean=np.zeros((6, dim)), counts=np.array([9] * 6),
             explained_variance_ratio=np.zeros((6, 4)))
    stats = run_online_selection(tmp_path)
    selection = np.load(tmp_path / 'selection.npy')
    assert selection.shape == (7, 16) and selection.dtype == np.uint16
    assert (np.diff(selection.astype(int), axis=1) > 0).all() and selection.max() < 1536
    np.testing.assert_array_equal(selection[0], selection[3])      # same frame -> same selection
    assert stats['frames'] == 3 and len(stats['view_allocation']) == 6
    saved = json.loads((tmp_path / 'selection_stats.json').read_text(encoding='utf-8'))
    assert saved['k'] == 16 and abs(sum(v['mean'] for v in saved['view_allocation']) - 16) < 1e-9
    again = run_online_selection(tmp_path)                          # reuse is idempotent
    assert again['frames'] == 3


# ----------------------------------------------------------------------------- worker launcher plumbing

def test_launch_workers_runs_stub_workers_with_go_gate(tmp_path, monkeypatch):
    import json
    from internvl_sgprune.runtime import launch_workers
    stubs = tmp_path / 'stubs'
    stubs.mkdir()
    (stubs / 'sgprune_stub_worker.py').write_text('''
import argparse, json, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument('--root'); p.add_argument('--rank', type=int); p.add_argument('--attempt')
a = p.parse_args(); root = Path(a.root)
def w(**kw): (root / f'status_stub_rank{a.rank}.json').write_text(json.dumps(dict(kw, heartbeat=time.time(), rank=a.rank)))
w(state='ready', processed=0)
while not (root / 'go.json').exists(): time.sleep(0.05)
w(state='running', processed=3)
w(state='done', processed=5)
''', encoding='utf-8')
    monkeypatch.setenv('PYTHONPATH', str(stubs))
    work = tmp_path / 'run'
    work.mkdir()
    launch_workers(work, 'sgprune_stub_worker', [0, 1], attempt='x', status_prefix='status_stub', totals={0: 5, 1: 5},
                   go_file=work / 'go.json', env_extra={'CUDA_VISIBLE_DEVICES': ''}, poll_seconds=0.05)
    assert (work / 'go.json').exists()
    assert all(json.loads((work / f'status_stub_rank{r}.json').read_text())['state'] == 'done' for r in (0, 1))


def test_launch_workers_raises_when_a_worker_fails(tmp_path, monkeypatch):
    from internvl_sgprune.runtime import launch_workers
    stubs = tmp_path / 'stubs'
    stubs.mkdir()
    (stubs / 'sgprune_bad_worker.py').write_text('import sys; sys.exit(3)\n', encoding='utf-8')
    monkeypatch.setenv('PYTHONPATH', str(stubs))
    work = tmp_path / 'run'
    work.mkdir()
    with pytest.raises(RuntimeError):
        launch_workers(work, 'sgprune_bad_worker', [0, 1], attempt='x', status_prefix='status_bad', totals={0: 1, 1: 1},
                       poll_seconds=0.05)


# ----------------------------------------------------------------------------- calibration worker core

def test_two_shard_calibration_equals_single_pass(tiny_adapter, tmp_path):
    import json
    from internvl_sgprune.calib_worker import calibrate_rows, save_shard
    from internvl_sgprune.calibration import merge_shards
    rows, feats = _tiny_rows(9, seed=4)

    class Reader:
        def __getitem__(self, i):
            return feats[i]
    kw = dict(layer=1, top_heads=2, top_m=2, cameras=2, feature_dim=32, batch_size=4, fingerprint='fp')
    paths = []
    for rank in (0, 1):
        result = calibrate_rows(tiny_adapter, rows[rank::2], Reader(), **kw)
        paths.append(save_shard(tmp_path / f'calib_shard{rank}.npz', result, rank=rank))
    single = calibrate_rows(tiny_adapter, rows, Reader(), **kw)
    merged = merge_shards(paths, subspace_dim=3)
    ref = single['pca'].finalize(3)
    np.testing.assert_allclose(merged['basis']['mean'], ref['mean'], atol=1e-6)
    np.testing.assert_allclose(np.einsum('cid,cjd->cij', merged['basis']['U'], merged['basis']['U']), np.stack([np.eye(3)] * 2), atol=1e-5)
    projector = lambda u: np.einsum('cid,cie->cde', u, u)
    np.testing.assert_allclose(projector(merged['basis']['U']), projector(ref['U']), atol=1e-4)
    assert merged['stats']['rows'] == 9 and merged['counts'] == [18, 18]
    with np.load(paths[0], allow_pickle=False) as data:
        saved = json.loads(str(data['extra_stats_json']))
    assert saved['fingerprint'] == 'fp' and saved['rank'] == 0 and 'pi_table' in saved and saved['seconds'] >= 0


# ----------------------------------------------------------------------------- train rows + notebook

def test_load_train_rows_checks_hash_split_and_coverage(tmp_path):
    import json
    from internvl_benchmark.cache import _hash, CAMERAS
    from internvl_sgprune.runtime import load_train_rows
    path = tmp_path / 'train.jsonl'
    rows = [dict(camera_paths={c: f'f{f}/{c}.jpg' for c in CAMERAS}, question=f'q{f}{q}', answer='a', sample_id=f'train-{n}', split='train')
            for n, (f, q) in enumerate((f, q) for f in range(3) for q in range(2))]
    path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    digest = _hash(path)
    loaded = load_train_rows(str(tmp_path), expected_hash=digest, expected_count=6, expected_frames=3)
    assert len(loaded) == 6 and set(loaded[0]) == {'camera_paths', 'question', 'sample_id', 'split'}
    with pytest.raises(ValueError):
        load_train_rows(str(path), expected_hash='0' * 64, expected_count=6, expected_frames=3)
    with pytest.raises(ValueError):
        load_train_rows(str(path), expected_hash=digest, expected_count=7, expected_frames=3)
    bad = tmp_path / 'bad'
    bad.mkdir()
    (bad / 'train.jsonl').write_text(json.dumps(dict(rows[0], split='val')) + '\n', encoding='utf-8')
    with pytest.raises(ValueError):
        load_train_rows(str(bad), expected_hash=_hash(bad / 'train.jsonl'), expected_count=1, expected_frames=1)


def _notebook():
    import json
    from pathlib import Path
    return json.loads((Path(__file__).resolve().parent.parent / 'notebooks' / 'kaggle_internvl_sgprune_benchmark.ipynb').read_text(encoding='utf-8'))


def test_notebook_is_valid_parses_and_matches_locked_config():
    import ast
    nb = _notebook()
    assert nb['nbformat'] == 4
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    for source in code:
        ast.parse(source)
    text = '\n'.join(''.join(c['source']) for c in nb['cells'])
    markdown = ''.join(nb['cells'][0]['source'])
    assert 'post-projector' in markdown and 'pre-projector' in markdown and 'tổng trên 6 camera' in markdown
    config = next(s for s in code if s.startswith('# Cell 2'))
    tree = ast.parse(config)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in tree.body
              if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name) and isinstance(t.value, (ast.Constant,))}
    from internvl_sgprune import config as c
    assert (values['LAYER'], values['TOP_HEADS'], values['TOP_M'], values['SUBSPACE_DIM'], values['CALIB_PAIRS'],
            values['K'], values['BETA'], values['BATCH_SIZE']) == (c.LAYER, c.TOP_HEADS, c.TOP_M, c.SUBSPACE_DIM, c.CALIB_PAIRS,
                                                                    c.K, c.BETA, c.BATCH_SIZE)
    assert values['PROJECTED_CACHE_INPUT'] == c.PROJECTED_CACHE_INPUT and values['ADAPTER_REPO'] == c.ADAPTER_REPO
    assert values['ADAPTER_REVISION'] == 'main'
    for name in ('prepare_run', 'run_calibration', 'run_online_selection', 'run_benchmark'):
        assert name in text
    assert 'internvl_bias_swap' not in text
    assert not any('print' in line and ('HF_TOKEN' in line or '_tok' in line) for line in text.splitlines())
    assert all(not c_['outputs'] for c_ in nb['cells'] if c_['cell_type'] == 'code')
