"""HAWK: token scores against the verbatim official function, head ablation, Eq. 3 and the two-stage pipeline."""
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.test_driving_pruners_integration import PER, VIEWS, Tok, patch_ids, rows_and_features, tiny  # noqa: F401

HEADS_TINY = 4


def official_scores(query_states, key_states, head_weights):
    """Verbatim body of compute_hawk_scores, normalization='l2' (peppery77/HAWK 3af2071, pruning.py:95-127)."""
    head_dim = query_states.shape[-1]
    scores = torch.matmul(query_states, key_states.transpose(2, 3))
    scores = scores / math.sqrt(head_dim)
    scores = scores.mean(dim=2)
    scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    scores = F.normalize(scores, p=2, dim=-1).float()
    weights = head_weights.to(device=scores.device, dtype=torch.float32).view(1, -1, 1)
    return (scores * weights).sum(dim=1).squeeze(0)


def official_keep(visual_scores, keep_count):
    """Selection of select_keep_indices (pruning.py:151-152) for a given count."""
    return torch.topk(visual_scores, k=keep_count, sorted=False).indices.sort().values


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16, torch.float16])
def test_scores_match_official_function(dtype):
    from internvl_driving_pruners.direct import top_k
    from internvl_driving_pruners.hawk import token_scores
    torch.manual_seed(0)
    q, k = torch.randn(16, 11, 128).to(dtype), torch.randn(16, 1536, 128).to(dtype)
    w = torch.rand(16)
    w = w / w.sum()
    ours = token_scores(q, k, w.tolist())
    # The official function on the same (already rounded) Q/K in FP32 is the reference for every storage dtype.
    reference = official_scores(q[None].float(), k[None].float(), w)
    torch.testing.assert_close(ours, reference, atol=1e-6, rtol=1e-5)
    for total in (153, 76):
        assert torch.equal(top_k(ours, total).sort().values, official_keep(reference, total))
    if dtype != torch.float32:  # official arithmetic in the low-precision dtype agrees up to its rounding
        torch.testing.assert_close(ours, official_scores(q[None], k[None], w), atol=2e-3, rtol=0)


def test_fp16_overflow_does_not_zero_the_best_token():
    """In FP16 Q K^T beyond 65504 becomes inf and nan_to_num turns it into 0; FP32 scoring keeps the token first."""
    from internvl_driving_pruners.hawk import token_scores
    q, k = torch.full((1, 1, 128), 30.0).half(), torch.ones(1, 8, 128).half()
    k[0, 5] = 30.0  # 128 * 900 = 115200
    assert int(token_scores(q, k, [1.0]).argmax()) == 5
    assert float(official_scores(q[None], k[None], torch.ones(1))[5]) == 0


def test_eq3_weights_and_split_half():
    from internvl_driving_pruners.hawk import head_weights, split_half
    # drops 1, 6, -1 -> shifted 2, 7, 0 -> /9
    np.testing.assert_allclose(head_weights(80, [79, 74, 81]), [2 / 9, 7 / 9, 0])
    assert head_weights(0.5, [0.4, 0.4]) is None
    rng = np.random.default_rng(0)
    base = np.ones(4000, dtype=bool)
    strong = np.stack([rng.random(4000) > p for p in np.linspace(0, 0.5, 16)])
    assert split_half(base, strong) > 0.95
    assert split_half(base, np.ones((16, 4000), dtype=bool)) is None


def _fused(model, monkeypatch):
    from internvl_benchmark.adapter import fuse_and_compact
    patch_ids(monkeypatch)
    rows, feats = rows_and_features()
    return rows, fuse_and_compact(model, rows, [torch.from_numpy(f) for f in feats], topk=False)


def test_layer0_query_key_are_the_native_projections_without_rope(tiny, monkeypatch):  # noqa: F811
    """Q/K must be what the layer-0 attention computes before rotary embedding, in the same head order."""
    import importlib
    from internvl_driving_pruners.engine import prefill
    from internvl_driving_pruners.hawk import layer0_query_key
    rows, fused = _fused(tiny, monkeypatch)
    attn = tiny.model.layers[0].attention
    module = importlib.import_module(type(attn).__module__)
    native, seen, original = [], {}, module.apply_rotary_pos_emb

    def record(q, k, *args, **kwargs):
        native.append((q, module.repeat_kv(k, attn.num_key_value_groups)))
        return original(q, k, *args, **kwargs)
    monkeypatch.setattr(module, 'apply_rotary_pos_emb', record)

    def grab(ctx):
        seen['out'] = [(ctx.question(r), ctx.visual(r)[0], *layer0_query_key(ctx.model, ctx.hidden[r], ctx.question(r),
                                                                          ctx.visual(r)[0])) for r in range(ctx.batch)]
    prefill(tiny, fused, rows, {0: grab})
    q_all, k_all = native[0]
    for r, (question, visual, q, k) in enumerate(seen['out']):
        assert len(question) == 3 + r and len(visual) == VIEWS * PER
        torch.testing.assert_close(q, q_all[r, :, question])
        torch.testing.assert_close(k, k_all[r, :, visual])


def _reference_ablated_layer(attn, hidden, mask, positions, visual, head):
    """Eager attention written from scratch: softmax over keys with the visual columns of one head removed."""
    import importlib
    module = importlib.import_module(type(attn).__module__)
    b, t, _ = hidden.shape
    g, d, h = attn.num_key_value_groups, attn.head_dim, attn.num_key_value_heads
    packed = attn.wqkv(hidden).view(b, t, h, g + 2, d)
    q = packed[..., :g, :].reshape(b, t, h * g, d).transpose(1, 2)
    k, v = packed[..., -2, :].transpose(1, 2), packed[..., -1, :].transpose(1, 2)
    cos, sin = attn.rotary_emb(v, seq_len=attn._rope_seq_len)
    q, k = module.apply_rotary_pos_emb(q, k, cos, sin, positions)
    k, v = module.repeat_kv(k, g), module.repeat_kv(v, g)
    allowed = (torch.ones(t, t, dtype=torch.bool).tril()[None] & mask.bool()[:, None, :])[:, None].repeat(1, h * g, 1, 1)
    allowed[:, head] &= ~visual[:, None, :]
    logits = (q @ k.transpose(-2, -1)) / math.sqrt(d)
    probs = logits.masked_fill(~allowed, float('-inf')).softmax(-1).nan_to_num(0.0)
    return attn.wo((probs @ v).transpose(1, 2).reshape(b, t, -1))


def test_ablation_hides_visual_columns_of_one_head(tiny, monkeypatch):  # noqa: F811
    from internvl_driving_pruners.engine import initial_state
    from internvl_driving_pruners.hawk import ablate_head
    rows, fused = _fused(tiny, monkeypatch)
    state = initial_state(fused, rows)
    layer = tiny.model.layers[0]
    hidden = layer.attention_norm(fused['inputs_embeds'])
    mask = tiny.model._prepare_decoder_attention_mask(state.mask, hidden.shape[:2], hidden, 0)
    real = state.mask.bool()
    plain = layer.attention(hidden, attention_mask=mask, position_ids=state.positions)[0]
    for head in range(HEADS_TINY):
        with torch.inference_mode(), ablate_head(tiny, rows, 'layer0', head):
            got = layer.attention(hidden, attention_mask=mask, position_ids=state.positions)[0]
        expected = _reference_ablated_layer(layer.attention, hidden, state.mask, state.positions, state.visual >= 0, head)
        torch.testing.assert_close(got[real], expected[real], atol=1e-5, rtol=1e-4)
        assert not torch.allclose(got[real], plain[real], atol=1e-4)


@pytest.mark.parametrize('scope', ['layer0', 'all'])
def test_ablation_scope_cached_decode_and_restore(tiny, scope, monkeypatch):  # noqa: F811
    """Cached decoding under ablation equals a full recomputation; only the scope's layers are wrapped; undone after."""
    from internvl_benchmark.adapter import fuse_and_compact
    from internvl_driving_pruners.engine import decode_step, prefill
    from internvl_driving_pruners.hawk import ablate_head
    patch_ids(monkeypatch)
    rows, feats = rows_and_features()
    features = [torch.from_numpy(f) for f in feats]
    fused = fuse_and_compact(tiny, rows, features, topk=False)
    before = [layer.attention.forward for layer in tiny.model.layers]
    clean = prefill(tiny, fused, rows, {})[0]
    with ablate_head(tiny, rows, scope, 1):
        wrapped = [layer.attention.forward is not f for layer, f in zip(tiny.model.layers, before)]
        logits, caches, segments, layer_segment, _ = prefill(tiny, fused, rows, {})
        first, tokens = logits, []
        for step in range(3):
            token = logits[:, -1].argmax(-1)
            tokens.append(token)
            logits = decode_step(tiny, token[:, None], (fused['original_lengths'] + step)[:, None], caches, segments,
                                 layer_segment)
    assert wrapped == ([True] * 4 if scope == 'all' else [True, False, False, False])
    assert not torch.allclose(first, clean)
    longer = [dict(r, input_ids=r['input_ids'] + t) for r, t in zip(rows, torch.stack(tokens, 1).tolist())]
    with ablate_head(tiny, longer, scope, 1):
        reference = prefill(tiny, fuse_and_compact(tiny, longer, features, topk=False), longer, {})[0]
    torch.testing.assert_close(logits, reference, atol=1e-4, rtol=1e-3)
    assert [layer.attention.forward for layer in tiny.model.layers] == before
    assert torch.equal(prefill(tiny, fused, rows, {})[0], clean)
    with pytest.raises(ValueError):
        with ablate_head(tiny, rows, scope, HEADS_TINY):
            pass


def test_configs():
    from internvl_driving_pruners.config import normalize_config
    assert normalize_config(dict(method='hawk', scope='all', weights='w.json', total_tokens=76))['name'] == 'hawk_all_t0076'
    assert normalize_config(dict(method='hawk_ablation', scope='layer0', head=3))['name'] == 'ablate_layer0_h03'
    for bad in (dict(method='hawk', scope='x', weights='w', total_tokens=76), dict(method='hawk', scope='all', total_tokens=76),
                dict(method='hawk', scope='all', weights='w', total_tokens=0), dict(method='hawk_ablation', scope='all', head=16)):
        with pytest.raises(ValueError):
            normalize_config(bad)


def test_closed_rows_keep_only_closed_answers():
    from internvl_driving_pruners.hawk import closed_rows
    pool = [dict(sample_id=f'val-{i}', question='Is it a car?' if i % 2 else 'What is the moving status of object '
                 '<c1,CAM_BACK,1.0,2.0>?' if i % 4 else 'Describe.', answer='Yes.' if i % 2 else f'text {i}') for i in range(40)]
    rows = closed_rows(pool, 20, 1)
    assert len(rows) == 20 and {r['acc_type'] for r in rows} == {'yes_no', 'moving_status'}
    assert rows == closed_rows(pool, 20, 1)
    with pytest.raises(ValueError, match='exceeds'):
        closed_rows(pool, 31, 1)


def test_build_weights_from_prediction_files(tmp_path, monkeypatch):
    """Exact-match ACC per run -> Eq. 3, plus right/wrong flips; an unfinished scope is skipped or refused."""
    from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, read_json
    from internvl_driving_pruners import hawk, runtime
    rows = [dict(eval_id=i, answer='Yes.') for i in range(10)]
    runtime._init_run(tmp_path, dict(split='val', seed=1, model=dict(m=1), code=runtime.code_identity()),
                      {'inputs.jsonl': rows})

    def save(name, right):
        folder = tmp_path / 'configs' / name
        atomic_jsonl(folder / 'predictions.jsonl', [dict(eval_id=i, prediction='Yes.' if i in right else 'yes') for i in range(10)])
        atomic_json(folder / 'complete.json', dict(predictions_sha256=digest(folder / 'predictions.jsonl')))
        atomic_json(folder / 'batches' / '000000.json', dict(seconds=2.0))
    save('full', range(8))                                                # base 0.8
    for h in range(16):                                                   # head 1: 0.2, head 2: 0.9, others 0.8
        save(hawk.ablation_name('layer0', h), {1: range(2), 2: range(9)}.get(h, range(8)))
    built = hawk.build_weights(tmp_path)
    w = built['layer0']
    assert set(built) == {'layer0'} and not w['flat'] and not w['smoke']
    np.testing.assert_allclose(w['weights'], np.array([.1, .7, 0] + [.1] * 13) / 2.1)
    assert (w['lost'][1], w['gained'][1], w['lost'][2], w['gained'][2]) == (6, 0, 0, 1)
    assert w['seconds'] == dict(base=2.0, ablations=32.0) and read_json(tmp_path / 'weights' / 'layer0.json') == w
    assert hawk.read_weights(tmp_path / 'weights' / 'layer0.json', 'layer0') == w
    with pytest.raises(ValueError, match='not complete'):
        hawk.build_weights(tmp_path, ['all'])


def test_pipeline_weights_then_benchmark(tiny, tmp_path, monkeypatch):  # noqa: F811
    """prepare (weights) -> 1 + 2x4 runs -> weights files -> prepare_benchmark config -> pruned generation."""
    from internvl_benchmark.store import atomic_json, identity, read_json, read_jsonl
    from internvl_driving_pruners import bench, config, data, engine, hawk, runtime
    patch_ids(monkeypatch)
    monkeypatch.setattr(engine, 'EOS', 63)
    monkeypatch.setattr(hawk, 'HEADS', HEADS_TINY)
    rows, feats = rows_and_features(3)
    cache = {i: f.astype(np.float16) for i, f in enumerate(feats)}
    model = dict(name='tiny')

    class Dataset:
        views = 6
        def rows(self, split):
            assert split == 'val'
            return rows

        def file(self, split):
            return 'test.jsonl'
    monkeypatch.setattr(runtime, '_common', lambda *a, **k: (dict(path='m', identity=model), dict(index={})))
    monkeypatch.setattr(runtime, 'cache_fingerprint', lambda cache: 'c')
    monkeypatch.setattr(data, 'make_dataset', lambda name, prepared_input='': Dataset())
    monkeypatch.setattr(data, 'tokenize', lambda rows, *a, **k: rows)
    monkeypatch.setattr(hawk, 'closed_rows', lambda pool, samples, seed: [dict(r, acc_type='yes_no') for r in pool])
    original = bench.run_batch
    monkeypatch.setattr(bench, 'run_batch', lambda *a, **k: original(*a, **dict(k, max_new_tokens=2)))

    def execute(root):
        for name in read_json(root / 'requested.json')['configs']:
            bench.execute_config(root, name, tiny, Tok(), cache, update=lambda **k: None, check=lambda: None)

    with pytest.raises(ValueError, match='test answers'):
        runtime.prepare_hawk_weights(tmp_path / 'w', split='test', samples=3)
    root, _ = runtime.prepare_hawk_weights(tmp_path / 'w', scopes=['layer0'], samples=3, batch_size=2)
    execute(root)
    root, _ = runtime.prepare_hawk_weights(tmp_path / 'w', scopes=['all'], samples=3, batch_size=2)  # scope added later
    execute(root)
    assert len(runtime.completed_configs(root)) == 1 + 2 * HEADS_TINY
    with pytest.raises(ValueError, match='0/0'):  # random model: every answer is wrong for every head
        hawk.build_weights(root)
    built = hawk.build_weights(root, smoke=True)
    assert set(built) == {'layer0', 'all'} and built['all']['flat'] and built['all']['weights'] == [0.25] * 4

    path = root / 'weights' / 'all.json'
    atomic_json(path, dict(read_json(path), weights=[0.1, 0.2, 0.3, 0.4], flat=False, smoke=False))
    import internvl_analysis.inputs as inputs
    monkeypatch.setattr(inputs, 'prepare_test_inputs', lambda *a: rows)
    spec = [dict(method='hawk', scope='all', weights=str(path), total_tokens=t) for t in (153, 76)]
    bench_root, _ = runtime.prepare_benchmark(tmp_path / 'b', configs=spec, batch_size=2)
    execute(bench_root)
    for total in (153, 76):
        saved = read_json(bench_root / 'configs' / f'hawk_all_t{total:04d}' / 'config.json')
        assert saved['weights'] == [0.1, 0.2, 0.3, 0.4] and saved['weights_source']['split'] == 'val'
        for rec, row in zip(read_jsonl(bench_root / 'configs' / saved['name'] / 'predictions.jsonl'), rows):
            assert list(rec['kept_ids']) == ['0'] and len(rec['kept_ids']['0']) == total
            # Reference selection from scratch: embeddings -> norm -> wqkv split -> official functions.
            layer = tiny.model.layers[0]
            a = layer.attention
            embed = tiny.get_input_embeddings()(torch.tensor(row['input_ids']))
            embed[row['image_positions']] = torch.from_numpy(cache[row['feature_index']]).float().flatten(0, 1)
            packed = a.wqkv(layer.attention_norm(embed)).view(len(embed), 2, 4, 8)  # kv heads, g+2, head_dim
            q = packed[:, :, :2].reshape(len(embed), 4, 8).transpose(0, 1)
            k = packed[:, :, 2].transpose(0, 1).repeat_interleave(2, dim=0)
            question = [i for i in range(row['image_positions'][-1] + 1, len(embed) - 1)]
            reference = official_scores(q[None][:, :, question], k[None][:, :, row['image_positions']],
                                        torch.tensor(saved['weights']))
            assert rec['kept_ids']['0'] == official_keep(reference, total).tolist()
    # Guards: other model, wrong scope, smoke weights on the full split.
    atomic_json(path, dict(read_json(path), smoke=True))
    with pytest.raises(ValueError, match='smoke run'):
        runtime.prepare_benchmark(tmp_path / 'b2', configs=spec, batch_size=2)
    atomic_json(path, dict(read_json(path), smoke=False, model=identity(dict(name='other'))))
    with pytest.raises(ValueError, match='different model'):
        runtime.prepare_benchmark(tmp_path / 'b3', configs=spec, batch_size=2)
    with pytest.raises(ValueError, match='scope'):
        hawk.read_weights(path, 'layer0')


@pytest.mark.parametrize('scopes', [('layer0', 'all'), ('all',)])
def test_figure_cell_draws_ratio_and_interval(tmp_path, scopes):
    """The notebook's figure cell runs on the weights files alone; ratios and intervals match a direct computation."""
    import matplotlib
    matplotlib.use('Agg')
    from internvl_benchmark.store import atomic_json
    from scripts.build_internvl_driving_pruners_notebooks import HAWK_FIGURE
    rng = np.random.default_rng(0)
    base = rng.random(500) < 0.8
    flips = {s: rng.random((16, 500)) < 0.1 for s in scopes}
    for s in scopes:
        ablated = base ^ flips[s]
        atomic_json(tmp_path / 'weights' / f'{s}.json', dict(
            scope=s, questions=500, base_acc=base.mean(), ablated_acc=ablated.mean(1).tolist(), smoke=False,
            lost=(base & ~ablated).sum(1).tolist(), gained=(~base & ablated).sum(1).tolist(), weights=[1 / 16] * 16))
    space = dict(ROOT=tmp_path, display=lambda *_: None)
    exec(HAWK_FIGURE, space)
    ratio, half = space['effect'](space['RECORDS'][scopes[-1]])
    ablated = base ^ flips[scopes[-1]]
    paired = ablated.astype(float) - base
    np.testing.assert_allclose(ratio, ablated.mean(1) / base.mean())
    np.testing.assert_allclose(half, 1.96 * paired.std(1) / np.sqrt(500) / base.mean())
    assert len(space['fig'].axes) == 2 * len(scopes)
    assert (tmp_path / 'figures' / 'head_effect.png').stat().st_size > 0 and (tmp_path / 'figures' / 'head_effect.pdf').exists()
