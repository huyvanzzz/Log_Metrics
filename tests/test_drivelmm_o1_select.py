"""Sum32 / MAP-QCTS / Prune2Drive on DriveLMM-o1 (package drivelmm_o1_select). CPU only, tiny model."""
import json
import math

import numpy as np
import pytest
import torch

from tests.conftest import make_samples
from tests.test_drivelmm_o1_prune import VIS, cached_equals_recompute, quiet, read_lines, run_setup, session_for, tiny_llm, tiny_rows

SCORES_T = dict(name='scores_t', family='scores', score='sum32', keep=10, before=0)
TFPS_T = dict(name='tfps_t', family='tfps', keep=12, before=1, views=[2, 3, 2, 2, 2, 1])


# ------------------------------------------------------------------ config

def test_four_fixed_configs():
    from drivelmm_o1_select import config
    assert [c['name'] for c in config.CONFIGS] == ['sum32_76', 'qcts_76', 'prune2drive_153', 'prune2drive_76']
    assert [(c['family'], c['keep'], c['before']) for c in config.CONFIGS] == [
        ('scores', 76, 0), ('scores', 76, 0), ('tfps', 153, 1), ('tfps', 76, 1)]
    assert config.REFERENCE_QUESTION == 'What is shown in these images?'
    with pytest.raises(ValueError, match='Unknown configuration'):
        config.method_config('nope')


def test_view_counts_from_the_author_ratios():
    from drivelmm_o1_select import config
    assert config.view_counts(153) == [16, 58, 26, 16, 26, 11]
    assert config.view_counts(76) == [8, 29, 13, 8, 13, 5]
    for name in ('prune2drive_153', 'prune2drive_76'):
        method = config.method_config(name)
        assert method['views'] == config.view_counts(method['keep']) and sum(method['views']) == method['keep']


# ------------------------------------------------------------------ scores

def random_attention(n=7, layers=5, visual=24, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.gamma(0.3, 1.0, (n, layers, visual)).astype(np.float32)
    return a / (a.sum(-1, keepdims=True) * 3).astype(np.float32)


def test_sum_layers_is_the_plain_sum_over_layers_without_normalisation():
    from drivelmm_o1_select import scores
    a = random_attention()
    expected = [[math.fsum(float(a[n, l, v]) for l in range(5)) for v in range(24)] for n in range(7)]
    np.testing.assert_allclose(scores.sum_layers(a), np.asarray(expected, np.float32), rtol=1e-7)


def test_top_k_is_stable_and_in_visual_order():
    from drivelmm_o1_select import scores
    values = np.array([[1, 5, 5, 0, 7, 5], [0, 0, 0, 0, 0, 0]], np.float32)
    assert scores.top_k(values, 3).tolist() == [[1, 2, 4], [0, 1, 2]]
    with pytest.raises(ValueError):
        scores.top_k(values, 7)


def brute_js(p, q):
    p, q = [x / sum(p) for x in p], [x / sum(q) for x in q]
    m = [(a + b) / 2 for a, b in zip(p, q)]
    kl = lambda x: sum(a * math.log(a / b) for a, b in zip(x, m) if a > 0)
    return (kl(p) + kl(q)) / 2


def test_qcts_picks_the_layer_with_the_largest_js_and_its_normalised_attention():
    from drivelmm_o1_select import scores
    a, ref = random_attention(seed=1), random_attention(n=3, seed=2)
    slots = np.array([0, 1, 2, 0, 1, 2, 0])
    layer, p, js = scores.qcts(a, ref, slots)
    for n in range(7):
        per_layer = [brute_js(a[n, l].astype(float).tolist(), ref[slots[n], l].astype(float).tolist()) for l in range(5)]
        assert layer[n] == int(np.argmax(per_layer))
        assert js[n] == pytest.approx(max(per_layer), rel=1e-9)
        expected = a[n, layer[n]].astype(np.float64)
        np.testing.assert_allclose(p[n], (expected / expected.sum()).astype(np.float32), rtol=1e-6)


def test_load_attention_rejects_wrong_shape_empty_rows_and_nan(tmp_path):
    from drivelmm_o1_select import scores
    for name, bad in [('shape', random_attention()[:, :, :10]),
                      ('empty', np.where(np.arange(7)[:, None, None] == 2, 0, random_attention()).astype(np.float32)),
                      ('nan', np.where(random_attention() > 0.05, np.nan, random_attention()).astype(np.float32))]:
        np.save(tmp_path / f'{name}.npy', bad)
        with pytest.raises(ValueError):
            scores.load_attention(tmp_path / f'{name}.npy', layers=5, visual=24)


# ------------------------------------------------------------------ T-FPS

def author_fps(features, count, first):
    """farway_point_sampling_backup of the author's DriveLMM-o1 modeling file (Prune2Drive issue #3), first index given."""
    normalized = torch.nn.functional.normalize(features, p=2, dim=-1)
    cosine = 1.0 - torch.mm(normalized, normalized.t())
    s = [first]
    for _ in range(1, count):
        s.append(int(torch.argmax(torch.min(cosine[s, :], dim=0).values)))
    return s


def clustered(groups=6, tokens=32, hidden=16, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(groups, tokens, 5, generator=g) @ torch.randn(5, hidden, generator=g) + 0.3 * torch.randn(groups, tokens, hidden, generator=g)


def test_tfps_matches_the_authors_function_for_every_view():
    from drivelmm_o1_select.tfps import farthest_point_sampling
    x, counts, first = clustered(), [1, 5, 12, 3, 8, 2], [0, 31, 7, 7, 15, 3]
    picked = farthest_point_sampling(x, counts, torch.tensor(first))
    for g in range(6):
        assert picked[g].tolist() == author_fps(x[g], counts[g], first[g])


def test_tfps_never_repeats_a_token_even_when_all_are_identical():
    from drivelmm_o1_select.tfps import farthest_point_sampling
    picked = farthest_point_sampling(torch.ones(2, 8, 4), [8, 3], torch.tensor([5, 1]))
    assert sorted(picked[0].tolist()) == list(range(8)) and len(set(picked[1].tolist())) == 3


def test_first_token_depends_only_on_seed_row_and_view():
    from drivelmm_o1_select.tfps import first_tokens
    a = first_tokens([3, 9], views=6, tokens_per_view=256, seed=0)
    assert a.shape == (12,) and a[6:].tolist() == first_tokens([9], 6, 256, 0).tolist()
    assert a.tolist() != first_tokens([3, 9], 6, 256, 1).tolist() and all(0 <= v < 256 for v in a.tolist())


def test_select_views_keeps_the_per_view_counts_and_does_not_depend_on_the_batch():
    from drivelmm_o1_select.tfps import select_views
    features = clustered(groups=2, tokens=24, seed=5)
    both = select_views(features, [4, 11], [2, 3, 2, 2, 2, 1], seed=0)
    for i, row in enumerate([4, 11]):
        assert select_views(features[i:i + 1], [row], [2, 3, 2, 2, 2, 1], seed=0).tolist() == both[i:i + 1].tolist()
        ids = both[i].tolist()
        assert ids == sorted(ids) and [sum(v // 4 == c for v in ids) for c in range(6)] == [2, 3, 2, 2, 2, 1]


# ------------------------------------------------------------------ session

def rows_for(method, seed=0):
    rows, features = tiny_rows(seed=seed)
    g = torch.Generator().manual_seed(7)
    for i, row in enumerate(rows):
        row['row'] = 10 + i
        row['selected'] = sorted(torch.randperm(VIS, generator=g)[:10].tolist())
    return rows, features


def select_session(model, method, rows, new=5):
    from drivelmm_o1_select.session import SelectionSession
    return SelectionSession(model, method, batch_capacity=len(rows), max_prompt_length=max(len(r['input_ids']) for r in rows),
                            max_new_tokens=new, visual_tokens=VIS)


@pytest.mark.parametrize('method,counts', [(SCORES_T, [10, 10, 10, 10]), (TFPS_T, [24, 12, 12, 12])], ids=['scores', 'tfps'])
def test_cached_decode_equals_uncached_recompute(method, counts):
    rows, features = rows_for(method)
    session = select_session(tiny_llm(), method, rows)
    width = max(len(r['input_ids']) for r in rows)
    past = cached_equals_recompute(session, rows, features)
    assert session.layer_counts == counts
    assert [p[0].shape[-2] for p in past] == [width - VIS + n for n in counts]
    kept = session.stages[str(method['before'])]
    assert kept.shape == (4, method['keep'])
    if method['family'] == 'scores':
        assert kept.tolist() == [r['selected'] for r in rows]
    session.close()


def test_tfps_selects_on_the_hidden_states_entering_the_cut_layer():
    from drivelmm_o1_select.tfps import select_views
    rows, features = rows_for(TFPS_T)
    session = select_session(tiny_llm(), TFPS_T, rows)
    session.prefill(rows, features)
    kept = session.stages['1']
    # independent: run an identical model without pruning and select on the output of layer 0
    state_session = select_session(tiny_llm(), SCORES_T, rows)
    captured = {}
    handle = state_session.model.model.layers[0].register_forward_hook(lambda m, a, out: captured.update(h=out[0].clone()))
    state_session.prefill(rows, features, disable_pruning=True, use_cache=False)
    handle.remove()
    width = captured['h'].shape[1]
    image = torch.stack([torch.arange(VIS) + width - len(r['input_ids']) + r['image_positions'][0] for r in rows])
    visual = captured['h'].gather(1, image[..., None].expand(-1, -1, captured['h'].shape[-1]))
    assert kept.tolist() == select_views(visual, [r['row'] for r in rows], TFPS_T['views'], seed=0).tolist()
    state_session.close()
    session.close()


@pytest.mark.parametrize('method', [SCORES_T, TFPS_T], ids=['scores', 'tfps'])
def test_left_padded_batch_equals_each_row_alone(method):
    rows, features = rows_for(method)
    session = select_session(tiny_llm(), method, rows)
    batched, _ = session.prefill(rows, features)
    kept = session.stages[str(method['before'])].clone()
    token = batched[:, -1].argmax(-1, keepdim=True)
    step = session.decode(token)
    for i in range(4):
        single, _ = session.prefill(rows[i:i + 1], features[i:i + 1])
        torch.testing.assert_close(batched[i:i + 1], single, atol=1e-5, rtol=1e-5)
        assert session.stages[str(method['before'])].tolist() == kept[i:i + 1].tolist()
        torch.testing.assert_close(step[i:i + 1], session.decode(token[i:i + 1]), atol=1e-5, rtol=1e-5)
    session.close()


@pytest.mark.parametrize('method', [SCORES_T, TFPS_T], ids=['scores', 'tfps'])
def test_kept_tokens_keep_their_original_positions(method, monkeypatch):
    import drivelmm_o1_prune.engine as engine
    rows, features = rows_for(method)
    seen = []
    original = engine._compact

    def spy(state, selected, total):
        result = original(state, selected, total)
        seen.append((state, result))
        return result

    monkeypatch.setattr(engine, '_compact', spy)
    session = select_session(tiny_llm(), method, rows)
    session.prefill(rows, features)
    (before, after), = seen
    for i in range(4):
        kept = after['valid'][i]
        expected = before['pos'][i][before['valid'][i] & ((before['image'][i] < 0) | torch.isin(before['image'][i], session.stages[str(method['before'])][i]))]
        assert after['pos'][i][kept].tolist() == expected.tolist()
    session.close()


def test_session_rejects_bad_selections_and_close_restores_the_model():
    from drivelmm_o1 import attention
    from drivelmm_o1_prune.engine import fuse
    rows, features = rows_for(SCORES_T)
    model = tiny_llm()
    session = select_session(model, SCORES_T, rows)
    bad = [dict(r) for r in rows]
    bad[1]['selected'] = [0] * 10
    with pytest.raises(ValueError, match='selection'):
        session.prefill(bad, features)
    session.close()
    assert 'forward' not in model.__dict__ and not model.model.layers[0]._forward_hooks
    assert all(layer.attention.forward.__func__ is attention._forward for layer in model.model.layers)
    tfps = select_session(model, TFPS_T, rows)
    assert model.model.layers[0]._forward_hooks
    tfps.close()
    assert not model.model.layers[0]._forward_hooks


# ------------------------------------------------------------------ runner / reference

def tiny_method(name):
    return dict(SCORES_T, keep=8) if name == 'scores' else dict(TFPS_T, keep=8, views=[1, 3, 1, 1, 1, 1])


@pytest.mark.parametrize('family', ['scores', 'tfps'])
def test_run_writes_predictions_resumes_and_has_no_code_hash(tiny_model, tokenizer, tmp_path, family):
    from drivelmm_o1.judge import read_predictions
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1_select.runner import run
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    method = tiny_method(family)
    selected = np.tile(np.arange(8, dtype=np.uint16) * 3, (len(samples), 1)) if family == 'scores' else None
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        whole = run(engine, source, samples, method, tmp_path / 'whole', 2, monitor, selected=selected, log=quiet)
        part = run(engine, source, samples, method, tmp_path / 'part', 2, monitor, selected=selected, log=quiet, max_batches=1)
        assert len(part.done) == 2
        part = run(engine, source, samples, method, tmp_path / 'part', 2, monitor, selected=selected, log=quiet)
    finally:
        monitor.stop()
    assert part.answers() == whole.answers() and len(part.done) == len(samples)
    assert read_predictions(tmp_path / 'whole') == whole.answers()
    stages = read_lines(tmp_path / 'whole' / 'stages.jsonl')
    assert all(s['stages'][0]['keep'] == 8 for s in stages)
    meta = json.loads((tmp_path / 'whole' / 'run.json').read_text())
    assert 'code' not in meta and meta['config'] == method and meta['rows'] == len(samples)


def test_run_refuses_a_different_selection(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1_select.runner import run
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    a = np.tile(np.arange(8, dtype=np.uint16), (len(samples), 1))
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        run(engine, source, samples, tiny_method('scores'), tmp_path / 'o', 2, monitor, selected=a, log=quiet, max_batches=1)
        with pytest.raises(ValueError, match='different run'):
            run(engine, source, samples, tiny_method('scores'), tmp_path / 'o', 2, monitor, selected=a + 1, log=quiet)
    finally:
        monitor.stop()


def saved_attention(engine, source, samples, directory):
    """An export shaped like the base run's: attn_last.npy + run.json."""
    from drivelmm_o1.runner import ids_digest
    directory.mkdir(parents=True, exist_ok=True)
    rows = [engine.generate([engine.encode(s)], source.visual([dict(sample=s)]), max_new_tokens=1)[0]['attn_last'] for s in samples]
    np.save(directory / 'attn_last.npy', np.stack(rows))
    (directory / 'run.json').write_text(json.dumps(dict(ids_sha256=ids_digest([s['id'] for s in samples]))), encoding='utf-8')
    return directory


def test_reference_extraction_and_selection_end_to_end(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.runner import Engine
    from drivelmm_o1_select import reference, runner, scores
    model, capture = tiny_model
    _, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    engine = Engine(model, tokenizer, capture=capture, device='cpu', max_new_tokens=4)
    attn = saved_attention(engine, source, samples, tmp_path / 'attn')
    report = reference.check_against_saved(engine, source, samples, attn, count=3, layers=3, visual=24)
    assert report['min_cosine'] > 0.999 and report['rows'] == 3
    ref = reference.extract(engine, source, samples, tmp_path / 'ref', batch_size=2, log=quiet)
    assert ref.shape == (2, 3, 24)                          # two unique frames
    again = reference.extract(engine, source, samples, tmp_path / 'ref', batch_size=2, log=quiet)
    np.testing.assert_array_equal(ref, again)
    meta = json.loads((tmp_path / 'ref' / 'ref_meta.json').read_text())
    assert meta['question'] == 'What is shown in these images?' and meta['frames'] == ['scene_frame0', 'scene_frame1']
    for score in ('sum32', 'qcts'):
        method = dict(SCORES_T, score=score, keep=6, name=f'{score}_t')
        out = runner.select(method, samples, attn, tmp_path / 'sel', reference_dir=tmp_path / 'ref', layers=3, visual=24)
        assert out.shape == (len(samples), 6)
        np.testing.assert_array_equal(out, runner.load_selection(tmp_path / 'sel', method, samples))
    assert (tmp_path / 'sel' / 'qcts_t_stats.json').exists()
    a = np.load(attn / 'attn_last.npy')
    np.testing.assert_array_equal(runner.load_selection(tmp_path / 'sel', dict(name='sum32_t'), samples), scores.top_k(scores.sum_layers(a), 6))


def test_select_refuses_attention_of_another_question_set(tmp_path):
    from drivelmm_o1_select import runner
    samples = make_samples(tmp_path / 'img', count=4)
    np.save(tmp_path / 'attn_last.npy', random_attention(n=4, layers=3))
    (tmp_path / 'run.json').write_text(json.dumps(dict(ids_sha256='0' * 64)), encoding='utf-8')
    with pytest.raises(ValueError, match='order'):
        runner.select(SCORES_T, samples, tmp_path, tmp_path / 'sel', layers=3, visual=24)


def test_check_against_saved_fails_on_a_different_export(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.runner import Engine
    from drivelmm_o1_select import reference
    model, capture = tiny_model
    _, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    engine = Engine(model, tokenizer, capture=capture, device='cpu', max_new_tokens=4)
    attn = saved_attention(engine, source, samples, tmp_path / 'attn')
    np.save(attn / 'attn_last.npy', random_attention(n=len(samples), layers=3))
    with pytest.raises(ValueError, match='cosine'):
        reference.check_against_saved(engine, source, samples, attn, count=3, layers=3, visual=24)


def test_question_attention_equals_the_base_export_and_resumes(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1.runner import Engine, run
    from drivelmm_o1_select import reference
    model, capture = tiny_model
    _, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    engine = Engine(model, tokenizer, capture=capture, device='cpu', max_new_tokens=2)
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        run(engine, source, samples, tmp_path / 'base', 2, monitor, log=quiet)      # the export of the base run
    finally:
        monitor.stop()
    expected = np.load(tmp_path / 'base' / 'attn_last.npy')
    out = tmp_path / 'attn'
    assert reference.extract_questions(engine, source, samples, out, batch_size=2, log=quiet, max_batches=1) is None
    assert not (out / 'attn_last.npy').exists() and not (out / 'run.json').exists()  # unfinished: nothing a reader could use
    calls, original = [], engine.generate
    engine.generate = lambda batch, *a, **k: (calls.append(len(batch)), original(batch, *a, **k))[1]
    array = reference.extract_questions(engine, source, samples, out, batch_size=2, log=quiet)
    assert sum(calls) == len(samples) - 2                                            # the first batch was not run again
    np.testing.assert_array_equal(array, expected)                                   # same batches, same numbers, same row order
    reference.check_order(samples, out)
    calls.clear()
    np.testing.assert_array_equal(reference.extract_questions(engine, source, samples, out, batch_size=2, log=quiet), expected)
    assert not calls and sorted(p.name for p in out.iterdir()) == ['attn_last.npy', 'run.json']
    with pytest.raises(ValueError, match='order'):
        reference.extract_questions(engine, source, samples[::-1], out, batch_size=2, log=quiet)
