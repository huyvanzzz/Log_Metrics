"""drivelmm_o1_prune: MVPruner / FastV quality benchmark on DriveLMM-o1 (logic ported from the 2B repo).

Selection tests are ported from the 2B repo's tests/test_online_selection.py and tests/test_internvl_baseline_bench.py."""
import json
import math

import numpy as np
import pytest
import torch

from drivelmm_o1_prune import config
from tests.conftest import make_samples


# ------------------------------------------------------------------ config

def test_four_fixed_configs():
    assert [c['name'] for c in config.CONFIGS] == ['mvpruner_153', 'mvpruner_76', 'fastv_153', 'fastv_76']
    mv153, mv76, fv153, fv76 = config.CONFIGS
    assert mv153 == dict(name='mvpruner_153', family='mvpruner', stages=[dict(before=0, keep=262), dict(before=16, keep=45)], attention_layer=15)
    assert mv76 == dict(name='mvpruner_76', family='mvpruner', stages=[dict(before=0, keep=141), dict(before=16, keep=13)], attention_layer=15)
    assert fv153 == dict(name='fastv_153', family='fastv', stages=[dict(before=2, keep=153)], attention_layer=1)
    assert fv76 == dict(name='fastv_76', family='fastv', stages=[dict(before=2, keep=76)], attention_layer=1)
    for c in config.CONFIGS:
        config.validate_method(c)
        assert config.method_config(c['name']) is c
    with pytest.raises(ValueError):
        config.method_config('base')


def test_generation_policy_is_the_locked_one():
    assert config.GENERATION == dict(do_sample=False, num_beams=1, max_new_tokens=2000, min_new_tokens=1)
    assert config.EOS_TEXT == '<|im_end|>' and config.BATCH_SIZE == 4 and config.DTYPE == 'bfloat16'


@pytest.mark.parametrize('name,head,middle,tail,mean', [
    ('mvpruner_153', 262, 262, 45, 153.5), ('mvpruner_76', 141, 141, 13, 77.0),
    ('fastv_153', 1536, 153, 153, 239.4375), ('fastv_76', 1536, 76, 76, 167.25)])
def test_layer_token_counts_on_32_layers(name, head, middle, tail, mean):
    counts = config.layer_token_counts(config.method_config(name))
    assert len(counts) == 32
    assert counts[0:2] == [head] * 2 and counts[2:16] == [middle] * 14 and counts[16:32] == [tail] * 16
    assert sum(counts) / 32 == mean == config.mean_visual_tokens(name)


def test_validate_method_rejects_inconsistent_methods():
    base = dict(name='b', family='base', stages=[], attention_layer=None)
    config.validate_method(base)
    bad = [dict(base, family='v2drop'),
           dict(base, stages=[dict(before=2, keep=5)]),
           dict(name='m', family='mvpruner', stages=[dict(before=0, keep=10), dict(before=4, keep=6)], attention_layer=2),
           dict(name='m', family='mvpruner', stages=[dict(before=1, keep=10), dict(before=4, keep=6)], attention_layer=3),
           dict(name='m', family='mvpruner', stages=[dict(before=0, keep=10)], attention_layer=None),
           dict(name='f', family='fastv', stages=[dict(before=2, keep=5)], attention_layer=0),
           dict(name='f', family='fastv', stages=[dict(before=0, keep=5)], attention_layer=-1),
           dict(name='f', family='fastv', stages=[dict(before=3, keep=5), dict(before=2, keep=4)], attention_layer=1)]
    for method in bad:
        with pytest.raises(ValueError):
            config.validate_method(method)


# ------------------------------------------------------------------ selection (ported from 2B tests/test_online_selection.py)

def scalar_budget(weights, capacity, total):
    weights = [max(0., float(w)) for w in weights]
    if sum(weights) <= 1e-8:
        weights = list(capacity)
    quotas = [w / sum(weights) * total for w in weights]
    out = [min(c, max(1, math.floor(q))) for q, c in zip(quotas, capacity)]
    while sum(out) > total:
        i = max((i for i in range(len(out)) if out[i] > 1), key=lambda i: (out[i] - quotas[i], -i))
        out[i] -= 1
    while sum(out) < total:
        i = max((i for i in range(len(out)) if out[i] < capacity[i]), key=lambda i: (quotas[i] - out[i], -i))
        out[i] += 1
    return out


def test_budget_oracle_capacity_and_ties():
    from drivelmm_o1_prune.selection import allocate_bounded_budget
    w = torch.tensor([[1., 1., 1.], [100., 1., 0.], [0., 0., 0.]])
    cap = torch.tensor([[4, 4, 4], [2, 6, 4], [2, 6, 4]])
    actual = allocate_bounded_budget(w, cap, total=8)
    assert actual.tolist() == [scalar_budget(a, b, 8) for a, b in zip(w.tolist(), cap.tolist())]
    assert actual[0].tolist() == [3, 3, 2]
    with pytest.raises(ValueError):
        allocate_bounded_budget(torch.ones(1, 6), torch.ones(1, 6, dtype=torch.long), total=7)


def test_stage1_batch_independence_and_exact_budget():
    from drivelmm_o1_prune.selection import stage1_indices
    torch.manual_seed(42)
    v = torch.randn(2, 24, 8).bfloat16()
    q = torch.randn(2, 3, 8).bfloat16()
    mask = torch.tensor([[True, False, False], [True, True, False]])
    idx, cams, debug = stage1_indices(v, q, mask, keep=12, num_views=6)
    assert idx.shape == (2, 12) and idx.dtype == torch.long and torch.equal(cams, idx // 4)
    for b in range(2):
        assert torch.equal(stage1_indices(v[b:b + 1], q[b:b + 1], mask[b:b + 1], keep=12)[0], idx[b:b + 1])
    assert torch.all(debug['stage1_budgets'].sum(1) == 12)


def test_stage1_scalar_independent_oracle():
    import random
    from drivelmm_o1_prune.selection import stage1_indices
    rng = random.Random(7)
    cameras = [[[rng.uniform(-1, 1) for _ in range(3)] for _ in range(4)] for _ in range(3)]
    question = [[.3, -.2, .7], [-.8, .4, .2]]
    distances, relevance, diversity = [], [], []
    for camera in cameras:
        normalized = [[x / math.sqrt(sum(t * t for t in token)) for x in token] for token in camera]
        matrix = [[float('inf') if i == j else 1 - sum(x * y for x, y in zip(a, b)) for j, b in enumerate(normalized)] for i, a in enumerate(normalized)]
        distances.append(matrix)
        diversity.append(sum(min(row) for row in matrix) / 4)
        token_relevance = [0.] * 4
        for q in question:
            logits = [sum(x * y for x, y in zip(token, q)) for token in camera]
            exp = [math.exp(x - max(logits)) for x in logits]
            for i in range(4):
                token_relevance[i] += exp[i] / sum(exp) / len(question)
        relevance.append(token_relevance)
    exp = [math.exp((v - max(diversity)) / (max(diversity) - min(diversity) + 1e-5)) for v in diversity]
    shares = [v / (sum(exp) + 1e-8) for v in exp]
    budget = scalar_budget(shares, [4] * 3, 7)
    expected = []
    for c in range(3):
        chosen = [max(range(4), key=lambda i: (relevance[c][i], -i))]
        while len(chosen) < budget[c]:
            chosen.append(max((i for i in range(4) if i not in chosen), key=lambda i: (min(distances[c][j][i] for j in chosen) * relevance[c][i], -i)))
        expected.extend(c * 4 + i for i in chosen)
    idx, _, debug = stage1_indices(torch.tensor(cameras).reshape(1, 12, 3), torch.tensor(question)[None], torch.ones(1, 2, dtype=torch.bool), keep=7, num_views=3)
    assert idx.tolist() == [sorted(expected)]
    torch.testing.assert_close(debug['stage1_dra_weights'], torch.tensor([shares]))
    torch.testing.assert_close(debug['relevance'], torch.tensor([relevance]))


def test_stage2_stable_ties():
    from drivelmm_o1_prune.selection import stage2_indices
    scores = torch.ones(2, 24, dtype=torch.bfloat16)
    cams = torch.arange(6).repeat_interleave(4).expand(2, -1)
    idx, out, _ = stage2_indices(scores, cams, keep=12)
    assert idx[0].tolist() == [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21]
    assert torch.equal(out, cams.gather(1, idx))
    assert torch.equal(idx[0:1], stage2_indices(scores[0:1], cams[0:1], keep=12)[0])


def test_stage2_normalization_and_uneven_capacity_scalar_oracle():
    from drivelmm_o1_prune.selection import stage2_indices
    scores = torch.tensor([[.1, .7, .9, .4, .2, .6, .3, .8]], dtype=torch.float16)
    cams = torch.tensor([[0, 0, 1, 1, 1, 2, 2, 2]])
    idx, _, debug = stage2_indices(scores, cams, keep=6, num_views=3)
    means = torch.tensor([[scores[0, :2].mean(), scores[0, 2:5].mean(), scores[0, 5:].mean()]], dtype=torch.float16)
    z = (means - means.max(1, keepdim=True).values) / (means.max() - means.min() + 1e-5)
    shares = z.exp() / (z.exp().sum(1, keepdim=True) + 1e-8)
    torch.testing.assert_close(debug['stage2_dra_weights'], shares, rtol=0, atol=0)
    budget = scalar_budget((torch.tensor([2., 3., 3.]) * (1 + shares[0] - torch.tensor([2., 3., 3.]) / 8)).tolist(), [2, 3, 3], 6)
    expected = []
    for c in range(3):
        candidates = [i for i in range(8) if cams[0, i] == c]
        expected.extend(sorted(candidates, key=lambda i: (-float(scores[0, i]), i))[:budget[c]])
    assert idx.tolist() == [sorted(expected)]


@pytest.mark.parametrize('fn', ['stage1', 'stage2'])
def test_selection_rejects_nonfinite(fn):
    from drivelmm_o1_prune.selection import stage1_indices, stage2_indices
    with pytest.raises(FloatingPointError):
        if fn == 'stage1':
            stage1_indices(torch.full((1, 12, 2), float('nan')), torch.ones(1, 1, 2), torch.ones(1, 1, dtype=torch.bool), keep=6)
        else:
            stage2_indices(torch.full((1, 12), float('inf')), torch.arange(6).repeat_interleave(2)[None], keep=6)


def test_fastv_indices_top_k_stable_and_in_visual_order():
    from drivelmm_o1_prune.selection import fastv_indices
    scores = torch.tensor([[.1, .9, .5, .9, .2], [.3, .3, .3, .3, .3]])
    assert fastv_indices(scores, 3).tolist() == [[1, 2, 3], [0, 1, 2]]
    for bad in (0, 6, 2.0):
        with pytest.raises(ValueError):
            fastv_indices(scores, bad)
    with pytest.raises(ValueError):
        fastv_indices(torch.tensor([[float('nan'), 1.]]), 1)


# ------------------------------------------------------------------ positions

IMG_END, IMG_CTX, EOS, NL = 92545, 92546, 92542, 364


def fake_entry(question=(11, 12, 13), image=6, prefix=(1, 5)):
    """ids shaped like a real prompt: prefix <img> IMG*n </img> \\n question <|im_end|> \\n <|im_start|> ass istant \\n."""
    from drivelmm_o1.prompt import spans
    ids = list(prefix) + [92544] + [IMG_CTX] * image + [IMG_END, NL] + list(question) + [EOS, NL, 92543, 525, 11353, NL]
    return dict(sample=dict(id='x_2'), ids=ids, span=spans(ids, expected_image_tokens=image))


def test_positions_whole_question_and_last_token():
    from drivelmm_o1_prune.positions import positions
    entry = fake_entry()
    p = positions(entry, eos_id=EOS)
    start = entry['ids'].index(IMG_END) + 2
    assert p['image_positions'] == list(range(3, 9))
    assert p['question_positions'] == [start, start + 1, start + 2]
    assert [entry['ids'][i] for i in p['question_positions']] == [11, 12, 13]
    assert p['query_position'] == len(entry['ids']) - 1


def test_positions_reject_a_broken_layout():
    from drivelmm_o1_prune.positions import positions
    entry = fake_entry()
    for broken in ([NL if t == EOS else t for t in entry['ids']],                      # no <|im_end|> after the question
                   entry['ids'][:entry['ids'].index(IMG_END) + 1] + [7] + entry['ids'][entry['ids'].index(IMG_END) + 2:],  # no \n after </img>
                   entry['ids'][:-1] + [7]):                                            # prompt does not end with \n
        with pytest.raises(ValueError):
            positions(dict(entry, ids=broken), eos_id=EOS)
    with pytest.raises(ValueError):
        positions(fake_entry(question=()), eos_id=EOS)                                  # empty question


def encode_like_engine(tokenizer, sample):
    """drivelmm_o1.runner.Engine.encode without a model (runner.py:80-82): the same calls, 6 views x 256 tokens."""
    from drivelmm_o1.prompt import build_query, build_question, spans
    query, _ = build_query(build_question(sample), num_patches=6, num_image_token=256)
    ids = tokenizer(query)['input_ids']
    return dict(sample=sample, ids=ids, span=spans(ids, expected_image_tokens=1536))


def test_positions_on_all_4634_real_prompts(tokenizer):
    from drivelmm_o1.data import load_samples
    from drivelmm_o1_prune.positions import positions
    eos = tokenizer.convert_tokens_to_ids('<|im_end|>')
    samples = load_samples()
    assert len(samples) == 4634
    for sample in samples:
        entry = encode_like_engine(tokenizer, sample)
        p = positions(entry, eos_id=eos)
        assert tokenizer.decode([entry['ids'][i] for i in p['question_positions']]) == sample['question'], sample['id']
        assert p['query_position'] == len(entry['ids']) - 1 and entry['ids'][-1] == NL
        assert len(p['image_positions']) == 1536


# ------------------------------------------------------------------ engine (ported from 2B tests/test_internvl_baseline_bench.py)

VIS = 24                                     # 6 views x 4 tokens in the tiny tests
BASE_T = dict(name='base_t', family='base', stages=[], attention_layer=None)
FASTV_T = dict(name='fastv_t', family='fastv', stages=[dict(before=2, keep=10)], attention_layer=1)
MV_T = dict(name='mv_t', family='mvpruner', stages=[dict(before=0, keep=12), dict(before=2, keep=6)], attention_layer=1)


def tiny_llm(layers=4, seed=8, patched=True):
    """Vendored InternLM2 (same rope scaling as the checkpoint), prepared like drivelmm_o1.model.load_model: SDPA + last-position head."""
    from drivelmm_o1 import attention
    from drivelmm_o1.model import LastPositionHead
    from drivelmm_o1.remote.configuration_internlm2 import InternLM2Config
    from drivelmm_o1.remote.modeling_internlm2 import InternLM2ForCausalLM
    torch.manual_seed(seed)
    cfg = InternLM2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=layers, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=256, rope_theta=1000000.,
                          rope_scaling={'type': 'dynamic', 'factor': 2.0}, attn_implementation='eager')
    model = InternLM2ForCausalLM(cfg).eval()
    if patched:
        attention.install(model)
        model.output = LastPositionHead(model.output)
    return model


def tiny_rows(extras=(0, 3, 1, 2), question=3, seed=0):
    """Left padding: every row has a different prompt length. Layout: prefix, 24 visual, question, 2-token tail."""
    rows = []
    for extra in extras:
        prefix = [1] + [9] * extra
        ids = prefix + [5] * VIS + [10 + q for q in range(question)] + [20, 21]
        start = len(prefix) + VIS
        rows.append(dict(input_ids=ids, image_positions=list(range(len(prefix), start)),
                         question_positions=list(range(start, start + question)), query_position=len(ids) - 1))
    return rows, torch.randn(len(rows), VIS, 32, generator=torch.Generator().manual_seed(seed))


def session_for(model, method, rows, new=5, batch=None):
    from drivelmm_o1_prune.engine import PruningSession
    return PruningSession(model, method, batch_capacity=batch or len(rows), max_prompt_length=max(len(r['input_ids']) for r in rows),
                          max_new_tokens=new, visual_tokens=VIS)


def cached_equals_recompute(session, rows, features, steps=3):
    logits, past = session.prefill(rows, features)
    frozen = {k: v.clone() for k, v in session.stages.items()}
    generated, cached = [], []
    for _ in range(steps):
        token = logits[:, -1].argmax(-1, keepdim=True)
        generated.append(token)
        logits = session.decode(token)
        cached.append(logits.clone())
    for j, out in enumerate(cached):
        expected = session.recompute(rows, features, torch.cat(generated[:j + 1], 1), frozen_stages=frozen)
        torch.testing.assert_close(out, expected, atol=2e-6, rtol=2e-5)
    return past


def test_no_stage_scheduled_equals_the_unpatched_model():
    from drivelmm_o1_prune.engine import fuse
    rows, features = tiny_rows()
    reference, model = tiny_llm(patched=False), tiny_llm()
    session = session_for(model, BASE_T, rows)
    fused = fuse(reference, rows, features, pad_id=2)
    mask = fused['attention_mask']
    positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)    # what InternLM2ForCausalLM.prepare_inputs_for_generation builds
    expected = reference(inputs_embeds=fused['inputs_embeds'], attention_mask=mask, position_ids=positions, use_cache=False).logits[:, -1:]
    actual, _ = session.prefill(rows, features, use_cache=False)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    past = cached_equals_recompute(session, rows, features)
    assert session.layer_counts == [VIS] * 4 and session.stages == {}
    assert [p[0].shape[-2] for p in past] == [max(len(r['input_ids']) for r in rows)] * 4
    session.close()


def test_fastv_cached_decode_equals_uncached_recompute_and_layer_counts():
    rows, features = tiny_rows()
    session = session_for(tiny_llm(), FASTV_T, rows)
    width = max(len(r['input_ids']) for r in rows)
    past = cached_equals_recompute(session, rows, features)
    assert session.layer_counts == [24, 24, 10, 10]
    assert [p[0].shape[-2] for p in past] == [width, width, width - 24 + 10, width - 24 + 10]
    assert set(session.stages) == {'2'} and session.stages['2'].shape == (4, 10)
    session.close()


def test_mvpruner_cached_decode_equals_uncached_recompute_and_keeps_every_view():
    rows, features = tiny_rows()
    session = session_for(tiny_llm(), MV_T, rows)
    width = max(len(r['input_ids']) for r in rows)
    past = cached_equals_recompute(session, rows, features)
    assert session.layer_counts == [12, 12, 6, 6]
    assert [p[0].shape[-2] for p in past] == [width - 24 + n for n in (12, 12, 6, 6)]
    stage1, stage2 = session.stages['0'], session.stages['2']
    assert stage1.shape == (4, 12) and stage2.shape == (4, 6)
    for r in range(4):
        assert set(stage2[r].tolist()) <= set(stage1[r].tolist())
        assert {i // 4 for i in stage1[r].tolist()} == set(range(6))
        assert {i // 4 for i in stage2[r].tolist()} == set(range(6))
    session.close()


@pytest.mark.parametrize('method', [FASTV_T, MV_T], ids=['fastv', 'mvpruner'])
def test_batch_of_4_with_left_padding_equals_each_row_alone(method):
    rows, features = tiny_rows()
    session = session_for(tiny_llm(), method, rows)
    batched, _ = session.prefill(rows, features)
    frozen = {k: v.clone() for k, v in session.stages.items()}
    tokens = [batched[:, -1].argmax(-1, keepdim=True)]
    steps = [session.decode(tokens[0])]
    tokens.append(steps[0][:, -1].argmax(-1, keepdim=True))
    steps.append(session.decode(tokens[1]))
    for i in range(4):
        single, _ = session.prefill(rows[i:i + 1], features[i:i + 1], frozen_stages={k: v[i:i + 1] for k, v in frozen.items()})
        torch.testing.assert_close(batched[i:i + 1], single, atol=1e-5, rtol=1e-5)
        for j in range(2):
            torch.testing.assert_close(steps[j][i:i + 1], session.decode(tokens[j][i:i + 1]), atol=1e-5, rtol=1e-5)
    session.close()


def _spy(seen, original, state, selected, total):
    result = original(state, selected, total)
    seen.append((state, result, selected))
    return result


@pytest.mark.parametrize('method', [FASTV_T, MV_T], ids=['fastv', 'mvpruner'])
def test_compaction_keeps_the_original_rope_positions(method, monkeypatch):
    import drivelmm_o1_prune.engine as engine
    rows, features = tiny_rows()
    session = session_for(tiny_llm(), method, rows)
    seen, original = [], engine._compact
    monkeypatch.setattr(engine, '_compact', lambda state, selected, total: _spy(seen, original, state, selected, total))
    session.prefill(rows, features)
    assert len(seen) == len(method['stages'])
    for before, after, selected in seen:
        for r, row in enumerate(rows):
            kept = sorted(set(range(len(row['input_ids']))) - set(row['image_positions']) |
                          {row['image_positions'][i] for i in selected[r].tolist()})
            assert after['pos'][r][after['valid'][r]].tolist() == kept
    first = seen[0][0]
    for r, row in enumerate(rows):
        pad = first['valid'].shape[1] - len(row['input_ids'])
        assert first['pos'][r][pad:].tolist() == list(range(len(row['input_ids'])))
    # decode positions continue from the ORIGINAL prompt length, not from the compacted KV length
    assert session.original_lengths.tolist() == [len(r['input_ids']) for r in rows]
    session.close()


def test_fastv_selects_the_top_k_of_last_token_attention_checked_against_full_attention():
    from drivelmm_o1_prune.selection import fastv_indices
    rows, features = tiny_rows()
    session = session_for(tiny_llm(), FASTV_T, rows)
    session.prefill(rows[:1], features[:1])
    pairs = session.attention_diagnostics()
    assert len(pairs) == 1
    torch.testing.assert_close(pairs[0][0], pairs[0][1], atol=1e-5, rtol=1e-5)
    session.prefill(rows, features)
    width = max(len(r['input_ids']) for r in rows)
    assert session._last_query.nonzero()[:, 1].tolist() == [width - 1] * 4      # left padding: the last column
    assert torch.equal(session.stages['2'], fastv_indices(session._ranking, 10))
    session.close()


def test_mvpruner_question_attention_checked_against_full_attention():
    rows, features = tiny_rows()
    session = session_for(tiny_llm(), MV_T, rows)
    session.prefill(rows[:1], features[:1])
    pairs = session.attention_diagnostics()
    assert len(pairs) == 1
    torch.testing.assert_close(pairs[0][0], pairs[0][1], atol=1e-5, rtol=1e-5)
    session.close()


def test_fastv_rejects_a_last_query_that_is_not_the_last_prompt_token():
    rows, features = tiny_rows()
    session = session_for(tiny_llm(), FASTV_T, rows)
    for position in (3, 99, -1):
        with pytest.raises(ValueError, match='last-query'):
            session.prefill([dict(rows[0], query_position=position)] + rows[1:], features)
    session.close()


def test_session_checks_budgets_capacity_and_rope_range():
    from drivelmm_o1_prune.engine import PruningSession
    rows, _ = tiny_rows()
    model = tiny_llm()
    with pytest.raises(ValueError):
        PruningSession(model, dict(FASTV_T, attention_layer=0), batch_capacity=4, max_prompt_length=40, max_new_tokens=5, visual_tokens=VIS)
    with pytest.raises(ValueError, match='rope'):                                  # dynamic NTK would rescale above max_position_embeddings
        PruningSession(model, FASTV_T, batch_capacity=4, max_prompt_length=200, max_new_tokens=57, visual_tokens=VIS)
    session = PruningSession(model, FASTV_T, batch_capacity=4, max_prompt_length=200, max_new_tokens=56, visual_tokens=VIS)
    session.close()


def test_close_restores_the_model():
    from drivelmm_o1 import attention
    model = tiny_llm()
    before = [layer.attention.forward.__func__ for layer in model.model.layers]
    rows, features = tiny_rows()
    session = session_for(model, MV_T, rows)
    session.prefill(rows, features)
    session.close()
    assert 'forward' not in model.__dict__ and 'prepare_inputs_for_generation' not in model.__dict__
    assert [layer.attention.forward.__func__ for layer in model.model.layers] == before == [attention._forward] * 4


# ------------------------------------------------------------------ generate_batch on the tiny InternVLChatModel (real tokenizer)

FASTV_3 = dict(name='fastv_3', family='fastv', stages=[dict(before=2, keep=10)], attention_layer=1)
MV_3 = dict(name='mv_3', family='mvpruner', stages=[dict(before=0, keep=12), dict(before=2, keep=6)], attention_layer=1)


def prune_rows(engine, samples):
    from drivelmm_o1_prune.positions import positions
    entries = engine.encode_all(samples)
    return entries, [dict(input_ids=e['ids'], **positions(e, eos_id=engine.eos_id)) for e in entries]


def test_generate_batch_without_stages_matches_the_base_engine(tiny_model, tokenizer, tmp_path):
    """Same tokens as drivelmm_o1.runner.Engine.generate (the base run's code path) on a left-padded batch."""
    from tests.conftest import make_samples
    from drivelmm_o1.runner import Engine
    from drivelmm_o1_prune.engine import PruningSession, generate_batch
    model, capture = tiny_model
    engine = Engine(model, tokenizer, capture, device='cpu', max_new_tokens=6, min_new_tokens=1)
    entries, rows = prune_rows(engine, make_samples(tmp_path, count=4))
    assert len({len(r['input_ids']) for r in rows}) == 4
    features = torch.randn(4, 24, 64, generator=torch.Generator().manual_seed(3))
    expected = engine.generate(entries, dict(pixel_values=torch.zeros(1), visual_features=features.reshape(-1, 4, 64)), want_attention=False)
    session = PruningSession(model.language_model, dict(BASE_T), batch_capacity=4, max_prompt_length=max(len(r['input_ids']) for r in rows),
                             max_new_tokens=6, visual_tokens=24)
    try:
        actual = generate_batch(session, tokenizer, rows, features, eos_id=engine.eos_id, pad_id=engine.pad_id, max_new_tokens=6, min_new_tokens=1)
    finally:
        session.close()
    for a, e in zip(actual, expected):
        assert (a['answer'], a['new_tokens'], a['eos'], a['prompt_tokens']) == (e['answer'], e['new_tokens'], e['eos'], e['prompt_tokens'])
    # the model is unchanged after close: the base engine still gives the same answers
    again = engine.generate(entries, dict(pixel_values=torch.zeros(1), visual_features=features.reshape(-1, 4, 64)), want_attention=False)
    assert [r['answer'] for r in again] == [r['answer'] for r in expected]


@pytest.mark.parametrize('method', [FASTV_3, MV_3], ids=['fastv', 'mvpruner'])
def test_generate_batch_records(tiny_model, tokenizer, tmp_path, method):
    from tests.conftest import make_samples
    from drivelmm_o1.runner import Engine
    from drivelmm_o1_prune.engine import PruningSession, generate_batch
    model, capture = tiny_model
    engine = Engine(model, tokenizer, capture, device='cpu', max_new_tokens=5)
    _, rows = prune_rows(engine, make_samples(tmp_path, count=4))
    features = torch.randn(4, 24, 64, generator=torch.Generator().manual_seed(4))
    session = PruningSession(model.language_model, method, batch_capacity=4, max_prompt_length=max(len(r['input_ids']) for r in rows),
                             max_new_tokens=5, visual_tokens=24)
    try:
        records = generate_batch(session, tokenizer, rows, features, eos_id=engine.eos_id, pad_id=engine.pad_id, max_new_tokens=5, min_new_tokens=1)
        with pytest.raises(ValueError, match='capacity'):
            generate_batch(session, tokenizer, rows, features, eos_id=engine.eos_id, pad_id=engine.pad_id, max_new_tokens=6, min_new_tokens=1)
    finally:
        session.close()
    from drivelmm_o1_prune.config import layer_token_counts
    for row, record in zip(rows, records):
        assert set(record) == {'answer', 'new_tokens', 'eos', 'prompt_tokens', 'stages', 'layer_counts'}
        assert 1 <= record['new_tokens'] <= 5 and record['prompt_tokens'] == len(row['input_ids'])
        assert record['layer_counts'] == layer_token_counts(method, layers=3, visual=24)
        assert [s['before'] for s in record['stages']] == [s['before'] for s in method['stages']]
        assert [s['keep'] for s in record['stages']] == [s['keep'] for s in method['stages']]
        for stage in record['stages']:
            assert stage['indices'] == sorted(set(stage['indices'])) and len(stage['indices']) == stage['keep']
            assert sum(stage['camera_counts']) == stage['keep'] and len(stage['camera_counts']) == 6


@pytest.mark.parametrize('method', [BASE_T, FASTV_T, MV_T], ids=['base', 'fastv', 'mvpruner'])
def test_hf_generate_path_decodes_at_original_positions_and_equals_the_uncached_oracle(method, monkeypatch):
    """Every decode step driven by GenerationMixin gets position original_length + step and the same logits as recomputing
    prompt + generated tokens without cache (frozen selection)."""
    from drivelmm_o1_prune.engine import generate_batch
    rows, features = tiny_rows()
    session = session_for(tiny_llm(), method, rows, new=4)
    calls, real_decode = [], session.decode

    def spy(token, positions=None):
        logits = real_decode(token, positions=positions)
        calls.append((token.clone(), positions.clone(), logits.clone()))
        return logits
    monkeypatch.setattr(session, 'decode', spy)

    class Tok:
        def decode(self, ids, **kw):
            return ' '.join(map(str, ids))
    records = generate_batch(session, Tok(), rows, features, eos_id=63, pad_id=2, max_new_tokens=4, min_new_tokens=4)
    assert len(calls) == 3                                                           # token 1 from the prefill, 2-4 from decode
    lengths = torch.tensor([len(r['input_ids']) for r in rows])
    frozen = {k: v.clone() for k, v in session.stages.items()}
    tokens = []
    for step, (token, positions, logits) in enumerate(calls):
        assert positions[:, 0].tolist() == (lengths + step).tolist()
        tokens.append(token)
        expected = session.recompute(rows, features, torch.cat(tokens, 1), frozen_stages=frozen)
        torch.testing.assert_close(logits, expected, atol=2e-6, rtol=2e-5)
    assert all(r['new_tokens'] == 4 or r['eos'] for r in records)
    session.close()


# ------------------------------------------------------------------ runner

def tiny_cache(directory, samples, seed=5):
    from drivelmm_o1.data import frames_of
    from drivelmm_o1.vision_cache.cache import FeatureStore
    frames = [frame for frame, _ in frames_of(samples)]
    store = FeatureStore.create(directory, frames, dict(model='tiny'), tokens=24, hidden=64)
    rng = np.random.default_rng(seed)
    for frame in frames:
        store.put(frame, rng.standard_normal((24, 64)).astype(np.float16), {})
    store.finalize()
    return FeatureStore.open(directory)


def run_setup(tiny_model, tokenizer, tmp_path, count=5, new=4):
    from drivelmm_o1.runner import CacheSource, Engine
    model, capture = tiny_model
    samples = make_samples(tmp_path / 'img', count=count, frames=2)
    engine = Engine(model, tokenizer, capture=capture, device='cpu', max_new_tokens=new, min_new_tokens=1)
    source = CacheSource(tiny_cache(tmp_path / 'cache', samples), 'cpu', dtype=torch.float32, tokens_per_view=4)
    return engine, source, samples


def quiet(*_):
    pass


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def test_run_writes_predictions_the_judge_reads_and_stage_records(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.judge import read_predictions
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1_prune.runner import run
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        run(engine, source, samples, MV_3, tmp_path / 'out', 2, monitor, log=quiet)
    finally:
        monitor.stop()
    out = tmp_path / 'out'
    predictions = read_lines(out / 'predictions.jsonl')
    assert sorted(p['row'] for p in predictions) == list(range(5))
    for p in predictions:
        assert set(p) == {'row', 'id', 'answer', 'new_tokens', 'eos', 'prompt_tokens', 'batch'}
        assert samples[p['row']]['id'] == p['id']
    assert read_predictions(out) == {p['id']: p['answer'] for p in predictions}
    stages = read_lines(out / 'stages.jsonl')
    assert sorted(s['id'] for s in stages) == sorted(s['id'] for s in samples)
    for s in stages:
        assert [st['keep'] for st in s['stages']] == [12, 6] and s['layer_counts'] == [12, 12, 6]
    meta = json.loads((out / 'run.json').read_text())
    assert meta['config'] == MV_3 and meta['rows'] == 5 and meta['mode'] == 'cache' and meta['dtype'] == 'float32'
    assert meta['generation'] == dict(do_sample=False, num_beams=1, max_new_tokens=4, min_new_tokens=1, eos='<|im_end|>')
    assert set(meta['code']) >= {'engine.py', 'selection.py', 'positions.py', 'runner.py', 'config.py'}
    assert 'generate_mv_3' in json.loads((out / 'resources.json').read_text())['stages']


def test_run_resumes_skipping_done_rows_to_the_same_result(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1_prune.runner import run
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        whole = run(engine, source, samples, FASTV_3, tmp_path / 'whole', 2, monitor, log=quiet)
        part = run(engine, source, samples, FASTV_3, tmp_path / 'part', 2, monitor, log=quiet, max_batches=1)
        assert len(part.done) == 2
        with open(tmp_path / 'part' / 'predictions.jsonl', 'a', encoding='utf-8') as handle:
            handle.write('{"row": 3, "id": "cut')                                  # a line cut by a crash
        with open(tmp_path / 'part' / 'stages.jsonl', 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(dict(row=3, id=samples[3]['id'], stages=[], layer_counts=[])) + '\n')   # stages of a row never committed
        seen = []
        part = run(engine, source, samples, FASTV_3, tmp_path / 'part', 2, monitor, log=seen.append)
    finally:
        monitor.stop()
    assert any('2/5 done; generating 3' in str(line) for line in seen)
    assert part.answers() == whole.answers() and len(part.done) == 5
    rows = [p['row'] for p in read_lines(tmp_path / 'part' / 'predictions.jsonl')]
    assert sorted(rows) == list(range(5))
    stage_ids = [s['id'] for s in read_lines(tmp_path / 'part' / 'stages.jsonl')]
    assert sorted(stage_ids) == sorted(s['id'] for s in samples)


def test_run_refuses_a_different_identity(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1.runner import Engine
    from drivelmm_o1_prune.runner import run
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        run(engine, source, samples, FASTV_3, tmp_path / 'r', 2, monitor, log=quiet, max_batches=1)
        with pytest.raises(ValueError, match='different run'):
            run(engine, source, samples, MV_3, tmp_path / 'r', 2, monitor, log=quiet)
        with pytest.raises(ValueError, match='different run'):
            run(engine, source, samples[:4], FASTV_3, tmp_path / 'r', 2, monitor, log=quiet)
        longer = Engine(engine.model, tokenizer, capture=None, device='cpu', max_new_tokens=5, min_new_tokens=1)
        with pytest.raises(ValueError, match='different run'):
            run(longer, source, samples, FASTV_3, tmp_path / 'r', 2, monitor, log=quiet)
    finally:
        monitor.stop()


def test_run_goes_longest_prompt_first_in_batches(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1_prune.runner import run
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        run(engine, source, samples, FASTV_3, tmp_path / 'o', 2, monitor, log=quiet)
    finally:
        monitor.stop()
    order = [p['prompt_tokens'] for p in read_lines(tmp_path / 'o' / 'predictions.jsonl')]
    assert order == sorted(order, reverse=True)


# ------------------------------------------------------------------ acc

def write_predictions(directory, answers):
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / 'predictions.jsonl', 'w', encoding='utf-8') as handle:
        for row, (sample_id, answer) in enumerate(answers.items()):
            handle.write(json.dumps(dict(row=row, id=sample_id, answer=answer)) + '\n')


def varied_answers(samples):
    """Right, wrong, marker-less and 'Answer'-marker answers, spread over the split."""
    answers = {}
    for i, s in enumerate(samples):
        kind = i % 4
        if kind == 0:
            answers[s['id']] = 'Reasoning Steps: ... Final Answer: ' + s['final_answer']
        elif kind == 1:
            answers[s['id']] = 'Final Answer: F) None of the options.'
        elif kind == 2:
            answers[s['id']] = s['final_answer']                          # no marker: MVPruner searches the whole text
        else:
            answers[s['id']] = 'The Answer is B) Stopped.'
    return answers


def test_acc_equals_compute_mcq_score_on_every_mcq_row(tmp_path):
    from drivelmm_o1.data import load_samples
    from drivelmm_o1.judge_prompt import compute_mcq_score, extract_final_answer
    from drivelmm_o1_prune.acc import accuracy
    samples = load_samples()
    answers = varied_answers(samples)
    write_predictions(tmp_path / 'run', answers)
    result = accuracy(tmp_path / 'run', samples)
    mcq = [s for s in samples if s['is_mcq']]
    expected = [compute_mcq_score(s['id'], s['final_answer'], answers[s['id']]) for s in mcq]
    assert result['mcq_total'] == result['mcq_scored'] == 2391 and result['missing'] == 0 and result['complete']
    assert result['correct'] == sum(expected) and result['accuracy'] == sum(expected) / 2391
    assert result['no_marker'] == sum(extract_final_answer(answers[s['id']]) == answers[s['id']] for s in mcq)
    assert set(result['per_qtype']) == {'2', '3', '4', '5', '8'}
    assert sum(v['n'] for v in result['per_qtype'].values()) == 2391
    for qtype, value in result['per_qtype'].items():
        rows = [e for s, e in zip(mcq, expected) if str(s['qtype']) == qtype]
        assert value['n'] == len(rows) and value['correct'] == sum(rows)
    # non-MCQ answers do not matter
    changed = dict(answers, **{s['id']: 'A) something' for s in samples if not s['is_mcq']})
    write_predictions(tmp_path / 'run2', changed)
    assert accuracy(tmp_path / 'run2', samples)['correct'] == result['correct']


def test_acc_refuses_missing_mcq_rows_unless_partial(tmp_path):
    from drivelmm_o1.data import load_samples
    from drivelmm_o1_prune.acc import accuracy
    samples = load_samples()
    answers = varied_answers(samples)
    first_mcq = next(s['id'] for s in samples if s['is_mcq'])
    del answers[first_mcq]
    write_predictions(tmp_path / 'run', answers)
    with pytest.raises(ValueError, match='missing'):
        accuracy(tmp_path / 'run', samples)
    partial = accuracy(tmp_path / 'run', samples, partial=True)
    assert partial['missing'] == 1 and not partial['complete'] and partial['mcq_scored'] == 2390


def test_acc_command_writes_acc_json_with_the_base_run(tmp_path):
    from drivelmm_o1.data import load_samples
    from drivelmm_o1_prune.__main__ import main
    samples = load_samples()
    write_predictions(tmp_path / 'run', varied_answers(samples))
    write_predictions(tmp_path / 'base', {s['id']: 'Final Answer: ' + s['final_answer'] for s in samples})
    main(['acc', '--run-dir', str(tmp_path / 'run'), '--base-run', str(tmp_path / 'base')])
    result = json.loads((tmp_path / 'run' / 'acc.json').read_text())
    assert result['mcq_total'] == 2391 and result['base']['accuracy'] == 1.0 and result['base']['mcq_scored'] == 2391
    assert result['rule'].startswith('MVPruner compute_mcq_score')
    assert not (tmp_path / 'base' / 'acc.json').exists()                 # the base run folder is only read


# ------------------------------------------------------------------ CLI

def test_generate_command_on_the_tiny_checkpoint(tiny_checkpoint, tmp_path, monkeypatch):
    """The real load path (load_model: strict load, LoRA merge + probe, SDPA, ViT dropped; FeatureStore; CacheSource) with a
    3-layer / 24-visual-token config substituted for the 32-layer ones and 4 new tokens instead of 2,000."""
    from drivelmm_o1.data import load_samples
    from drivelmm_o1.judge import read_predictions
    from drivelmm_o1_prune.__main__ import main
    tiny = dict(MV_3, name='mvpruner_tiny')
    monkeypatch.setattr(config, 'CONFIGS', config.CONFIGS + (tiny,))
    monkeypatch.setattr(config, 'LAYERS', 3)
    monkeypatch.setattr(config, 'VISUAL', 24)
    monkeypatch.setattr(config, 'GENERATION', dict(config.GENERATION, max_new_tokens=4))
    tiny_cache(tmp_path / 'cache', load_samples()[:3])
    argv = ['generate', '--config', 'mvpruner_tiny', '--checkpoint-dir', str(tiny_checkpoint), '--cache-dir', str(tmp_path / 'cache'),
            '--out', str(tmp_path / 'out'), '--limit', '3', '--batch-size', '2', '--device', 'cpu']
    main(argv)
    run_dir = tmp_path / 'out' / 'mvpruner_tiny'
    assert len(read_predictions(run_dir)) == 3
    meta = json.loads((run_dir / 'run.json').read_text())
    assert meta['dtype'] == 'bfloat16' and meta['config'] == tiny and meta['generation']['max_new_tokens'] == 4
    assert (run_dir / 'merge.json').exists()
    assert {'load_model', 'generate_mvpruner_tiny'} <= set(json.loads((run_dir / 'resources.json').read_text())['stages'])
    main(argv)                                                                       # resume: nothing left, nothing added
    assert len((run_dir / 'predictions.jsonl').read_text().splitlines()) == 3
    main(['acc', '--run-dir', str(run_dir), '--partial'])
    assert json.loads((run_dir / 'acc.json').read_text())['complete'] is False


def test_generate_command_refuses_a_checkpoint_with_other_geometry(tiny_checkpoint, tmp_path):
    from drivelmm_o1.data import load_samples
    from drivelmm_o1_prune.__main__ import main
    tiny_cache(tmp_path / 'cache', load_samples()[:1])
    with pytest.raises(ValueError, match='32 layers'):
        main(['generate', '--config', 'fastv_76', '--checkpoint-dir', str(tiny_checkpoint), '--cache-dir', str(tmp_path / 'cache'),
              '--out', str(tmp_path / 'out'), '--limit', '1', '--device', 'cpu'])


# ------------------------------------------------------------------ shell script

def _bash():
    import shutil
    path = shutil.which('bash')
    if path is None:
        pytest.skip('bash not available')
    return path


def test_run_script_parses_and_runs_every_config_then_acc(tmp_path):
    """Dry run with a fake venv whose `python` only logs its arguments (no GPU, no model)."""
    import subprocess
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / 'scripts' / 'run_prune_4090.sh'
    bash = _bash()
    assert subprocess.run([bash, '-n', str(script)]).returncode == 0
    text = script.read_text(encoding='utf-8')
    assert 'set -euo pipefail' in text and 'nvidia-smi' in text and 'transformers==4.46.3' in text
    venv = tmp_path / 'venv'
    (venv / 'bin').mkdir(parents=True)
    log = tmp_path / 'calls.log'
    fake = venv / 'bin' / 'python'
    fake.write_text('#!/usr/bin/env bash\n'
                    'if [ "$1" = "-c" ]; then echo "python 3.x torch x transformers 4.46.3"; exit 0; fi\n'
                    f'echo "$@" >> "{log.as_posix()}"\n', encoding='utf-8', newline='\n')
    fake.chmod(0o755)
    env = dict(__import__('os').environ, VENV_PATH=venv.as_posix(), CHECKPOINT_DIR='CK', CACHE_DIR='CACHE',
               OUTPUT_DIR=(tmp_path / 'runs').as_posix(), BASE_RUN='BASE', SKIP_GPU_CHECK='1')
    result = subprocess.run([bash, str(script)], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = log.read_text().splitlines()
    names = ['mvpruner_153', 'mvpruner_76', 'fastv_153', 'fastv_76']
    assert calls == [f'-m drivelmm_o1_prune generate --config {n} --checkpoint-dir CK --cache-dir CACHE --out {(tmp_path / "runs").as_posix()} --batch-size 4 --device cuda:0' for n in names] + \
                    [f'-m drivelmm_o1_prune acc --run-dir {(tmp_path / "runs").as_posix()}/{n} --base-run BASE' for n in names]
    env['CONFIGS'] = 'fastv_76 nope'
    bad = subprocess.run([bash, str(script)], env=env, capture_output=True, text=True)
    assert bad.returncode != 0 and 'nope' in bad.stdout + bad.stderr
