"""CPU tests for internvl_baseline_bench: base / MVPruner / FastV quality benchmark."""
import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
# Built at run time so this file never spells the legacy module path (tests/test_scorer_guard.py scans it).
LEGACY_SCORER = 'internvl_benchmark' + '.scoring'
LEGACY_REPORT = 'internvl_benchmark' + '.report'


# ------------------------------------------------------------------ config

def test_five_fixed_methods_and_generation():
    from internvl_baseline_bench.config import METHODS, GENERATION, COUNT, VISUAL, LAYERS, SCHEMA
    from internvl_topk_benchmark.config import GENERATION as TOPK_GENERATION
    assert [m['name'] for m in METHODS] == ['base', 'mvpruner_153', 'mvpruner_76', 'fastv_153', 'fastv_76']
    assert [m['family'] for m in METHODS] == ['base', 'mvpruner', 'mvpruner', 'fastv', 'fastv']
    stages = {m['name']: m['stages'] for m in METHODS}
    assert stages['base'] == []
    assert stages['mvpruner_153'] == [dict(before=0, keep=262), dict(before=12, keep=45)]
    assert stages['mvpruner_76'] == [dict(before=0, keep=141), dict(before=12, keep=13)]
    assert stages['fastv_153'] == [dict(before=2, keep=153)]
    assert stages['fastv_76'] == [dict(before=2, keep=76)]
    assert [m['attention_layer'] for m in METHODS] == [None, 11, 11, 1, 1]
    assert (COUNT, VISUAL, LAYERS, SCHEMA) == (16817, 1536, 24, 'internvl-baseline-bench-v1')
    assert GENERATION == TOPK_GENERATION
    assert GENERATION['max_new_tokens'] == 512 and GENERATION['do_sample'] is False
    assert GENERATION['eos_token_id'] == 92542 and GENERATION['pad_token_id'] == 2


def test_attention_layer_is_the_layer_before_the_last_stage():
    from internvl_baseline_bench.config import METHODS
    for method in METHODS:
        if method['family'] != 'base':
            assert method['attention_layer'] == method['stages'][-1]['before'] - 1


def test_average_visual_tokens_over_24_layers():
    from internvl_baseline_bench.config import average_visual_tokens, layer_token_counts, method_config
    assert average_visual_tokens('base') == 1536.0
    assert average_visual_tokens('mvpruner_153') == 153.5
    assert average_visual_tokens('mvpruner_76') == 77.0
    assert average_visual_tokens('fastv_153') == 268.25
    assert round(average_visual_tokens('fastv_76'), 2) == 197.67
    counts = layer_token_counts(method_config('fastv_153'))
    assert len(counts) == 24 and counts[:2] == [1536, 1536] and set(counts[2:]) == {153}
    counts = layer_token_counts(method_config('mvpruner_76'))
    assert counts[:12] == [141] * 12 and counts[12:] == [13] * 12


def test_validate_options():
    from internvl_baseline_bench.config import validate_options, METHODS
    names = [m['name'] for m in METHODS]
    assert validate_options(list(reversed(names)), 8) == names  # canonical order
    assert validate_options(['fastv_76'], 1) == ['fastv_76']
    for bad in ([], ['base', 'base'], ['nope'], 'base', ['base', 3]):
        with pytest.raises(ValueError):
            validate_options(bad, 8)
    for batch in (0, -1, 1.5, True, '8'):
        with pytest.raises(ValueError):
            validate_options(['base'], batch)


def test_schedule_five_configs_use_the_fixed_gpu_assignment():
    from internvl_baseline_bench.config import build_schedule, METHODS
    names = [m['name'] for m in METHODS]
    plan = build_schedule(names, 20, 8)
    assert plan['mode'] == 'multi_config'
    gpu0, gpu1 = plan['tasks']
    assert [t['config'] for t in gpu0] == ['base', 'fastv_76']
    assert [t['config'] for t in gpu1] == ['mvpruner_153', 'mvpruner_76', 'fastv_153']
    for task in gpu0 + gpu1:
        assert task['batch_starts'] == [0, 8, 16] and task['finalize_in_worker'] is True


def test_schedule_subsets_keep_the_fixed_gpu_when_both_gpus_get_work():
    from internvl_baseline_bench.config import build_schedule
    plan = build_schedule(['mvpruner_153', 'base', 'fastv_153'], 16, 8)
    assert [[t['config'] for t in gpu] for gpu in plan['tasks']] == [['base'], ['mvpruner_153', 'fastv_153']]


def test_schedule_subset_that_would_idle_a_gpu_is_split_in_half():
    from internvl_baseline_bench.config import build_schedule
    plan = build_schedule(['base', 'fastv_76'], 16, 8)      # both are GPU 0 in the fixed map
    assert [[t['config'] for t in gpu] for gpu in plan['tasks']] == [['base'], ['fastv_76']]
    plan = build_schedule(['mvpruner_153', 'mvpruner_76', 'fastv_153'], 16, 8)   # all GPU 1 in the fixed map
    assert [[t['config'] for t in gpu] for gpu in plan['tasks']] == [['mvpruner_153', 'mvpruner_76'], ['fastv_153']]


def test_schedule_single_config_is_sharded_by_batches():
    from internvl_baseline_bench.config import build_schedule
    plan = build_schedule(['mvpruner_76'], 40, 8)
    assert plan['mode'] == 'sharded_single_config'
    first, second = (t[0] for t in plan['tasks'])
    assert first['batch_starts'] + second['batch_starts'] == [0, 8, 16, 24, 32]
    assert not set(first['batch_starts']) & set(second['batch_starts'])
    assert first['finalize_in_worker'] is False and second['finalize_in_worker'] is False
    one = build_schedule(['base'], 8, 8)
    assert one['mode'] == 'multi_config' and one['tasks'][0][0]['finalize_in_worker'] is True and one['tasks'][1] == []
    assert build_schedule([], 8, 8) == dict(mode='empty', tasks=[])


# ------------------------------------------------------------------ selection

def test_fastv_indices_top_k_stable_and_in_visual_order():
    from internvl_baseline_bench.selection import fastv_indices
    scores = torch.tensor([[0.1, 0.9, 0.5, 0.9, 0.2, 0.5]])
    # ties keep the lower index first; selected IDs are restored to ascending visual order
    assert fastv_indices(scores, 3).tolist() == [[1, 2, 3]]
    assert fastv_indices(scores, 2).tolist() == [[1, 3]]
    assert fastv_indices(scores, 6).tolist() == [[0, 1, 2, 3, 4, 5]]
    batch = torch.tensor([[3., 1., 2.], [1., 2., 3.]])
    assert fastv_indices(batch, 2).tolist() == [[0, 2], [1, 2]]


def test_fastv_indices_rejects_invalid_input():
    from internvl_baseline_bench.selection import fastv_indices
    good = torch.rand(2, 5)
    for bad in (torch.arange(5)[None], torch.rand(5), torch.rand(2, 5, 1),
                torch.tensor([[1., float('nan'), 2.]]), torch.tensor([[1., float('inf'), 2.]])):
        with pytest.raises(ValueError):
            fastv_indices(bad, 2)
    for keep in (0, 6, -1, 1.5, True):
        with pytest.raises(ValueError):
            fastv_indices(good, keep)


# ------------------------------------------------------------------ batch store

def make_run(root, count=3, batch=2, answers=None):
    from internvl_baseline_bench.state import initialize
    from internvl_benchmark.store import identity
    rows = [dict(sample_id=f'test-{i}', eval_id=i, question=f'q{i}', answer=(answers[i] if answers else 'a'))
            for i in range(count)]
    experiment = dict(count=count, batch_size=batch, mapping=identity(rows))
    return initialize(root, experiment, rows, 'measure'), rows


def record(row, config='mvpruner_153', prediction='x'):
    from internvl_baseline_bench.config import method_config
    stages = [dict(before=s['before'], keep=s['keep'], indices=list(range(s['keep'])),
                   camera_counts=[sum(i // 256 == c for i in range(s['keep'])) for c in range(6)])
              for s in method_config(config)['stages']]
    return dict(sample_id=row['sample_id'], eval_id=row['eval_id'], question=row['question'], reference=row['answer'],
                prediction=prediction, generated_ids=[7, 92542], generated_length=2, stop_reason='eos', stages=stages)


def test_batch_store_commit_load_and_reject_quota(tmp_path):
    from internvl_baseline_bench.state import BatchStore
    run, rows = make_run(tmp_path)
    store = BatchStore(tmp_path, run, 'mvpruner_153')
    store.commit(0, [record(r) for r in rows[:2]], dict(attempt='a'))
    assert [r['sample_id'] for r in store.load(0)['rows']] == ['test-0', 'test-1']
    with pytest.raises(ValueError):
        store.commit(0, [record(r) for r in rows[:2]], dict(attempt='a'))
    bad = [dict(record(r), quota=3) for r in rows[2:]]
    with pytest.raises(ValueError, match='quota'):
        store.commit(2, bad, dict(attempt='a'))


def test_batch_store_checks_stage_policy_and_corruption(tmp_path):
    from internvl_baseline_bench.state import BatchStore
    from internvl_benchmark.store import atomic_json, read_json
    run, rows = make_run(tmp_path)
    store = BatchStore(tmp_path, run, 'fastv_76')
    wrong = [record(r, 'fastv_153') for r in rows[:2]]
    with pytest.raises(ValueError):
        store.commit(0, wrong, dict(attempt='a'))
    base = BatchStore(tmp_path, run, 'base')
    with pytest.raises(ValueError):
        base.commit(0, [record(r, 'fastv_76') for r in rows[:2]], dict(attempt='a'))
    base.commit(0, [dict(record(r, 'base'), stages=[]) for r in rows[:2]], dict(attempt='a'))
    path = base.folder / 'batches' / '000000.json'
    value = read_json(path)
    value['payload']['rows'][0]['prediction'] = 'changed'
    atomic_json(path, value)
    with pytest.raises(ValueError):
        base.load(0)


def test_stage_indices_must_be_nested_sorted_and_counted(tmp_path):
    from internvl_baseline_bench.state import BatchStore
    run, rows = make_run(tmp_path)
    store = BatchStore(tmp_path, run, 'mvpruner_76')
    good = [record(r, 'mvpruner_76') for r in rows[:2]]
    unsorted = json.loads(json.dumps(good))
    unsorted[0]['stages'][0]['indices'][:2] = [1, 0]
    with pytest.raises(ValueError):
        store.commit(0, unsorted, dict(attempt='a'))
    not_nested = json.loads(json.dumps(good))
    not_nested[0]['stages'][1]['indices'] = list(range(500, 513))
    not_nested[0]['stages'][1]['camera_counts'] = [0, 0, 13, 0, 0, 0]
    with pytest.raises(ValueError):
        store.commit(0, not_nested, dict(attempt='a'))
    miscounted = json.loads(json.dumps(good))
    miscounted[0]['stages'][0]['camera_counts'] = [140, 1, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        store.commit(0, miscounted, dict(attempt='a'))
    store.commit(0, good, dict(attempt='a'))


def commit_all(store, rows, config):
    for start in range(0, len(rows), store.batch):
        store.commit(start, [record(r, config) for r in rows[start:start + store.batch]], dict(attempt='a'))


def test_finalize_writes_predictions_without_stages_or_quota(tmp_path):
    from internvl_baseline_bench.state import BatchStore
    from internvl_benchmark.store import read_jsonl
    run, rows = make_run(tmp_path)
    store = BatchStore(tmp_path, run, 'fastv_76')
    commit_all(store, rows, 'fastv_76')
    store.finalize()
    predictions = read_jsonl(store.folder / 'predictions.jsonl')
    assert len(predictions) == 3
    assert all('stages' not in r and 'quota' not in r for r in predictions)
    assert set(predictions[0]) == {'sample_id', 'eval_id', 'question', 'reference', 'prediction',
                                   'generated_ids', 'generated_length', 'stop_reason'}
    stages = read_jsonl(store.folder / 'stages.jsonl')
    assert [s['sample_id'] for s in stages] == ['test-0', 'test-1', 'test-2']
    assert [s['keep'] for s in stages[0]['stages']] == [76]
    assert len(store.finalized_rows()) == 3
    store.finalize()  # idempotent


def test_finalize_requires_every_batch_and_detects_tampering(tmp_path):
    from internvl_baseline_bench.state import BatchStore
    run, rows = make_run(tmp_path)
    store = BatchStore(tmp_path, run, 'base')
    store.commit(0, [dict(record(r, 'base'), stages=[]) for r in rows[:2]], dict(attempt='a'))
    with pytest.raises(ValueError, match='Incomplete'):
        store.finalize()
    store.commit(2, [dict(record(r, 'base'), stages=[]) for r in rows[2:]], dict(attempt='a'))
    store.finalize()
    path = store.folder / 'predictions.jsonl'
    path.write_text(path.read_text(encoding='utf-8').replace('"x"', '"y"'), encoding='utf-8')
    with pytest.raises(ValueError, match='checksum'):
        store.finalized_rows()


def test_final_predictions_pass_drivevqa_eval_validation(tmp_path):
    from drivevqa_eval.score import validate_rows
    from internvl_baseline_bench.state import BatchStore
    run, rows = make_run(tmp_path)
    store = BatchStore(tmp_path, run, 'mvpruner_153')
    commit_all(store, rows, 'mvpruner_153')
    store.finalize()
    key = [dict(sample_id=r['sample_id'], eval_id=r['eval_id'], question=r['question'], reference='a', acc_type=None) for r in rows]
    assert validate_rows(store.finalized_rows(), key) == {r['sample_id']: 'x' for r in rows}


def test_initialize_resume_identity(tmp_path):
    from internvl_baseline_bench.state import initialize, read_run
    run, rows = make_run(tmp_path)
    assert read_run(tmp_path)['fingerprint'] == run['fingerprint']
    with pytest.raises(FileExistsError):
        initialize(tmp_path, run['experiment'], rows, 'measure')
    assert initialize(tmp_path, run['experiment'], rows, 'resume')['fingerprint'] == run['fingerprint']
    with pytest.raises(ValueError):
        initialize(tmp_path, dict(run['experiment'], batch_size=3), rows, 'resume')


# ------------------------------------------------------------------ engine (tiny native InternLM2, CPU FP32)

@pytest.fixture(scope='module')
def native_type():
    import requests
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cache = Path.home() / '.cache' / 'internvl-online-native-fixture'
    cache.mkdir(parents=True, exist_ok=True)
    for name in ('modeling_internlm2.py', 'configuration_internlm2.py'):
        path = cache / name
        if not path.exists():
            r = requests.get('https://huggingface.co/OpenGVLab/InternVL2_5-2B/resolve/'
                             '573169ee54df216786bb9a189e9a32a060a008cf/' + name, timeout=45)
            r.raise_for_status()
            path.write_text(r.text, encoding='utf-8')
    model = get_class_from_dynamic_module('modeling_internlm2.InternLM2ForCausalLM', str(cache))
    config = get_class_from_dynamic_module('configuration_internlm2.InternLM2Config', str(cache))
    return model, config


def tiny(native_type):
    cls, cfg = native_type
    torch.manual_seed(8)
    return cls(cfg(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                   num_key_value_heads=2, max_position_embeddings=256)).eval()


def small_rows():
    rows = [dict(input_ids=[1] + [5] * 12 + [7, 8], image_positions=list(range(1, 13)), question_positions=[13]),
            dict(input_ids=[1, 9] + [5] * 12 + [7, 8], image_positions=list(range(2, 14)), question_positions=[14])]
    for row in rows:
        row['query_position'] = len(row['input_ids']) - 1
    return rows, torch.randn(2, 12, 32)


def wide_rows(visual=96):
    rows = [dict(input_ids=[1] + [5] * visual + [7, 8], image_positions=list(range(1, visual + 1)), question_positions=[visual + 1]),
            dict(input_ids=[1, 9] + [5] * visual + [7, 8], image_positions=list(range(2, visual + 2)), question_positions=[visual + 2])]
    for row in rows:
        row['query_position'] = len(row['input_ids']) - 1
    return rows, torch.randn(2, visual, 32)


BASE12 = dict(name='base', family='base', visual_tokens=12, stages=[], attention_layer=None)
FASTV12 = dict(name='fastv_5', family='fastv', visual_tokens=12, stages=[dict(before=2, keep=5)], attention_layer=1)
MV96 = dict(name='mv_18_6', family='mvpruner', visual_tokens=96,
            stages=[dict(before=0, keep=18), dict(before=2, keep=6)], attention_layer=1)


def session_for(native_type, method, rows, batch=2, new=5):
    from internvl_baseline_bench.engine import BaselinePruningSession
    model = tiny(native_type)
    return model, BaselinePruningSession(model, method, batch_capacity=batch,
                                         max_prompt_length=max(len(r['input_ids']) for r in rows), max_new_tokens=new)


def cached_equals_recompute(session, rows, features, steps=3):
    with torch.inference_mode():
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


def test_base_cached_matches_uncached_and_native_forward(native_type):
    from internvl_benchmark.adapter import fuse_and_compact
    rows, features = small_rows()
    model, session = session_for(native_type, BASE12, rows)
    with torch.inference_mode():
        fused = fuse_and_compact(model, rows, features, topk=False)
        native = model._native_forward(inputs_embeds=fused['inputs_embeds'], attention_mask=fused['attention_mask'],
                                       position_ids=fused['prompt_positions'], use_cache=False).logits[:, -1:]
        actual, _ = session.prefill(rows, features, use_cache=False)
        torch.testing.assert_close(actual, native, atol=2e-6, rtol=2e-5)
    past = cached_equals_recompute(session, rows, features)
    assert session.layer_counts == [12] * 4 and session.stages == {}
    assert [p[0].shape[-2] for p in past] == [16] * 4
    session.close()


def test_fastv_cached_matches_uncached_and_layer_budgets(native_type):
    rows, features = small_rows()
    _, session = session_for(native_type, FASTV12, rows)
    past = cached_equals_recompute(session, rows, features)
    assert session.layer_counts == [12, 12, 5, 5]                # layers 0-1 see every visual token
    assert [p[0].shape[-2] for p in past] == [16, 16, 16 - 12 + 5, 16 - 12 + 5]
    assert set(session.stages) == {'2'} and session.stages['2'].shape == (2, 5)
    session.close()


def test_fastv_selects_top_k_of_last_token_attention_and_checks_it_against_full_attention(native_type):
    from internvl_baseline_bench.selection import fastv_indices
    rows, features = small_rows()
    _, session = session_for(native_type, FASTV12, rows)
    with torch.inference_mode():
        session.prefill(rows[:1], features[:1])
        pairs = session.attention_diagnostics()
        assert len(pairs) == 1
        torch.testing.assert_close(pairs[0][0], pairs[0][1], atol=1e-5, rtol=1e-5)
        session.prefill(rows, features)
        assert session._last_query.sum(1).tolist() == [1, 1]
        assert session._last_query.nonzero()[:, 1].tolist() == [15, 15]   # left-padded: final column
        assert torch.equal(session.stages['2'], fastv_indices(session._ranking, 5))
    session.close()


def test_fastv_rejects_a_last_query_on_a_visual_token_or_out_of_range(native_type):
    rows, features = small_rows()
    _, session = session_for(native_type, FASTV12, rows)
    with torch.inference_mode():
        for position in (3, 99, -1):
            broken = [dict(rows[0], query_position=position), rows[1]]
            with pytest.raises(ValueError, match='last-query'):
                session.prefill(broken, features)
        missing = [{k: v for k, v in rows[0].items() if k != 'query_position'}, rows[1]]
        with pytest.raises(ValueError, match='query_position'):
            session.prefill(missing, features)
    session.close()


def test_compaction_keeps_original_rope_positions(native_type, monkeypatch):
    import internvl_baseline_bench.engine as engine
    rows, features = small_rows()
    _, session = session_for(native_type, FASTV12, rows)
    seen = []
    original = engine._compact
    monkeypatch.setattr(engine, '_compact', lambda state, selected, total: _spy(seen, original, state, selected, total))
    with torch.inference_mode():
        session.prefill(rows, features)
    before, after, selected = seen[0]
    for r, row in enumerate(rows):
        pad = before['valid'].shape[1] - len(row['input_ids'])
        keep = sorted(set(range(len(row['input_ids']))) - set(row['image_positions']) |
                      {row['image_positions'][i] for i in selected[r].tolist()})
        assert after['pos'][r][after['valid'][r]].tolist() == keep
        assert before['pos'][r][pad:].tolist() == list(range(len(row['input_ids'])))
    session.close()


def _spy(seen, original, state, selected, total):
    result = original(state, selected, total)
    seen.append((state, result, selected))
    return result


def test_mvpruner_two_stage_cached_matches_uncached_and_keeps_every_camera(native_type):
    rows, features = wide_rows()
    model, session = session_for(native_type, MV96, rows, new=5)
    past = cached_equals_recompute(session, rows, features)
    assert session.layer_counts == [18, 18, 6, 6]
    assert [p[0].shape[-2] for p in past] == [100 - 96 + n for n in (18, 18, 6, 6)]
    stage1, stage2 = session.stages['0'], session.stages['2']
    assert stage1.shape == (2, 18) and stage2.shape == (2, 6)
    for r in range(2):
        assert set(stage2[r].tolist()) <= set(stage1[r].tolist())
        assert {i // 16 for i in stage1[r].tolist()} == set(range(6))
        assert {i // 16 for i in stage2[r].tolist()} == set(range(6))
    with torch.inference_mode():
        session.prefill(rows[:1], features[:1])
        pairs = session.attention_diagnostics()
    assert len(pairs) == 1
    torch.testing.assert_close(pairs[0][0], pairs[0][1], atol=1e-5, rtol=1e-5)
    session.close()


def test_batched_equals_single_with_frozen_selection(native_type):
    rows, features = small_rows()
    _, session = session_for(native_type, FASTV12, rows)
    with torch.inference_mode():
        batched, _ = session.prefill(rows, features)
        frozen = {k: v.clone() for k, v in session.stages.items()}
        for i in range(2):
            single, _ = session.prefill(rows[i:i + 1], features[i:i + 1],
                                        frozen_stages={k: v[i:i + 1] for k, v in frozen.items()})
            torch.testing.assert_close(batched[i:i + 1], single, atol=1e-5, rtol=1e-5)
    session.close()


def test_unknown_family_and_inconsistent_method_are_rejected(native_type):
    from internvl_baseline_bench.engine import BaselinePruningSession
    rows, _ = small_rows()
    model = tiny(native_type)
    with pytest.raises(ValueError):
        BaselinePruningSession(model, dict(FASTV12, family='v2drop'), batch_capacity=2, max_prompt_length=16)
    with pytest.raises(ValueError):
        BaselinePruningSession(model, dict(FASTV12, attention_layer=0), batch_capacity=2, max_prompt_length=16)


@pytest.mark.parametrize('method,builder', [(BASE12, small_rows), (FASTV12, small_rows), (MV96, wide_rows)])
def test_generate_batch_rows_have_scoring_fields_and_no_quota(native_type, monkeypatch, method, builder):
    import internvl_baseline_bench.config as config
    from internvl_baseline_bench.engine import generate_batch
    rows, features = builder()
    model, session = session_for(native_type, method, rows, new=4)

    class Tok:
        def decode(self, ids, **kw):
            return ' '.join(map(str, ids))
    monkeypatch.setattr(config, 'GENERATION', dict(config.GENERATION, eos_token_id=63))
    result = generate_batch(model, Tok(), rows, features, method, session=session, max_new_tokens=4)
    assert len(result) == 2
    for record_ in result:
        assert 'quota' not in record_
        assert {'prediction', 'generated_ids', 'generated_length', 'stop_reason', 'stages'} <= set(record_)
        assert 1 <= record_['generated_length'] <= 4 and record_['generated_length'] == len(record_['generated_ids'])
        assert record_['stop_reason'] == ('eos' if record_['generated_ids'][-1] == 63 else 'length')
        assert [s['keep'] for s in record_['stages']] == [s['keep'] for s in method['stages']]
        for stage in record_['stages']:
            assert stage['indices'] == sorted(set(stage['indices']))
            assert sum(stage['camera_counts']) == stage['keep']
    session.close()


def test_generate_batch_rejects_budget_above_capacity(native_type):
    from internvl_baseline_bench.engine import generate_batch
    rows, features = small_rows()
    model, session = session_for(native_type, BASE12, rows, new=3)
    with pytest.raises(ValueError, match='capacity'):
        generate_batch(model, object(), rows, features, BASE12, session=session, max_new_tokens=4)
    session.close()


# ------------------------------------------------------------------ worker

def fake_cache(count):
    array = np.zeros((6, 256, 2048), dtype=np.float16)
    return [array] * count


def test_execute_config_commits_batches_and_finalizes(tmp_path):
    from internvl_baseline_bench.state import BatchStore
    from internvl_baseline_bench.worker import execute_config
    from internvl_benchmark.store import read_jsonl
    run, rows = make_run(tmp_path, count=5, batch=2)
    rows = [dict(r, feature_index=i) for i, r in enumerate(rows)]
    calls = []

    def generate(model, tokenizer, batch, features, method, *, session=None, max_new_tokens=512):
        calls.append([r['sample_id'] for r in batch])
        return [{k: v for k, v in record(r, 'fastv_76').items()
                 if k not in ('sample_id', 'eval_id', 'question', 'reference')} for r in batch]

    task = dict(config='fastv_76', batch_starts=[0, 2, 4], finalize_in_worker=True)
    execute_config(tmp_path, run, task, rows, None, None, fake_cache(5), 'attempt-1', generate_fn=generate)
    assert calls == [['test-0', 'test-1'], ['test-2', 'test-3'], ['test-4']]
    store = BatchStore(tmp_path, run, 'fastv_76')
    assert len(read_jsonl(store.folder / 'predictions.jsonl')) == 5 and len(store.finalized_rows()) == 5
    calls.clear()
    execute_config(tmp_path, run, task, rows, None, None, fake_cache(5), 'attempt-2', generate_fn=generate)
    assert calls == []  # resume: everything already committed


def test_execute_config_resumes_only_missing_batches_and_shards_do_not_finalize(tmp_path):
    from internvl_baseline_bench.state import BatchStore
    from internvl_baseline_bench.worker import execute_config
    run, rows = make_run(tmp_path, count=4, batch=2)
    rows = [dict(r, feature_index=i) for i, r in enumerate(rows)]
    calls = []

    def generate(model, tokenizer, batch, features, method, *, session=None, max_new_tokens=512):
        calls.append(batch[0]['sample_id'])
        return [{k: v for k, v in dict(record(r, 'base'), stages=[]).items()
                 if k not in ('sample_id', 'eval_id', 'question', 'reference')} for r in batch]

    first = dict(config='base', batch_starts=[0], finalize_in_worker=False)
    second = dict(config='base', batch_starts=[2], finalize_in_worker=False)
    execute_config(tmp_path, run, first, rows, None, None, fake_cache(4), 'a', generate_fn=generate)
    store = BatchStore(tmp_path, run, 'base')
    assert not (store.folder / 'predictions.jsonl').exists()
    execute_config(tmp_path, run, second, rows, None, None, fake_cache(4), 'b', generate_fn=generate)
    assert calls == ['test-0', 'test-2'] and not (store.folder / 'complete.json').exists()
    store.finalize()
    assert len(store.finalized_rows()) == 4


def test_execute_config_rejects_a_batch_that_contains_quota(tmp_path):
    from internvl_baseline_bench.worker import execute_config
    run, rows = make_run(tmp_path, count=2, batch=2)
    rows = [dict(r, feature_index=i) for i, r in enumerate(rows)]

    def generate(model, tokenizer, batch, features, method, *, session=None, max_new_tokens=512):
        return [dict({k: v for k, v in record(r, 'fastv_76').items()
                      if k not in ('sample_id', 'eval_id', 'question', 'reference')}, quota=2) for r in batch]

    with pytest.raises(ValueError, match='quota'):
        execute_config(tmp_path, run, dict(config='fastv_76', batch_starts=[0], finalize_in_worker=True),
                       rows, None, None, fake_cache(2), 'a', generate_fn=generate)


# ------------------------------------------------------------------ preflight

def test_preflight_refuses_cpu_models(native_type):
    from internvl_baseline_bench.preflight import numerical_preflight
    rows, features = small_rows()
    model, session = session_for(native_type, FASTV12, rows)
    with pytest.raises(RuntimeError, match='CUDA'):
        numerical_preflight(model, None, rows, None, FASTV12, 2, session)
    session.close()


# ------------------------------------------------------------------ reporting

METRICS = ('BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR', 'ROUGE-L', 'CIDEr')


def fake_result(scale, acc):
    metrics = {name: scale * (i + 1) / 10 for i, name in enumerate(METRICS)}
    acc_group = lambda v: dict(correct=int(v * 100), count=100, acc=v, majority_baseline=0.5)
    return dict(metrics=metrics,
                metrics_display={n: round(v / 10 if n == 'CIDEr' else v, 6) for n, v in metrics.items()},
                acc=dict(overall=acc_group(acc), yes_no=acc_group(acc), labels=acc_group(acc), by_type={}),
                diagnostics=dict(prediction_count=3, empty_prediction_count=0),
                scoring_identity=dict(pycocoevalcap_version='1.2'))


def test_relative_average_matches_hand_calculation():
    from internvl_baseline_bench.reporting import relative_average
    base = fake_result(1.0, 0.8)
    other = fake_result(0.5, 0.4)
    # every one of the five indicators is exactly half of the base
    assert relative_average(other, base) == pytest.approx(50.0)
    better = fake_result(1.0, 0.8)
    better['metrics']['BLEU-4'] *= 2          # 200 %, the other four stay 100 % -> mean 120 %
    assert relative_average(better, base) == pytest.approx(120.0)
    assert relative_average(base, base) == pytest.approx(100.0)
    unrelated = fake_result(1.0, 0.8)
    unrelated['metrics']['BLEU-1'] = 99.0     # BLEU-1..3 are not part of Rel. Avg
    assert relative_average(unrelated, base) == pytest.approx(100.0)


def test_relative_average_rejects_a_zero_base_metric():
    from internvl_baseline_bench.reporting import relative_average
    base = fake_result(1.0, 0.8)
    base['metrics']['CIDEr'] = 0.0
    with pytest.raises(ValueError):
        relative_average(fake_result(1.0, 0.8), base)


def finish_config(root, run, rows, config, prediction='x'):
    from internvl_baseline_bench.state import BatchStore
    store = BatchStore(root, run, config)
    for start in range(0, len(rows), store.batch):
        store.commit(start, [record(r, config, prediction) for r in rows[start:start + store.batch]], dict(attempt='a'))
    store.finalize()


def test_score_results_summary_with_and_without_base(tmp_path):
    from internvl_baseline_bench.reporting import score_results
    from internvl_benchmark.store import read_json
    run, rows = make_run(tmp_path)
    finish_config(tmp_path, run, rows, 'fastv_76', 'f')
    seen = []

    def scorer(predictions, expected_count):
        seen.append((len(predictions), expected_count, any('quota' in p for p in predictions)))
        return fake_result(1.0, 0.8) if predictions[0]['prediction'] == 'b' else fake_result(0.5, 0.4)

    info = score_results(tmp_path, scorer=scorer)
    assert seen == [(3, 3, False)]
    [item] = info['results']
    assert item['config'] == 'fastv_76' and item['family'] == 'fastv'
    assert item['avg_visual_tokens'] == pytest.approx(197.666667, abs=1e-5)
    assert item['rel_avg_pct'] is None
    assert item['eos_count'] == 3 and item['mean_generated_length'] == 2.0
    assert item['acc_overall'] == 0.4 and item['BLEU-4'] == pytest.approx(0.2) and item['CIDEr'] == pytest.approx(0.35)
    assert item['display_CIDEr'] == pytest.approx(0.035)
    metrics = read_json(tmp_path / 'configs' / 'fastv_76' / 'metrics.json')
    assert len(metrics['predictions_sha256']) == 64 and metrics['result']['acc']['overall']['acc'] == 0.4
    finish_config(tmp_path, run, rows, 'base', 'b')
    info = score_results(tmp_path, scorer=scorer)
    by_name = {r['config']: r for r in info['results']}
    assert [r['config'] for r in info['results']] == ['base', 'fastv_76']
    assert by_name['base']['rel_avg_pct'] == pytest.approx(100.0)
    assert by_name['fastv_76']['rel_avg_pct'] == pytest.approx(50.0)
    rows_csv = (Path(info['directory']) / 'summary.csv').read_text(encoding='utf-8').splitlines()
    assert rows_csv[0].split(',')[:3] == ['config', 'family', 'avg_visual_tokens'] and len(rows_csv) == 3


def test_score_results_reuses_metrics_for_identical_predictions(tmp_path):
    from internvl_baseline_bench.reporting import score_results
    run, rows = make_run(tmp_path)
    finish_config(tmp_path, run, rows, 'base')
    calls = []

    def scorer(predictions, expected_count):
        calls.append(1)
        return fake_result(1.0, 0.8)

    score_results(tmp_path, scorer=scorer)
    score_results(tmp_path, scorer=scorer)
    assert len(calls) == 1


def test_score_results_with_the_real_scorer_on_a_tiny_key(tmp_path):
    import shutil
    if shutil.which('java') is None or importlib.util.find_spec('pycocoevalcap') is None:
        pytest.skip('needs Java and pycocoevalcap==1.2')
    import drivevqa_eval.score as score
    from internvl_baseline_bench.reporting import score_results
    answers = ['the car is red', 'a bus is parked', 'two people walk']
    run, rows = make_run(tmp_path, answers=answers)
    from internvl_baseline_bench.state import BatchStore
    store = BatchStore(tmp_path, run, 'base')
    for start in (0, 2):
        store.commit(start, [record(r, 'base', r['answer']) for r in rows[start:start + 2]], dict(attempt='a'))
    store.finalize()
    key = [dict(sample_id=r['sample_id'], eval_id=r['eval_id'], question=r['question'], reference=r['answer'], acc_type='yes_no')
           for r in rows]
    info = score_results(tmp_path, scorer=lambda predictions, expected_count: score.score_rows(predictions, expected_count, key=key))
    item = info['results'][0]
    assert item['config'] == 'base' and item['rel_avg_pct'] == pytest.approx(100.0)
    assert item['BLEU-4'] == pytest.approx(1.0) and item['CIDEr'] > 0 and item['acc_overall'] == 1.0


def test_score_results_defaults_to_drivevqa_eval_not_the_legacy_scorer():
    text = (ROOT / 'internvl_baseline_bench' / 'reporting.py').read_text(encoding='utf-8')
    assert 'from drivevqa_eval.score import score_rows' in text
    assert LEGACY_SCORER not in text and LEGACY_REPORT not in text


def test_bundle_results_archives_completed_configs(tmp_path):
    import zipfile
    from internvl_baseline_bench.reporting import score_results, bundle_results
    run, rows = make_run(tmp_path)
    finish_config(tmp_path, run, rows, 'base')
    score_results(tmp_path, scorer=lambda p, expected_count: fake_result(1.0, 0.8))
    archive = bundle_results(tmp_path)
    names = zipfile.ZipFile(archive).namelist()
    for name in ('run.json', 'inputs.jsonl', 'configs/base/predictions.jsonl', 'configs/base/stages.jsonl',
                 'configs/base/metrics.json', 'configs/base/complete.json'):
        assert name in names
    assert not any('/batches/' in n for n in names)


# ------------------------------------------------------------------ runtime

def test_execution_identity_covers_new_and_reused_inference_code():
    from internvl_baseline_bench.runtime import execution_identity
    sources = execution_identity()['sources']
    for name in ('internvl_baseline_bench/engine.py', 'internvl_baseline_bench/selection.py',
                 'internvl_baseline_bench/config.py', 'internvl_online_pruning/engine.py',
                 'internvl_online_pruning/selection.py', 'internvl_benchmark/adapter.py'):
        assert name in sources


def test_launch_workers_uses_the_schedule_and_one_gpu_per_rank(tmp_path, monkeypatch):
    import internvl_baseline_bench.runtime as runtime
    import internvl_baseline_bench.artifacts as artifacts
    from internvl_benchmark.store import atomic_json
    run, rows = make_run(tmp_path, count=17, batch=8)
    atomic_json(tmp_path / 'execution.json', {})
    atomic_json(tmp_path / 'requested.json', dict(configs=['base', 'fastv_76'], mode='measure'))
    monkeypatch.setattr(runtime, 'assert_execution', lambda run: None)
    monkeypatch.setattr(artifacts, 'assert_execution_receipt', lambda *args: None)
    monkeypatch.setattr(runtime, 'ensure_idle', lambda root: None)
    launched = []

    class Process:
        pid = 992345

        def poll(self):
            return 0

    monkeypatch.setattr(runtime.subprocess, 'Popen',
                        lambda args, **kw: launched.append((kw['env']['CUDA_VISIBLE_DEVICES'], args)) or Process())
    monkeypatch.setattr(runtime.tempfile, 'gettempdir', lambda: str(tmp_path / 'registry'))
    schedule = runtime.launch_workers(tmp_path / 'run.json')
    assert [t['config'] for t in schedule['assignments']['0']] == ['base']
    assert [t['config'] for t in schedule['assignments']['1']] == ['fastv_76']
    assert [g for g, _ in launched] == ['0', '1']
    assert all('internvl_baseline_bench.worker' in a for _, a in launched)


def test_cli_modes_and_options():
    from internvl_baseline_bench.runtime import parse_args
    from internvl_baseline_bench.config import METHODS
    args = parse_args(['auto', '--output-root', '/tmp/x'])
    assert args.mode == 'auto' and args.batch_size == 8 and args.configs == [m['name'] for m in METHODS]
    args = parse_args(['run', '--output-root', '/tmp/x', '--configs', 'base', 'fastv_76', '--batch-size', '4',
                       '--adapter-repo', 'r', '--adapter-revision', 'v', '--merged-model-input', 'm',
                       '--projected-cache-input', 'c', '--prepared-input', 'p'])
    assert (args.mode, args.configs, args.batch_size) == ('run', ['base', 'fastv_76'], 4)
    assert (args.adapter_repo, args.adapter_revision, args.merged_model_input,
            args.projected_cache_input, args.prepared_input) == ('r', 'v', 'm', 'c', 'p')
    for mode in ('prepare', 'report'):
        assert parse_args([mode, '--output-root', '/tmp/x']).mode == mode
    with pytest.raises(SystemExit):
        parse_args(['bogus', '--output-root', '/tmp/x'])


# ------------------------------------------------------------------ notebook and scope guards

BUILDER = ROOT / 'scripts' / 'build_internvl_baseline_bench_notebook.py'
NOTEBOOK = ROOT / 'notebooks' / 'kaggle_internvl_baseline_bench.ipynb'


def load_builder():
    spec = importlib.util.spec_from_file_location('baseline_bench_notebook_builder', BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_notebook_is_output_free_reproducible_and_parses():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    assert notebook == load_builder().make_notebook()
    codes = [c for c in notebook['cells'] if c['cell_type'] == 'code']
    assert len(codes) == 8
    for cell in codes:
        ast.parse(''.join(cell['source']))
        assert cell['execution_count'] is None and cell['outputs'] == []


def test_notebook_installs_scorer_dependencies_and_lists_packages():
    notebook = load_builder().make_notebook()
    codes = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
    setup = codes[0]
    assert "'drivevqa_eval'" in setup and "'internvl_baseline_bench'" in setup
    assert 'pycocoevalcap==1.2' in setup and 'default-jre-headless' in setup
    namespace = {'Path': Path, 'OUTPUT_ROOT': Path('/tmp/bench')}
    exec(codes[1], namespace)
    assert namespace['CONFIGS'] == ['base', 'mvpruner_153', 'mvpruner_76', 'fastv_153', 'fastv_76']
    assert namespace['BATCH_SIZE'] == 8 and namespace['MODE'] == 'auto'
    for name in ('ADAPTER_REPO', 'ADAPTER_REVISION', 'MERGED_MODEL_INPUT', 'PROJECTED_CACHE_INPUT', 'PREPARED_INPUT'):
        assert namespace[name] == ''
    text = '\n'.join(codes)
    assert text.index('prepare_run(') < text.index('launch_workers(') < text.index('wait_workers(') \
        < text.index('finalize_results(') < text.index('score_results(') < text.index('bundle_results(')
    assert LEGACY_SCORER not in text and LEGACY_REPORT not in text


def test_new_code_never_imports_the_legacy_scorer_or_measures_efficiency():
    import re
    legacy = re.compile(r'internvl_benchmark\.(scoring|report)\b|from\s+internvl_benchmark\s+import[^\n]*\b(scoring|report)\b')
    files = sorted((ROOT / 'internvl_baseline_bench').glob('*.py')) + [BUILDER]
    assert len(files) >= 10
    for path in files:
        text = path.read_text(encoding='utf-8')
        assert not legacy.search(text), path
        for forbidden in ('cuda.Event', 'max_memory_allocated', 'max_memory_reserved'):
            assert forbidden not in text, (path, forbidden)
