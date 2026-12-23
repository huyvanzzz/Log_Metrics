"""CPU tests for internvl_efficiency: single-GPU efficiency benchmark (prefill, decode, FLOPs, KV cache).

Timing numbers need the real RTX 4090; these tests check the harness logic, the maths and the plumbing on a tiny
native InternLM2 (24 layers, CPU FP32) with a CPU clock that has the same record()/elapsed_time() interface.
"""
import csv
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ['base', 'mvpruner_153', 'mvpruner_76', 'fastv_153', 'fastv_76']


# ------------------------------------------------------------------ config

def test_config_constants_and_the_five_configurations():
    from internvl_efficiency import config
    from internvl_baseline_bench.config import METHODS
    assert list(config.CONFIGS) == CONFIGS == [m['name'] for m in METHODS]
    assert (config.SAMPLE_COUNT, config.SAMPLE_SEED, config.WARMUP, config.DECODE_STEPS) == (2000, 42, 10, 32)
    assert not hasattr(config, 'MAX_NEW_TOKENS')                       # natural-EOS decoding is gone
    assert config.EOS_TOKEN_ID == 92542 and config.VISUAL_TOKENS == 1536 and config.LAYERS == 24
    assert (config.KV_HEADS, config.HEAD_DIM, config.DTYPE_BYTES) == (8, 128, 2)
    assert config.SAMPLE_FILE == 'efficiency_sample_ids.json'
    assert config.validate_configs(['fastv_76', 'base']) == ['base', 'fastv_76']  # canonical order
    for bad in ([], ['base', 'base'], ['nope'], 'base'):
        with pytest.raises(ValueError):
            config.validate_configs(bad)


# ------------------------------------------------------------------ sampling

def full_rows(frames=189, per_frame=4, step=10):
    rows = []
    for f in range(frames):
        for j in range(per_frame):
            rows.append(dict(sample_id=f'f{f:03d}q{j}', feature_index=f, input_ids=[0] * (1600 + step * j + f % 7)))
    return rows


def test_checksum_depends_on_ids_and_order():
    from internvl_efficiency.sampling import sample_checksum
    assert sample_checksum(['a', 'b']) == sample_checksum(['a', 'b'])
    assert sample_checksum(['a', 'b']) != sample_checksum(['b', 'a'])
    assert len(sample_checksum(['a'])) == 64


def test_load_sample_validates_ids_and_checksum(tmp_path):
    from internvl_efficiency.sampling import load_sample, sample_checksum
    ids = ['a', 'b', 'c']
    path = tmp_path / 's.json'
    path.write_text(json.dumps(dict(seed=42, sample_ids=ids)), encoding='utf-8')
    sample = load_sample(path, valid_ids={'a', 'b', 'c', 'd'})
    assert sample['sample_ids'] == ids and sample['sha256'] == sample_checksum(ids) and sample['count'] == 3
    path.write_text(json.dumps(dict(sample_ids=ids, sha256=sample_checksum(ids))), encoding='utf-8')
    assert load_sample(path)['sample_ids'] == ids
    path.write_text(json.dumps(ids), encoding='utf-8')            # a bare list is accepted
    assert load_sample(path)['sha256'] == sample_checksum(ids)
    bad = {
        'sha256': dict(sample_ids=ids, sha256='0' * 64),
        'duplicate': dict(sample_ids=['a', 'a']),
        'empty': dict(sample_ids=[]),
        'not strings': dict(sample_ids=['a', 3]),
        'count': dict(sample_ids=ids, count=2),
        'missing key': dict(seed=1),
    }
    for name, value in bad.items():
        path.write_text(json.dumps(value), encoding='utf-8')
        with pytest.raises(ValueError):
            load_sample(path)
    path.write_text(json.dumps(dict(sample_ids=['a', 'zzz'])), encoding='utf-8')
    with pytest.raises(ValueError, match='zzz'):
        load_sample(path, valid_ids={'a', 'b'})


def test_select_rows_follows_sample_order_and_rejects_missing():
    from internvl_efficiency.sampling import select_rows
    rows = [dict(sample_id=s) for s in 'abcd']
    assert [r['sample_id'] for r in select_rows(['c', 'a'], rows)] == ['c', 'a']
    with pytest.raises(ValueError):
        select_rows(['a', 'q'], rows)


def test_representativeness_reports_frames_prompt_length_and_acc_types():
    from internvl_efficiency.sampling import verify_subset_representativeness
    rows = full_rows()
    ids = [r['sample_id'] for r in rows[::2]]                       # every second row: all frames, similar lengths
    acc = {r['sample_id']: ('yes_no' if r['sample_id'].endswith('0') else None) for r in rows}
    report = verify_subset_representativeness(ids, rows, acc_type_by_id=acc)
    assert report['frame_coverage'] == dict(covered=189, total=189)
    assert report['count'] == len(ids)
    assert report['mean_prompt_len_full'] == pytest.approx(np.mean([len(r['input_ids']) for r in rows]))
    expected = 100 * abs(report['mean_prompt_len_subset'] - report['mean_prompt_len_full']) / report['mean_prompt_len_full']
    assert report['prompt_len_rel_diff_pct'] == pytest.approx(expected)
    assert report['checks']['prompt_len_within_1pct'] is True and report['checks']['all_frames_covered'] is True
    assert set(report['acc_type_proportions']) == {'yes_no', 'open_ended'}
    assert report['acc_type_proportions']['yes_no']['full'] == pytest.approx(0.25)
    assert 'mean_k_abs_diff' not in report and 'gen_len_rel_diff_pct' not in report


def test_representativeness_flags_missing_frames_and_biased_lengths():
    from internvl_efficiency.sampling import verify_subset_representativeness
    rows = full_rows(frames=10, per_frame=4, step=50)
    short = [r['sample_id'] for r in rows if r['sample_id'].endswith('q0')]
    report = verify_subset_representativeness(short, rows)
    assert report['checks']['prompt_len_within_1pct'] is False
    few = [r['sample_id'] for r in rows if r['feature_index'] < 5]
    report = verify_subset_representativeness(few, rows)
    assert report['frame_coverage'] == dict(covered=5, total=10) and report['checks']['all_frames_covered'] is False


def test_representativeness_router_k_and_generation_length():
    from internvl_efficiency.sampling import verify_subset_representativeness
    rows = full_rows(frames=10, per_frame=4)
    for r in rows:
        r['generated_length'] = 20
    ids = [r['sample_id'] for r in rows[::2]]
    k = {r['sample_id']: 48 for r in rows}
    report = verify_subset_representativeness(ids, rows, router_k_by_id=k)
    assert report['mean_k_abs_diff'] == pytest.approx(0.0) and report['checks']['mean_k_within_0_5'] is True
    assert report['gen_len_rel_diff_pct'] == pytest.approx(0.0) and report['checks']['gen_len_within_2pct'] is True
    k2 = {r['sample_id']: (60 if r['sample_id'] in set(ids) else 48) for r in rows}
    report = verify_subset_representativeness(ids, rows, router_k_by_id=k2)
    assert report['mean_k_abs_diff'] == pytest.approx(6.0) and report['checks']['mean_k_within_0_5'] is False


def test_prepare_sample_file_is_written_once_and_immutable(tmp_path):
    from internvl_efficiency.sampling import prepare_sample_file, load_sample
    rows = full_rows(frames=10, per_frame=4)
    ids = [r['sample_id'] for r in rows[::2]]
    src = tmp_path / 'mine.json'
    src.write_text(json.dumps(dict(seed=42, sample_ids=ids)), encoding='utf-8')
    out = tmp_path / 'out'
    out.mkdir()
    sample = prepare_sample_file(out, rows, source=src)
    saved = json.loads((out / 'efficiency_sample_ids.json').read_text(encoding='utf-8'))
    assert saved['sample_ids'] == ids and saved['seed'] == 42 and saved['count'] == len(ids)
    assert saved['sha256'] == sample['sha256'] and 'representativeness' in saved
    again = prepare_sample_file(out, rows, source=src)              # identical source: reused as is
    assert again['sha256'] == sample['sha256']
    again = prepare_sample_file(out, rows)                          # no source: use the saved file
    assert again['sha256'] == sample['sha256']
    other = tmp_path / 'other.json'
    other.write_text(json.dumps(dict(seed=1, sample_ids=ids[:-1])), encoding='utf-8')
    with pytest.raises(ValueError, match='different'):
        prepare_sample_file(out, rows, source=other)
    assert load_sample(out / 'efficiency_sample_ids.json')['sha256'] == sample['sha256']
    with pytest.raises(ValueError):
        prepare_sample_file(tmp_path / 'empty_out', rows)           # neither a saved file nor a source


# ------------------------------------------------------------------ metrics

def test_layer_prefill_flops_equals_llm_prefill_flops_when_every_layer_has_length_n():
    from internvl_efficiency.metrics import layer_prefill_flops
    from internvl_router.flops import llm_prefill_flops
    for n in (1, 7, 300, 1700, 2048):
        assert layer_prefill_flops([n] * 24) == pytest.approx(llm_prefill_flops(n), rel=1e-9)
    from internvl_router.config import LLM
    tiny = dict(LLM, layers=3)
    assert layer_prefill_flops([50] * 3, config=tiny) == pytest.approx(llm_prefill_flops(50, config=tiny), rel=1e-9)


def test_layer_prefill_flops_is_a_per_layer_sum_with_overhead():
    from internvl_efficiency.metrics import layer_prefill_flops
    a, b = layer_prefill_flops([100] * 24), layer_prefill_flops([60] * 24)
    mixed = layer_prefill_flops([100] * 12 + [60] * 12)
    assert mixed == pytest.approx((a + b) / 2, rel=1e-9)             # layers add up; the lm_head term is shared
    assert layer_prefill_flops([100] * 24, overhead_flops=5.0) == pytest.approx(a + 5.0, rel=1e-12)
    with pytest.raises(ValueError):
        layer_prefill_flops([100] * 23)                             # must cover every layer


def test_kv_cache_mb_formula_and_actual_tensor_bytes():
    from internvl_efficiency.metrics import kv_cache_mb, actual_kv_mb
    lens = [1700] * 12 + [300] * 12
    assert kv_cache_mb(lens) == pytest.approx(2 * 2 * 8 * 128 * sum(lens) / 1024 ** 2)
    past = tuple((torch.zeros(1, 8, n, 128, dtype=torch.float16), torch.zeros(1, 8, n, 128, dtype=torch.float16))
                 for n in lens)
    assert actual_kv_mb(past) == pytest.approx(kv_cache_mb(lens), abs=1e-9)
    past32 = tuple((torch.zeros(1, 2, n, 8), torch.zeros(1, 2, n, 8)) for n in (5, 9))
    assert actual_kv_mb(past32) == pytest.approx(kv_cache_mb([5, 9], kv_heads=2, head_dim=8, dtype_bytes=4), abs=1e-12)


def test_speedup_math_and_edge_cases():
    from internvl_efficiency.metrics import speedup
    assert speedup(100.0, 25.0) == pytest.approx(4.0)
    assert speedup(10.0, 20.0) == pytest.approx(0.5)
    assert speedup(None, 5.0) is None and speedup(5.0, None) is None and speedup(5.0, 0.0) is None


def record(steps, total, **extra):
    base = dict(sample_id='x', prefill_ms=10.0, selection_ms=1.0, decode_steps=steps, decode_ms_total=total,
                generated_length=steps + 1, avg_visual_tokens=100.0, prefill_flops=1e12, kv_cache_mb=50.0)
    return dict(base, **extra)


def test_aggregate_is_token_weighted_and_handles_zero_decode_steps():
    from internvl_efficiency.metrics import aggregate
    records = [record(0, 0.0), record(10, 100.0), record(40, 200.0)]
    result = aggregate(records)
    assert result['n_samples'] == 3
    assert result['decode_ms_per_token'] == pytest.approx(300.0 / 50)                 # token weighted
    assert result['decode_ms_per_token_sample_mean'] == pytest.approx((10.0 + 5.0) / 2)  # only samples with steps
    assert result['decode_steps_total'] == 50 and result['zero_step_samples'] == 1
    assert result['prefill_ms'] == pytest.approx(10.0) and result['selection_ms'] == pytest.approx(1.0)
    assert result['tokens'] == pytest.approx(100.0) and result['kv_cache_mb'] == pytest.approx(50.0)
    assert result['mean_generated_length'] == pytest.approx((1 + 11 + 41) / 3)
    none = aggregate([record(0, 0.0), record(0, 0.0)])
    assert none['decode_ms_per_token'] is None and none['decode_ms_per_token_sample_mean'] is None
    with pytest.raises(ValueError):
        aggregate([])


def test_cpu_clock_events_measure_elapsed_milliseconds():
    from internvl_efficiency.metrics import CpuClock, make_clock
    clock = make_clock('cpu')
    assert isinstance(clock, CpuClock)
    a, b = clock.event(), clock.event()
    a.record()
    sum(range(20000))
    b.record()
    clock.synchronize()
    assert a.elapsed_time(b) >= 0.0


# ------------------------------------------------------------------ adapters

def test_registry_has_the_five_baselines_and_rejects_unknown_or_duplicate():
    from internvl_efficiency import adapters
    assert sorted(adapters.available()) == sorted(CONFIGS)
    for name in CONFIGS:
        adapter = adapters.get_adapter(name)
        assert adapter.name == name
    with pytest.raises(ValueError):
        adapters.get_adapter('Prune2Drive')

    class Fake(adapters.MethodAdapter):
        name = 'fake_future_method'

        def build_session(self, model, **kw):
            raise NotImplementedError

    adapters.register(Fake())
    try:
        assert 'fake_future_method' in adapters.available()
        with pytest.raises(ValueError):
            adapters.register(Fake())
    finally:
        adapters.REGISTRY.pop('fake_future_method')


@pytest.fixture
def future_adapter():
    """Register a method that is not one of the five baselines, as Prune2Drive or the learned router will be."""
    from internvl_efficiency import adapters

    class Future(adapters.MethodAdapter):
        name = 'prune2drive'

        def build_session(self, model, **kw):
            raise NotImplementedError

    adapters.register(Future())
    yield Future.name
    adapters.REGISTRY.pop('prune2drive')


def test_a_newly_registered_adapter_is_accepted_by_the_cli_and_the_reports(tmp_path, future_adapter):
    from internvl_efficiency import config
    from internvl_efficiency.runner import collect_results, parse_args
    assert config.known_configs() == CONFIGS + [future_adapter]          # baselines first, new methods after
    assert config.validate_configs([future_adapter, 'fastv_76', 'base']) == ['base', 'fastv_76', future_adapter]
    with pytest.raises(ValueError, match='nope'):
        config.validate_configs(['nope', future_adapter])
    assert parse_args(['--output-dir', 'o', '--configs', future_adapter]).configs == [future_adapter]
    assert parse_args(['--output-dir', 'o']).configs == CONFIGS          # the default run stays the five baselines
    for name, sha, steps in (('base', 'x', 32), (future_adapter, 'x', 32), ('fastv_76', 'other', 32),
                             ('fastv_153', 'x', 16), ('mvpruner_76', 'x', None)):
        (tmp_path / name).mkdir()
        value = dict(status='complete', sample_sha256=sha, config=name)
        if steps is not None:
            value['decode_steps'] = steps
        (tmp_path / name / 'result.json').write_text(json.dumps(value), encoding='utf-8')
    # other sample, other decode_steps and legacy natural-EOS results are never mixed into the summary
    assert list(collect_results(tmp_path, dict(sha256='x'))) == ['base', future_adapter]
    assert list(collect_results(tmp_path, dict(sha256='x'), decode_steps=16)) == ['fastv_153']


def test_unregistered_names_are_rejected_again_after_the_adapter_is_removed():
    from internvl_efficiency import config
    assert config.known_configs() == CONFIGS
    with pytest.raises(ValueError):
        config.validate_configs(['prune2drive'])


def test_method_adapter_is_abstract():
    from internvl_efficiency.adapters import MethodAdapter
    with pytest.raises(TypeError):
        MethodAdapter()


# ------------------------------------------------------------------ tiny native InternLM2 (24 layers), CPU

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


@pytest.fixture(scope='module')
def tiny24(native_type):
    cls, cfg = native_type
    torch.manual_seed(11)
    return cls(cfg(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=24, num_attention_heads=4,
                   num_key_value_heads=2, max_position_embeddings=2048)).eval()


TINY_LLM = dict(hidden=32, layers=24, heads=4, kv_heads=2, head_dim=8, intermediate=64, vocab=64)


def tiny_rows(count=3, visual=1536):
    rows = []
    for i in range(count):
        ids = [1] + [5] * visual + [7, 8] + [9] * i
        rows.append(dict(input_ids=ids, image_positions=list(range(1, visual + 1)), question_positions=[visual + 1],
                         query_position=len(ids) - 1, sample_id=f's{i}', feature_index=i, eval_id=i,
                         question='q', answer='a'))
    return rows


class FakeCache:
    def __len__(self):
        return 8

    def __getitem__(self, index):
        rng = np.random.default_rng(index)
        return rng.standard_normal((6, 256, 32)).astype(np.float32)


def build(adapter_name, model, rows, clock, new=6):
    from internvl_efficiency.adapters import get_adapter
    adapter = get_adapter(adapter_name)
    session = adapter.build_session(model, max_prompt_length=max(len(r['input_ids']) for r in rows),
                                    max_new_tokens=new, clock=clock)
    return adapter, session


@pytest.mark.parametrize('name', ['base', 'mvpruner_153', 'fastv_153'])
def test_timed_prefill_logits_equal_the_untimed_baseline_session(tiny24, name):
    from internvl_baseline_bench.engine import BaselinePruningSession
    from internvl_efficiency.metrics import make_clock
    rows, cache = tiny_rows(1), FakeCache()
    clock = make_clock('cpu')
    _, timed = build(name, tiny24, rows, clock)
    prepared = timed.stage(rows[0], [cache[0]])
    logits, past = timed.prefill_staged(prepared)
    timed.close()
    reference = BaselinePruningSession(tiny24, name, batch_capacity=1, max_prompt_length=len(rows[0]['input_ids']),
                                       max_new_tokens=6)
    with torch.inference_mode():
        expected, expected_past = reference.prefill(rows, [cache[0]])
        torch.testing.assert_close(logits, expected, atol=0, rtol=0)
        assert [p[0].shape for p in past] == [p[0].shape for p in expected_past]
        for a, b in zip(past, expected_past):
            torch.testing.assert_close(a[0], b[0], atol=0, rtol=0)
    assert timed.layer_counts == reference.layer_counts
    reference.close()


def test_measure_sample_runs_exactly_the_fixed_decode_steps(tiny24):
    from internvl_efficiency.metrics import make_clock
    from internvl_efficiency.runner import measure_sample
    rows, cache = tiny_rows(1), FakeCache()
    clock = make_clock('cpu')
    _, session = build('base', tiny24, rows, clock, new=5)           # capacity = decode_steps + 1
    result = measure_sample(session, rows[0], cache, clock, decode_steps=4)
    assert result['decode_steps'] == 4 and result['generated_length'] == 5 and len(result['generated_ids']) == 5
    assert result['stop_reason'] == 'fixed_steps'
    assert result['decode_ms_per_token'] == pytest.approx(result['decode_ms_total'] / 4)
    assert result['selection_ms'] == 0.0 and result['prefill_ms'] >= 0.0 and result['decode_ms_total'] >= 0.0
    assert result['layer_counts'] == [1536] * 24 and result['avg_visual_tokens'] == 1536.0
    session.close()


def test_eos_is_ignored_while_timing_decode(tiny24, monkeypatch):
    from internvl_efficiency import config
    from internvl_efficiency.metrics import make_clock
    from internvl_efficiency.runner import measure_sample
    rows, cache = tiny_rows(1), FakeCache()
    clock = make_clock('cpu')
    _, session = build('base', tiny24, rows, clock, new=5)
    first = measure_sample(session, rows[0], cache, clock, decode_steps=1)['generated_ids'][0]
    monkeypatch.setattr(config, 'EOS_TOKEN_ID', first)                # the very first prediction is now "the EOS"
    calls = []
    original = session.decode
    monkeypatch.setattr(session, 'decode', lambda token, *a, **k: (calls.append(int(token.item())), original(token, *a, **k))[1])
    result = measure_sample(session, rows[0], cache, clock, decode_steps=4)
    assert result['generated_ids'][0] == first and calls[0] == first   # decoding went on past that token
    assert len(calls) == 4 and result['decode_steps'] == 4 and result['generated_length'] == 5
    session.close()


def test_measure_sample_rejects_more_steps_than_the_kv_capacity(tiny24):
    from internvl_efficiency.metrics import make_clock
    from internvl_efficiency.runner import measure_sample
    rows, cache = tiny_rows(1), FakeCache()
    clock = make_clock('cpu')
    _, session = build('base', tiny24, rows, clock, new=4)           # room for 3 decode steps only
    with pytest.raises(ValueError, match='capacity'):
        measure_sample(session, rows[0], cache, clock, decode_steps=4)
    assert measure_sample(session, rows[0], cache, clock, decode_steps=3)['decode_steps'] == 3
    for bad in (0, -1):
        with pytest.raises(ValueError):
            measure_sample(session, rows[0], cache, clock, decode_steps=bad)
    session.close()


@pytest.mark.parametrize('name,counts', [
    ('mvpruner_153', [262] * 12 + [45] * 12),
    ('fastv_153', [1536] * 2 + [153] * 22),
])
def test_measure_sample_pruned_configs_report_selection_flops_and_kv(tiny24, name, counts):
    from internvl_efficiency.metrics import make_clock, layer_prefill_flops, kv_cache_mb
    from internvl_efficiency.runner import measure_sample
    rows, cache = tiny_rows(1), FakeCache()
    clock = make_clock('cpu')
    _, session = build(name, tiny24, rows, clock, new=4)
    result = measure_sample(session, rows[0], cache, clock, decode_steps=3, check_kv=True,
                            kv_geometry=dict(kv_heads=2, head_dim=8, dtype_bytes=4), flops_config=TINY_LLM)
    n = len(rows[0]['input_ids'])
    lens = [n - 1536 + c for c in counts]
    assert result['layer_counts'] == counts
    assert result['avg_visual_tokens'] == pytest.approx(sum(counts) / 24)
    assert result['selection_ms'] > 0.0 and result['prefill_ms'] > 0.0
    assert result['prefill_flops'] == pytest.approx(layer_prefill_flops(lens, config=TINY_LLM))
    assert result['kv_cache_mb'] == pytest.approx(kv_cache_mb(lens, kv_heads=2, head_dim=8, dtype_bytes=4))
    assert result['decode_steps'] == result['generated_length'] - 1 == 3 and result['stop_reason'] == 'fixed_steps'
    session.close()


def test_runtime_kv_assertion_fails_when_lengths_disagree_with_the_tensors():
    from internvl_efficiency.runner import assert_kv_matches
    past = tuple((torch.zeros(1, 2, 10, 8), torch.zeros(1, 2, 10, 8)) for _ in range(2))
    assert_kv_matches(past, [10, 10], kv_heads=2, head_dim=8, dtype_bytes=4)
    with pytest.raises(AssertionError):
        assert_kv_matches(past, [10, 11], kv_heads=2, head_dim=8, dtype_bytes=4)


class RecordingClock:
    """CPU clock that logs record()/synchronize() calls so tests can check the ordering of the timed regions."""

    def __init__(self, log):
        from internvl_efficiency.metrics import CpuClock
        self.inner, self.log = CpuClock(), log

    def event(self):
        event = self.inner.event()
        original = event.record
        event.record = lambda: (self.log.append('record'), original())[1]
        return event

    def synchronize(self):
        self.log.append('sync')
        self.inner.synchronize()


def test_prefill_has_one_sync_and_the_input_transfer_happens_before_the_timer_starts(tiny24, monkeypatch):
    from internvl_efficiency.runner import measure_sample
    rows, cache, log = tiny_rows(1), FakeCache(), []
    clock = RecordingClock(log)
    _, session = build('fastv_153', tiny24, rows, clock, new=3)
    original_stage, original_prefill = session.stage, session.prefill_staged
    monkeypatch.setattr(session, 'stage', lambda *a, **k: (log.append('stage'), original_stage(*a, **k))[1])
    monkeypatch.setattr(session, 'prefill_staged', lambda *a, **k: (log.append('prefill'), original_prefill(*a, **k))[1])
    measure_sample(session, rows[0], cache, clock, decode_steps=2)
    head = log[:log.index('sync') + 1]
    assert head[0] == 'stage'
    start = head.index('prefill')
    assert head[start - 1] == 'record'                          # prefill_start.record() directly before prefill
    assert log.count('sync') == 1 + 2                           # one for prefill (none inside it) + one per decode step
    assert log.count('record') >= 2 + 2 * 2                     # prefill pair + question_attention pair + compact pair
    session.close()


# ------------------------------------------------------------------ run_config: resume, validation

def fake_adapter_run(tmp_path, tiny24, name, decode_steps=3, **kw):
    from internvl_efficiency.metrics import make_clock
    from internvl_efficiency.runner import run_config
    from internvl_efficiency.sampling import sample_checksum
    rows = tiny_rows(3)
    sample = dict(sample_ids=[r['sample_id'] for r in rows], sha256=sample_checksum([r['sample_id'] for r in rows]))
    return run_config(name, tiny24, rows, FakeCache(), make_clock('cpu'), tmp_path, sample=sample, warmup=1,
                      decode_steps=decode_steps, **kw)


def test_run_config_writes_samples_and_result_then_resume_skips_it(tmp_path, tiny24, monkeypatch):
    result = fake_adapter_run(tmp_path, tiny24, 'fastv_153')
    folder = tmp_path / 'fastv_153'
    assert result['n_samples'] == 3 and result['config'] == 'fastv_153' and result['status'] == 'complete'
    lines = [json.loads(x) for x in (folder / 'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [x['sample_id'] for x in lines] == ['s0', 's1', 's2'] and not (folder / 'samples.partial.jsonl').exists()
    assert result['warmup'] == 1 and result['sample_sha256']
    from internvl_efficiency import adapters
    adapter = adapters.get_adapter('fastv_153')
    monkeypatch.setattr(type(adapter), 'build_session', lambda *a, **k: (_ for _ in ()).throw(AssertionError('rebuilt')))
    again = fake_adapter_run(tmp_path, tiny24, 'fastv_153', resume=True)
    assert again['skipped'] is True and again['n_samples'] == 3 and again['prefill_ms'] == result['prefill_ms']


def test_run_config_remeasures_an_unfinished_config_from_scratch(tmp_path, tiny24):
    folder = tmp_path / 'base'
    folder.mkdir()
    (folder / 'samples.partial.jsonl').write_text('{"sample_id": "s0"}\n', encoding='utf-8')
    result = fake_adapter_run(tmp_path, tiny24, 'base', resume=True)
    assert result['n_samples'] == 3 and not result.get('skipped')
    assert not (folder / 'samples.partial.jsonl').exists()


def test_run_config_refuses_a_result_made_on_a_different_sample(tmp_path, tiny24):
    from internvl_efficiency.metrics import make_clock
    from internvl_efficiency.runner import run_config
    fake_adapter_run(tmp_path, tiny24, 'base')
    rows = tiny_rows(3)
    other = dict(sample_ids=['s0', 's1', 's2'], sha256='f' * 64)
    with pytest.raises(ValueError, match='sample'):
        run_config('base', tiny24, rows, FakeCache(), make_clock('cpu'), tmp_path, sample=other, warmup=1,
                   decode_steps=3, resume=True)


def test_run_config_records_decode_steps_and_sizes_the_kv_for_them(tmp_path, tiny24, monkeypatch):
    from internvl_efficiency import adapters
    seen = []
    adapter = adapters.get_adapter('base')
    original = type(adapter).build_session
    monkeypatch.setattr(type(adapter), 'build_session',
                        lambda self, model, **kw: (seen.append(kw['max_new_tokens']), original(self, model, **kw))[1])
    result = fake_adapter_run(tmp_path, tiny24, 'base')
    assert result['decode_steps'] == 3 and 'max_new_tokens' not in result and 'eos_token_id' not in result
    assert seen == [3 + 1]                                             # prefill + decode_steps decode steps
    lines = [json.loads(x) for x in (tmp_path / 'base' / 'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    assert {x['decode_steps'] for x in lines} == {3} and {x['stop_reason'] for x in lines} == {'fixed_steps'}


def test_resume_rejects_a_result_measured_with_other_decode_steps_or_natural_eos(tmp_path, tiny24):
    fake_adapter_run(tmp_path, tiny24, 'base')                          # decode_steps = 3
    with pytest.raises(ValueError, match='decode_steps'):
        fake_adapter_run(tmp_path, tiny24, 'base', decode_steps=5, resume=True)
    path = tmp_path / 'base' / 'result.json'
    legacy = json.loads(path.read_text(encoding='utf-8'))
    legacy.pop('decode_steps')                                          # a natural-EOS result has no decode_steps
    path.write_text(json.dumps(legacy), encoding='utf-8')
    with pytest.raises(ValueError, match='decode_steps'):
        fake_adapter_run(tmp_path, tiny24, 'base', resume=True)
    again = fake_adapter_run(tmp_path, tiny24, 'base', resume=False)    # --no-resume measures from scratch
    assert again['decode_steps'] == 3 and not again.get('skipped')


# ------------------------------------------------------------------ reporting

def fake_results():
    def cfg(name, tokens, pre, sel, dec, flops, kv):
        return dict(config=name, n_samples=2000, tokens=tokens, prefill_ms=pre, selection_ms=sel,
                    decode_ms_per_token=dec, decode_ms_per_token_sample_mean=dec, prefill_flops=flops,
                    kv_cache_mb=kv, mean_generated_length=30.0, decode_steps_total=1000, zero_step_samples=0,
                    sample_sha256='abc')
    return {
        'base': cfg('base', 1536.0, 100.0, 0.0, 10.0, 1.0e13, 200.0),
        'fastv_153': cfg('fastv_153', 268.25, 40.0, 2.0, 8.0, 3.0e12, 60.0),
    }


def test_summary_columns_speedups_and_flops_ratio():
    from internvl_efficiency.reporting import build_summary, COLUMNS
    assert COLUMNS == ['Config', '#Tokens', 'Prefill (ms)', 'Speedup (Pre.)', 'Sel. (ms)', 'Decode (ms/tok)',
                       'Speedup (Dec.)', 'FLOPs (%)', 'KV Cache (MB)']
    rows = build_summary(fake_results())
    base, fastv = rows
    assert base['Config'] == 'base' and base['Speedup (Pre.)'] == pytest.approx(1.0) and base['FLOPs (%)'] == pytest.approx(100.0)
    assert fastv['Speedup (Pre.)'] == pytest.approx(100.0 / 40.0) and fastv['Speedup (Dec.)'] == pytest.approx(10.0 / 8.0)
    assert fastv['FLOPs (%)'] == pytest.approx(30.0) and fastv['KV Cache (MB)'] == pytest.approx(60.0)
    assert fastv['Sel. (ms)'] == pytest.approx(2.0) and fastv['#Tokens'] == pytest.approx(268.25)
    no_base = build_summary({'fastv_153': fake_results()['fastv_153']})
    assert no_base[0]['Speedup (Pre.)'] is None and no_base[0]['FLOPs (%)'] is None


def test_write_reports_creates_json_csv_md_and_environment(tmp_path):
    from internvl_efficiency.reporting import write_reports, COLUMNS
    paths = write_reports(tmp_path, fake_results(), environment=dict(gpu='RTX 4090', torch='2.x'),
                          sample=dict(sha256='abc', count=2000, seed=42))
    assert {p.name for p in paths} == {'summary.json', 'summary.csv', 'summary.md', 'environment.json'}
    data = json.loads((tmp_path / 'summary.json').read_text(encoding='utf-8'))
    assert [r['Config'] for r in data['table']] == ['base', 'fastv_153']
    assert data['sample'] == dict(sha256='abc', count=2000, seed=42) and set(data['configs']) == {'base', 'fastv_153'}
    with open(tmp_path / 'summary.csv', newline='', encoding='utf-8') as f:
        table = list(csv.reader(f))
    assert table[0] == COLUMNS and len(table) == 3 and table[1][0] == 'base'
    md = (tmp_path / 'summary.md').read_text(encoding='utf-8')
    for column in COLUMNS:
        assert column in md
    assert 'Peak VRAM' not in md and 'LLM layers only' in md
    assert json.loads((tmp_path / 'environment.json').read_text(encoding='utf-8'))['gpu'] == 'RTX 4090'


# ------------------------------------------------------------------ script, CLI, scope

def test_run_script_is_valid_bash_with_the_required_settings():
    script = ROOT / 'scripts' / 'run_efficiency_4090.sh'
    text = script.read_text(encoding='utf-8')
    assert text.startswith('#!/usr/bin/env bash') and 'set -euo pipefail' in text
    for name in ('VENV_PATH', 'MERGED_MODEL_DIR', 'PROJECTED_CACHE_DIR', 'PREPARED_FILE', 'INPUTS_JSONL',
                 'OUTPUT_DIR', 'CONFIGS', 'nvidia-smi', 'hostname', '--resume', 'python -m internvl_efficiency'):
        assert name in text, name
    assert 'base mvpruner_153 mvpruner_76 fastv_153 fastv_76' in text
    for name in ('ADAPTER_REPO', 'ADAPTER_REVISION', '--adapter-repo', '--adapter-revision'):
        assert name in text, name
    done = subprocess.run([find_bash(), '-n', script.relative_to(ROOT).as_posix()], cwd=ROOT, capture_output=True,
                          text=True, timeout=30)
    assert done.returncode == 0, done.stderr


def find_bash():
    import shutil
    path = shutil.which('bash')
    if path is None:
        pytest.skip('bash is not installed')
    return path


def run_script(tmp_path, **env):
    names = ('MERGED_MODEL_DIR', 'ADAPTER_REPO', 'ADAPTER_REVISION', 'PROJECTED_CACHE_DIR', 'PREPARED_FILE',
             'OUTPUT_DIR', 'INPUTS_JSONL', 'SAMPLE_IDS', 'CONFIGS', 'VENV_PATH')
    clean = {k: v for k, v in os.environ.items() if k not in names}
    clean.update(PROJECTED_CACHE_DIR='c', PREPARED_FILE='p', OUTPUT_DIR=str(tmp_path / 'out'))
    clean.update(env)
    return subprocess.run([find_bash(), 'scripts/run_efficiency_4090.sh'], cwd=ROOT, env=clean,
                          capture_output=True, text=True, timeout=60)


def test_script_needs_a_merged_model_or_a_complete_adapter_pair(tmp_path):
    for env in ({}, dict(ADAPTER_REPO='user/adapter'), dict(ADAPTER_REVISION='a' * 40)):
        done = run_script(tmp_path, **env)
        assert done.returncode != 0 and 'MERGED_MODEL_DIR' in done.stderr and 'ADAPTER_REPO' in done.stderr, env
        assert 'nvidia-smi' not in done.stdout and not (tmp_path / 'out').exists()   # it stops before doing anything


def test_script_passes_the_adapter_pair_to_the_cli(tmp_path):
    fake = tmp_path / 'bin'
    fake.mkdir()
    (fake / 'python').write_text('#!/usr/bin/env bash\nif [[ "${1:-}" == "-m" ]]; then printf "%s\\n" "$@"; fi\n',
                                 encoding='utf-8', newline='\n')
    (fake / 'nvidia-smi').write_text('#!/usr/bin/env bash\necho fake-smi\n', encoding='utf-8', newline='\n')
    (fake / 'python').chmod(0o755)
    (fake / 'nvidia-smi').chmod(0o755)
    done = run_script(tmp_path, PATH=str(fake) + os.pathsep + os.environ['PATH'], ADAPTER_REPO='user/adapter',
                      ADAPTER_REVISION='main')
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert lines[lines.index('--adapter-repo') + 1] == 'user/adapter'
    assert lines[lines.index('--adapter-revision') + 1] == 'main'
    assert '--merged-model-dir' not in lines


def test_cli_options():
    from internvl_efficiency.runner import parse_args
    args = parse_args(['--output-dir', 'o', '--merged-model-dir', 'm', '--projected-cache-dir', 'c',
                       '--prepared-file', 'p', '--configs', 'base', 'fastv_76'])
    assert args.configs == ['base', 'fastv_76'] and args.resume is True and args.device == 'cuda:0'
    assert args.warmup == 10 and args.decode_steps == 32 and args.inputs_jsonl is None
    assert not hasattr(args, 'max_new_tokens')
    args = parse_args(['--output-dir', 'o', '--no-resume', '--inputs-jsonl', 'i.jsonl', '--sample-ids', 's.json'])
    assert args.resume is False and args.inputs_jsonl == 'i.jsonl' and args.sample_ids == 's.json'
    assert args.configs == CONFIGS
    assert parse_args(['--output-dir', 'o', '--decode-steps', '8']).decode_steps == 8
    for bad in ('0', '-3', 'x'):
        with pytest.raises(SystemExit):
            parse_args(['--output-dir', 'o', '--decode-steps', bad])


def test_environment_and_notes_describe_the_fixed_decode_protocol():
    from internvl_efficiency.reporting import NOTES
    from internvl_efficiency.runner import collect_environment, parse_args
    env = collect_environment(parse_args(['--output-dir', 'o', '--decode-steps', '16']), 'cpu',
                              dict(sha256='abc', count=2000, seed=42))
    assert env['decode_steps'] == 16 and env['eos_token_id_ignored'] == 92542
    assert env['decode_scope'] == ('fixed 16 decode steps per sample (EOS ignored, unified across datasets), '
                                   'one event pair + synchronize per step')
    assert 'max_new_tokens' not in env and 'eos_token_id' not in env
    assert ('Decode (ms/tok): mean over fixed decode steps per sample (EOS ignored, unified across datasets).'
            in NOTES)
    assert not any('until EOS' in note for note in NOTES)


def test_package_stays_in_scope():
    import re
    legacy = re.compile(r'internvl_benchmark\.(scoring|report)\b|from\s+internvl_benchmark\s+import[^\n]*\b(scoring|report)\b')
    files = sorted((ROOT / 'internvl_efficiency').glob('*.py'))
    assert {p.name for p in files} == {'__init__.py', '__main__.py', 'config.py', 'sampling.py', 'metrics.py',
                                      'adapters.py', 'runner.py', 'reporting.py'}
    for path in files:
        text = path.read_text(encoding='utf-8')
        assert not legacy.search(text), path
        assert not re.search(r'^\s*(import|from)\s+drivevqa_eval', text, re.M), path   # no quality scoring (reading its key file is fine)
        assert 'max_memory_allocated' not in text and 'max_memory_reserved' not in text, path
        assert 'Peak VRAM' not in text, path
    assert not (ROOT / 'notebooks' / 'kaggle_internvl_efficiency.ipynb').exists()
