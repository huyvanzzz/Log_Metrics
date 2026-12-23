"""drivelmm_o1_efficiency: single-GPU efficiency benchmark (ported from the 2B repo's internvl_efficiency) on CPU.

The model tests use a tiny vendored InternLM2 with the real geometry that matters here: 32 layers and 1,536 visual
tokens (6 x 256), so the five real configurations run unchanged."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
VIS, HIDDEN = 1536, 32


# ------------------------------------------------------------------ config + registry

def test_config_constants_and_the_five_configurations():
    from drivelmm_o1_efficiency import config
    from drivelmm_o1_prune import config as prune
    assert config.CONFIGS == ('base', 'mvpruner_153', 'mvpruner_76', 'fastv_153', 'fastv_76')
    assert config.DEFAULT_CONFIGS == ('base', 'mvpruner_153', 'fastv_153')
    assert config.method_config('base') == dict(name='base', family='base', stages=[], attention_layer=None)
    for name in config.CONFIGS[1:]:
        assert config.method_config(name) is prune.method_config(name)
    assert (config.DECODE_STEPS, config.WARMUP, config.VISUAL_TOKENS, config.LAYERS) == (32, 10, 1536, 32)
    assert config.EOS_TEXT == '<|im_end|>' and config.DTYPE == 'bfloat16' and config.KV_TOLERANCE_MB == 1e-4
    means = {n: sum(prune.layer_token_counts(config.method_config(n))) / 32 for n in config.CONFIGS}
    assert means == {'base': 1536.0, 'mvpruner_153': 153.5, 'mvpruner_76': 77.0, 'fastv_153': 239.4375, 'fastv_76': 167.25}


def test_registry_has_the_five_configs_and_rejects_unknown_or_duplicate():
    from drivelmm_o1_efficiency import adapters, config
    assert adapters.available()[:5] == list(config.CONFIGS)
    assert config.known_configs()[:5] == list(config.CONFIGS)
    assert config.validate_configs(['fastv_153', 'base']) == ['base', 'fastv_153']
    for bad in ([], ['base', 'base'], ['nope'], 'base'):
        with pytest.raises(ValueError):
            config.validate_configs(bad)
    with pytest.raises(ValueError):
        adapters.get_adapter('nope')
    with pytest.raises(ValueError):
        adapters.register(adapters.PruneAdapter('base'))
    with pytest.raises(TypeError):
        adapters.MethodAdapter()


@pytest.fixture
def future_adapter():
    from drivelmm_o1_efficiency import adapters

    class Future(adapters.PruneAdapter):
        def __init__(self):
            super().__init__('fastv_153')
            self.name = 'ours_future'
    adapter = adapters.register(Future())
    yield adapter
    adapters.REGISTRY.pop('ours_future')


def test_a_newly_registered_adapter_is_known_to_the_cli_and_the_reports(future_adapter):
    from drivelmm_o1_efficiency import config, reporting
    from drivelmm_o1_efficiency.runner import parse_args
    assert config.known_configs()[-1] == 'ours_future'
    assert config.validate_configs(['ours_future', 'base']) == ['base', 'ours_future']
    assert parse_args(['--output-dir', 'o', '--checkpoint-dir', 'c', '--cache-dir', 'k', '--configs', 'ours_future']).configs == ['ours_future']
    table = reporting.build_summary({'base': fake_result(10.0), 'ours_future': fake_result(5.0)})
    assert [row['Config'] for row in table] == ['base', 'ours_future']


def test_unregistered_names_are_rejected_again_after_the_adapter_is_removed():
    from drivelmm_o1_efficiency import config
    with pytest.raises(ValueError):
        config.validate_configs(['ours_future'])


# ------------------------------------------------------------------ sampling

def rows_for(ids, frames=None, lengths=None):
    return [dict(sample_id=i, frame=(frames or {}).get(i, f'f{n % 2}'), input_ids=[0] * ((lengths or {}).get(i, 10)), qtype=2 + n % 2)
            for n, i in enumerate(ids)]


def test_checksum_depends_on_ids_and_order():
    from drivelmm_o1_efficiency.sampling import sample_checksum
    assert sample_checksum(['a', 'b']) == sample_checksum(['a', 'b'])
    assert sample_checksum(['a', 'b']) != sample_checksum(['b', 'a'])


def test_load_sample_validates_ids_and_checksum(tmp_path):
    from drivelmm_o1_efficiency.sampling import load_sample, sample_checksum
    path = tmp_path / 's.json'
    path.write_text(json.dumps(['a', 'b']))
    sample = load_sample(path, valid_ids={'a', 'b', 'c'})
    assert sample['sample_ids'] == ['a', 'b'] and sample['sha256'] == sample_checksum(['a', 'b']) and sample['count'] == 2
    for bad in ([], ['a', 'a'], dict(sample_ids=['a'], sha256='x'), dict(sample_ids=['a'], count=2), dict(ids=['a'])):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_sample(path)
    path.write_text(json.dumps(['a', 'z']))
    with pytest.raises(ValueError, match='not in the inputs'):
        load_sample(path, valid_ids={'a'})


def test_select_rows_follows_sample_order_and_rejects_missing():
    from drivelmm_o1_efficiency.sampling import select_rows
    rows = rows_for(['a', 'b', 'c'])
    assert [r['sample_id'] for r in select_rows(['c', 'a'], rows)] == ['c', 'a']
    with pytest.raises(ValueError):
        select_rows(['x'], rows)


def test_prepare_sample_file_defaults_to_every_row_and_is_immutable(tmp_path):
    from drivelmm_o1_efficiency.sampling import prepare_sample_file, sample_checksum
    rows = rows_for(['a', 'b', 'c'])
    sample = prepare_sample_file(tmp_path, rows)
    assert sample['sample_ids'] == ['a', 'b', 'c'] and sample['sha256'] == sample_checksum(['a', 'b', 'c'])
    saved = json.loads((tmp_path / 'efficiency_sample_ids.json').read_text())
    assert saved['sample_ids'] == ['a', 'b', 'c'] and saved['representativeness']['checks']['all_frames_covered']
    assert prepare_sample_file(tmp_path, rows)['sha256'] == sample['sha256']            # reused
    with pytest.raises(ValueError, match='immutable'):
        prepare_sample_file(tmp_path, rows, limit=2)
    other = tmp_path / 'other.json'
    other.write_text(json.dumps(['b']))
    with pytest.raises(ValueError, match='immutable'):
        prepare_sample_file(tmp_path, rows, source=other)


def test_prepare_sample_file_with_limit_or_a_sample_file(tmp_path):
    from drivelmm_o1_efficiency.sampling import prepare_sample_file
    rows = rows_for(['a', 'b', 'c'])
    assert prepare_sample_file(tmp_path / 'l', rows, limit=2)['sample_ids'] == ['a', 'b']
    source = tmp_path / 'ids.json'
    source.write_text(json.dumps(dict(sample_ids=['c', 'a'], seed=7)))
    sample = prepare_sample_file(tmp_path / 's', rows, source=source)
    assert sample['sample_ids'] == ['c', 'a'] and sample['seed'] == 7
    with pytest.raises(ValueError):
        prepare_sample_file(tmp_path / 'x', rows, source=source, limit=1)


def test_representativeness_reports_frames_prompt_length_and_question_types():
    from drivelmm_o1_efficiency.sampling import verify_subset_representativeness
    rows = rows_for(['a', 'b', 'c', 'd'], lengths=dict(a=10, b=10, c=10, d=30))
    report = verify_subset_representativeness(['a', 'b'], rows)
    assert report['frame_coverage'] == dict(covered=2, total=2) and report['checks']['all_frames_covered']
    assert report['mean_prompt_len_full'] == 15 and report['mean_prompt_len_subset'] == 10
    assert not report['checks']['prompt_len_within_1pct']
    assert report['qtype_proportions'] == {'2': dict(subset=.5, full=.5), '3': dict(subset=.5, full=.5)}


# ------------------------------------------------------------------ metrics

TINY_FLOPS = dict(hidden=32, layers=32, heads=4, kv_heads=2, head_dim=8, intermediate=64, vocab=64)


def test_layer_prefill_flops_is_the_per_layer_sum_of_gqa_attention_and_swiglu():
    from drivelmm_o1_efficiency.metrics import layer_prefill_flops
    n, c = 100, TINY_FLOPS
    d, kv = c['heads'] * c['head_dim'], c['kv_heads'] * c['head_dim']
    per_layer = 2 * n * c['hidden'] * (d + 2 * kv) + 4 * n * n * d + 2 * n * d * c['hidden'] + 3 * 2 * n * c['hidden'] * c['intermediate']
    assert layer_prefill_flops([n] * 32, config=c) == per_layer * 32 + 2 * c['hidden'] * c['vocab']
    assert layer_prefill_flops([n] * 31 + [50], config=c) < layer_prefill_flops([n] * 32, config=c)
    assert layer_prefill_flops([n] * 32, config=c, overhead_flops=5) == layer_prefill_flops([n] * 32, config=c) + 5
    with pytest.raises(ValueError):
        layer_prefill_flops([n] * 31, config=c)


def test_kv_cache_mb_formula_and_actual_tensor_bytes():
    from drivelmm_o1_efficiency.metrics import actual_kv_mb, kv_cache_mb
    past = [(torch.zeros(1, 2, n, 8, dtype=torch.bfloat16), torch.zeros(1, 2, n, 8, dtype=torch.bfloat16)) for n in (5, 7)]
    assert kv_cache_mb([5, 7], kv_heads=2, head_dim=8, dtype_bytes=2) == actual_kv_mb(past) == 2 * 2 * 2 * 8 * 12 / 1024 ** 2


def test_model_geometry_reads_the_language_model_config():
    from drivelmm_o1_efficiency.metrics import model_geometry
    model = tiny32()
    kv, flops = model_geometry(model)
    assert kv == dict(kv_heads=2, head_dim=8, dtype_bytes=4)
    assert flops == TINY_FLOPS
    real = json.loads((ROOT / '.cache' / 'ckpt_meta' / 'config.json').read_text())['llm_config'] if (ROOT / '.cache' / 'ckpt_meta' / 'config.json').exists() else None
    if real:                                                                     # the DriveLMM-o1 checkpoint: 32 layers, GQA 32/8
        assert (real['num_hidden_layers'], real['num_attention_heads'], real['num_key_value_heads']) == (32, 32, 8)


def test_speedup_math_and_edge_cases():
    from drivelmm_o1_efficiency.metrics import speedup
    assert speedup(10.0, 5.0) == 2.0
    assert speedup(None, 5.0) is None and speedup(10.0, None) is None and speedup(10.0, 0.0) is None


def test_aggregate_is_token_weighted():
    from drivelmm_o1_efficiency.metrics import aggregate
    records = [dict(avg_visual_tokens=10, prefill_ms=1., selection_ms=.1, decode_steps=2, decode_ms_total=4., generated_length=3,
                    prefill_flops=100., kv_cache_mb=1.),
               dict(avg_visual_tokens=20, prefill_ms=3., selection_ms=.3, decode_steps=4, decode_ms_total=4., generated_length=5,
                    prefill_flops=300., kv_cache_mb=3.)]
    result = aggregate(records)
    assert result['n_samples'] == 2 and result['tokens'] == 15 and result['prefill_ms'] == 2 and result['prefill_ms_median'] == 2
    assert result['decode_ms_per_token'] == 8 / 6 and result['decode_ms_per_token_sample_mean'] == 1.5
    assert result['kv_cache_mb'] == 2 and result['prefill_flops'] == 200 and result['decode_steps_total'] == 6
    with pytest.raises(ValueError):
        aggregate([])


def test_cpu_clock_events_measure_elapsed_milliseconds():
    import time
    from drivelmm_o1_efficiency.metrics import CpuClock, CudaClock, make_clock
    clock = CpuClock()
    a, b = clock.event(), clock.event()
    a.record()
    time.sleep(0.01)
    b.record()
    assert a.elapsed_time(b) >= 5
    with pytest.raises(RuntimeError):
        clock.event().elapsed_time(b)
    assert isinstance(make_clock('cpu'), CpuClock) and isinstance(make_clock('cuda:0'), CudaClock)


# ------------------------------------------------------------------ tiny 32-layer model with 1,536 visual tokens

def tiny32(seed=11):
    """Vendored InternLM2 prepared like drivelmm_o1.model.load_model (SDPA forward + last-position head)."""
    from drivelmm_o1 import attention
    from drivelmm_o1.model import LastPositionHead
    from drivelmm_o1.remote.configuration_internlm2 import InternLM2Config
    from drivelmm_o1.remote.modeling_internlm2 import InternLM2ForCausalLM
    torch.manual_seed(seed)
    cfg = InternLM2Config(vocab_size=64, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=32, num_attention_heads=4,
                          num_key_value_heads=2, max_position_embeddings=4096, rope_theta=1000000.,
                          rope_scaling={'type': 'dynamic', 'factor': 2.0}, attn_implementation='eager')
    model = InternLM2ForCausalLM(cfg).eval()
    attention.install(model)
    model.output = LastPositionHead(model.output)
    return model


@pytest.fixture(scope='module')
def model32():
    return tiny32()


def tiny_rows(count=3):
    rows = []
    for i in range(count):
        ids = [1] + [5] * VIS + [10, 11, 12] + [9] * i + [20, 21]
        rows.append(dict(sample_id=f's{i}', frame=f'f{i % 2}', input_ids=ids, image_positions=list(range(1, VIS + 1)),
                         question_positions=list(range(VIS + 1, VIS + 4)), query_position=len(ids) - 1))
    return rows


class FakeStore:
    """FeatureStore stand-in: get(frame) -> [1536, hidden] fp16 numpy (a read-only memmap row in the real store)."""

    def get(self, frame):
        rng = np.random.default_rng(int(frame[1:]))
        return rng.standard_normal((VIS, HIDDEN)).astype(np.float16)


def build(name, model, rows, clock, new=6):
    from drivelmm_o1_efficiency.adapters import get_adapter
    return get_adapter(name).build_session(model, max_prompt_length=max(len(r['input_ids']) for r in rows), max_new_tokens=new, clock=clock)


def projected_of(row):
    return torch.from_numpy(np.array(FakeStore().get(row['frame'])))[None]


@pytest.mark.parametrize('name', ['base', 'mvpruner_153', 'fastv_153'])
def test_timed_prefill_logits_equal_the_untimed_pruning_session(model32, name):
    from drivelmm_o1_efficiency import config
    from drivelmm_o1_efficiency.metrics import make_clock
    from drivelmm_o1_prune.engine import PruningSession
    rows = tiny_rows(1)
    timed = build(name, model32, rows, make_clock('cpu'))
    prepared = timed.stage(rows[0], projected_of(rows[0]))
    logits, past = timed.prefill_staged(prepared)
    counts, stages = list(timed.layer_counts), {k: v.clone() for k, v in timed.stages.items()}
    timed.close()
    reference = PruningSession(model32, config.method_config(name), batch_capacity=1, max_prompt_length=len(rows[0]['input_ids']),
                               max_new_tokens=6, visual_tokens=VIS)
    expected, expected_past = reference.prefill(rows, projected_of(rows[0]))
    torch.testing.assert_close(logits, expected, atol=0, rtol=0)
    assert [p[0].shape for p in past] == [p[0].shape for p in expected_past]
    for a, b in zip(past, expected_past):
        torch.testing.assert_close(a[0], b[0], atol=0, rtol=0)
    assert counts == reference.layer_counts
    assert stages.keys() == reference.stages.keys() and all(torch.equal(stages[k], reference.stages[k]) for k in stages)
    reference.close()
    if name == 'base':
        assert counts == [1536] * 32
    elif name == 'mvpruner_153':
        assert counts == [262] * 16 + [45] * 16
    else:
        assert counts == [1536] * 2 + [153] * 30


def test_measure_sample_runs_exactly_the_fixed_decode_steps(model32):
    from drivelmm_o1_efficiency.metrics import make_clock
    from drivelmm_o1_efficiency.runner import measure_sample
    rows, clock = tiny_rows(1), make_clock('cpu')
    session = build('base', model32, rows, clock, new=5)                         # capacity = decode_steps + 1
    result = measure_sample(session, rows[0], FakeStore(), clock, decode_steps=4)
    assert result['decode_steps'] == 4 and result['generated_length'] == 5 and len(result['generated_ids']) == 5
    assert result['stop_reason'] == 'fixed_steps'
    assert result['decode_ms_per_token'] == pytest.approx(result['decode_ms_total'] / 4)
    assert result['selection_ms'] == 0.0 and result['prefill_ms'] >= 0.0
    assert result['layer_counts'] == [1536] * 32 and result['avg_visual_tokens'] == 1536.0
    session.close()


def test_eos_as_the_very_first_token_does_not_stop_decoding(model32, monkeypatch):
    """The prefill token is forced to be the EOS id: exactly N decode steps still run (fixed_steps)."""
    from drivelmm_o1_efficiency.metrics import make_clock
    from drivelmm_o1_efficiency.runner import measure_sample
    rows, clock = tiny_rows(1), make_clock('cpu')
    session = build('fastv_153', model32, rows, clock, new=5)
    eos = 63
    real_prefill = session.prefill_staged

    def eos_first(prepared):
        logits, past = real_prefill(prepared)
        forced = torch.full_like(logits, -1e9)
        forced[..., eos] = 0
        return forced, past
    monkeypatch.setattr(session, 'prefill_staged', eos_first)
    calls, real_decode = [], session.decode
    monkeypatch.setattr(session, 'decode', lambda token, *a, **k: (calls.append(int(token.item())), real_decode(token, *a, **k))[1])
    result = measure_sample(session, rows[0], FakeStore(), clock, decode_steps=4)
    assert result['generated_ids'][0] == eos and calls[0] == eos and len(calls) == 4
    assert result['decode_steps'] == 4 and result['generated_length'] == 5 and result['stop_reason'] == 'fixed_steps'
    session.close()


def test_measure_sample_rejects_more_steps_than_the_kv_capacity(model32):
    from drivelmm_o1_efficiency.metrics import make_clock
    from drivelmm_o1_efficiency.runner import measure_sample
    rows, clock = tiny_rows(1), make_clock('cpu')
    session = build('base', model32, rows, clock, new=4)
    with pytest.raises(ValueError, match='capacity'):
        measure_sample(session, rows[0], FakeStore(), clock, decode_steps=4)
    for bad in (0, 2.0):
        with pytest.raises(ValueError):
            measure_sample(session, rows[0], FakeStore(), clock, decode_steps=bad)
    session.close()


@pytest.mark.parametrize('name,counts', [('mvpruner_153', [262] * 16 + [45] * 16), ('fastv_153', [1536] * 2 + [153] * 30),
                                         ('mvpruner_76', [141] * 16 + [13] * 16), ('fastv_76', [1536] * 2 + [76] * 30)])
def test_pruned_configs_report_selection_flops_and_a_kv_that_matches_the_tensors(model32, name, counts):
    from drivelmm_o1_efficiency.metrics import kv_cache_mb, layer_prefill_flops, make_clock, model_geometry
    from drivelmm_o1_efficiency.runner import measure_sample
    rows, clock = tiny_rows(1), make_clock('cpu')
    kv, flops = model_geometry(model32)
    session = build(name, model32, rows, clock, new=3)
    result = measure_sample(session, rows[0], FakeStore(), clock, decode_steps=2, check_kv=True, kv_geometry=kv, flops_config=flops)
    lengths = [len(rows[0]['input_ids']) - VIS + c for c in counts]
    assert result['layer_counts'] == counts and result['avg_visual_tokens'] == sum(counts) / 32
    assert result['kv_cache_mb'] == kv_cache_mb(lengths, **kv)
    assert result['prefill_flops'] == layer_prefill_flops(lengths, config=flops)
    base = layer_prefill_flops([len(rows[0]['input_ids'])] * 32, config=flops)
    assert result['prefill_flops'] < base and result['selection_ms'] > 0.0
    session.close()


def test_runtime_kv_assertion_compares_the_formula_with_the_real_post_prefill_tensors(model32):
    from drivelmm_o1_efficiency.metrics import make_clock, model_geometry
    from drivelmm_o1_efficiency.runner import assert_kv_matches
    rows, clock = tiny_rows(1), make_clock('cpu')
    kv, _ = model_geometry(model32)
    session = build('mvpruner_153', model32, rows, clock, new=3)
    _, past = session.prefill_staged(session.stage(rows[0], projected_of(rows[0])))
    lengths = [len(rows[0]['input_ids']) - VIS + c for c in session.layer_counts]
    assert_kv_matches(past, lengths, **kv)
    with pytest.raises(AssertionError, match='KV cache size mismatch'):
        assert_kv_matches(past, [n + 1 for n in lengths], **kv)
    session.close()


class RecordingClock:
    """Logs every record() and synchronize() (CPU timing underneath)."""

    def __init__(self, log):
        from drivelmm_o1_efficiency.metrics import CpuClock
        self.log, self.inner = log, CpuClock()

    def event(self):
        event, log = self.inner.event(), self.log

        class Event:
            def record(self_):
                log.append('record')
                event.record()

            def elapsed_time(self_, end):
                return event.elapsed_time(end.inner_event)
        wrapped = Event()
        wrapped.inner_event = event
        return wrapped

    def synchronize(self):
        self.log.append('sync')


@pytest.mark.parametrize('name', ['fastv_153', 'mvpruner_153'])
def test_stage_runs_before_the_timer_and_prefill_has_a_single_sync(model32, monkeypatch, name):
    from drivelmm_o1_efficiency.runner import measure_sample
    rows, log = tiny_rows(1), []
    clock = RecordingClock(log)
    session = build(name, model32, rows, clock, new=3)
    original_stage, original_prefill = session.stage, session.prefill_staged
    monkeypatch.setattr(session, 'stage', lambda *a, **k: (log.append('stage'), original_stage(*a, **k))[1])
    monkeypatch.setattr(session, 'prefill_staged', lambda *a, **k: (log.append('prefill'), original_prefill(*a, **k))[1])
    measure_sample(session, rows[0], FakeStore(), clock, decode_steps=2)
    head = log[:log.index('sync') + 1]
    assert head[0] == 'stage' and 'record' not in log[:log.index('stage')]
    assert head[head.index('prefill') - 1] == 'record'                         # prefill_start.record() directly before prefill
    assert log.count('sync') == 1 + 2                                            # one after prefill (none inside) + one per decode step
    stages = 2 if name == 'mvpruner_153' else 1
    assert head.count('record') == 2 + 2 * stages + 2                            # prefill pair + selection pairs + question_attention pair
    session.close()


# ------------------------------------------------------------------ run_config: resume, validation

def run(tmp_path, model, name, decode_steps=3, rows=None, **kw):
    from drivelmm_o1_efficiency.metrics import make_clock
    from drivelmm_o1_efficiency.runner import run_config
    from drivelmm_o1_efficiency.sampling import sample_checksum
    rows = rows or tiny_rows(3)
    ids = [r['sample_id'] for r in rows]
    sample = dict(sample_ids=ids, sha256=sample_checksum(ids))
    return run_config(name, model, rows, FakeStore(), make_clock('cpu'), tmp_path, sample=sample, warmup=1, decode_steps=decode_steps, **kw)


def test_run_config_writes_samples_and_result_then_resume_skips_it(tmp_path, model32, monkeypatch):
    result = run(tmp_path, model32, 'fastv_153')
    folder = tmp_path / 'fastv_153'
    assert result['n_samples'] == 3 and result['status'] == 'complete' and result['decode_steps'] == 3 and result['warmup'] == 1
    lines = [json.loads(x) for x in (folder / 'samples.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [x['sample_id'] for x in lines] == ['s0', 's1', 's2'] and not (folder / 'samples.partial.jsonl').exists()
    assert all(x['stop_reason'] == 'fixed_steps' and x['generated_length'] == 4 for x in lines)
    from drivelmm_o1_efficiency import adapters
    monkeypatch.setattr(adapters.PruneAdapter, 'build_session', lambda *a, **k: (_ for _ in ()).throw(AssertionError('rebuilt')))
    again = run(tmp_path, model32, 'fastv_153', resume=True)
    assert again['skipped'] is True and again['prefill_ms'] == result['prefill_ms']


def test_run_config_remeasures_an_unfinished_config_from_scratch(tmp_path, model32):
    folder = tmp_path / 'base'
    folder.mkdir()
    (folder / 'samples.partial.jsonl').write_text('{"sample_id": "s0"}\n')
    result = run(tmp_path, model32, 'base', decode_steps=1)
    assert result['n_samples'] == 3 and not (folder / 'samples.partial.jsonl').exists()


def test_resume_rejects_another_sample_or_other_decode_steps(tmp_path, model32):
    run(tmp_path, model32, 'base', decode_steps=2)
    with pytest.raises(ValueError, match='different sample'):
        run(tmp_path, model32, 'base', decode_steps=2, rows=tiny_rows(2))
    with pytest.raises(ValueError, match='decode_steps'):
        run(tmp_path, model32, 'base', decode_steps=3)
    result = json.loads((tmp_path / 'base' / 'result.json').read_text())
    del result['decode_steps']                                                   # a natural-EOS result
    (tmp_path / 'base' / 'result.json').write_text(json.dumps(result))
    with pytest.raises(ValueError, match='decode_steps'):
        run(tmp_path, model32, 'base', decode_steps=2)
    assert run(tmp_path, model32, 'base', decode_steps=3, resume=False)['decode_steps'] == 3


def test_run_config_sizes_the_kv_for_decode_steps_plus_one(tmp_path, model32, monkeypatch):
    from drivelmm_o1_efficiency import adapters
    seen = []
    original = adapters.PruneAdapter.build_session
    monkeypatch.setattr(adapters.PruneAdapter, 'build_session',
                        lambda self, model, **k: (seen.append(k['max_new_tokens']), original(self, model, **k))[1])
    run(tmp_path, model32, 'base', decode_steps=2)
    assert seen == [3]


def test_collect_results_keeps_only_this_sample_and_decode_protocol(tmp_path, model32):
    from drivelmm_o1_efficiency.runner import collect_results
    from drivelmm_o1_efficiency.sampling import sample_checksum
    run(tmp_path, model32, 'base', decode_steps=2)
    ids = [r['sample_id'] for r in tiny_rows(3)]
    sample = dict(sample_ids=ids, sha256=sample_checksum(ids))
    assert set(collect_results(tmp_path, sample, decode_steps=2)) == {'base'}
    assert collect_results(tmp_path, sample, decode_steps=3) == {}


def test_build_rows_from_the_real_prompts(tiny_model, tokenizer):
    """Rows come from drivelmm_o1.runner.Engine.encode + drivelmm_o1_prune.positions (the quality benchmark's prompts)."""
    from drivelmm_o1.data import load_samples
    from drivelmm_o1_efficiency.runner import build_rows, check_rows
    model, _ = tiny_model
    samples = load_samples()[:3]
    rows = build_rows(model, tokenizer, samples)
    assert [r['sample_id'] for r in rows] == [s['id'] for s in samples] and [r['frame'] for r in rows] == [s['frame'] for s in samples]
    check_rows(rows, visual_tokens=24)
    with pytest.raises(ValueError):
        check_rows(rows, visual_tokens=1536)
    with pytest.raises(ValueError):
        check_rows([dict(rows[0], query_position=3)], visual_tokens=24)


# ------------------------------------------------------------------ reports

def fake_result(prefill, tokens=1536.0):
    return dict(tokens=tokens, prefill_ms=prefill, selection_ms=0.5, decode_ms_per_token=prefill / 10, prefill_flops=prefill * 100,
                kv_cache_mb=prefill * 2, n_samples=2)


def test_summary_columns_speedups_and_flops_ratio():
    from drivelmm_o1_efficiency.reporting import COLUMNS, build_summary
    assert COLUMNS == ['Config', '#Tokens', 'Prefill (ms)', 'Speedup (Pre.)', 'Sel. (ms)', 'Decode (ms/tok)', 'Speedup (Dec.)',
                       'FLOPs (%)', 'KV Cache (MB)']
    table = build_summary({'fastv_153': fake_result(5.0, 239.4375), 'base': fake_result(10.0)})
    assert [r['Config'] for r in table] == ['base', 'fastv_153']
    assert table[1]['Speedup (Pre.)'] == 2.0 and table[1]['Speedup (Dec.)'] == 2.0 and table[1]['FLOPs (%)'] == 50.0
    assert table[0]['FLOPs (%)'] == 100.0 and table[1]['#Tokens'] == 239.4375
    alone = build_summary({'fastv_153': fake_result(5.0)})
    assert alone[0]['Speedup (Pre.)'] is None and alone[0]['FLOPs (%)'] is None


def test_write_reports_creates_json_csv_md_and_environment(tmp_path):
    from drivelmm_o1_efficiency.reporting import write_reports
    sample = dict(sha256='abc', count=2, seed=None)
    paths = write_reports(tmp_path, {'base': fake_result(10.0)}, environment=dict(gpu='x'), sample=sample)
    assert [p.name for p in paths] == ['summary.json', 'summary.csv', 'summary.md', 'environment.json']
    md = (tmp_path / 'summary.md').read_text(encoding='utf-8')
    assert '| base |' in md and 'sha256 `abc`' in md and '32 layers' in md and 'Peak VRAM' not in md
    assert json.loads((tmp_path / 'environment.json').read_text()) == dict(gpu='x')
    assert (tmp_path / 'summary.csv').read_text(encoding='utf-8').splitlines()[0].startswith('Config,#Tokens')


# ------------------------------------------------------------------ CLI

def test_cli_options():
    from drivelmm_o1_efficiency.runner import parse_args
    args = parse_args(['--output-dir', 'o', '--checkpoint-dir', 'c', '--cache-dir', 'k'])
    assert args.configs == ['base', 'mvpruner_153', 'fastv_153'] and args.resume is True and args.device == 'cuda:0'
    assert args.warmup == 10 and args.decode_steps == 32 and args.limit is None and args.sample_ids is None
    args = parse_args(['--output-dir', 'o', '--checkpoint-dir', 'c', '--cache-dir', 'k', '--no-resume', '--decode-steps', '8', '--limit', '5'])
    assert args.resume is False and args.decode_steps == 8 and args.limit == 5
    for bad in (['--decode-steps', '0'], ['--limit', '0']):
        with pytest.raises(SystemExit):
            parse_args(['--output-dir', 'o', '--checkpoint-dir', 'c', '--cache-dir', 'k'] + bad)


def test_main_refuses_to_run_without_cuda(monkeypatch, tmp_path):
    from drivelmm_o1_efficiency import runner
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='CUDA'):
        runner.main(['--output-dir', str(tmp_path), '--checkpoint-dir', 'c', '--cache-dir', 'k'])


def test_environment_describes_the_fixed_decode_protocol(monkeypatch):
    from drivelmm_o1_efficiency.runner import collect_environment, parse_args
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    args = parse_args(['--output-dir', 'o', '--checkpoint-dir', 'c', '--cache-dir', 'k'])
    env = collect_environment(args, 'cpu', dict(sha256='abc', count=4634, seed=None), merge_report=dict(modules=1))
    assert env['decode_steps'] == 32 and env['batch_size'] == 1 and env['dtype'] == 'bfloat16' and env['warmup'] == 10
    assert env['eos_ignored'] == '<|im_end|>' and 'fixed 32 decode steps' in env['decode_scope']
    assert env['sdpa_backends'] == ['FLASH_ATTENTION', 'EFFICIENT_ATTENTION'] and env['merge'] == dict(modules=1)
    assert env['model'] == dict(repo='ayeshaishaq/DriveLMMo1', revision='b3a76fe56fdebc858023e45b15dbbe9e007db983')


# ------------------------------------------------------------------ submit script (RTX 4090 server)

SCRIPT = ROOT / 'scripts' / 'rtx_4090' / 'submit_efficiency.sh'


def _bash():
    path = shutil.which('bash')
    if path is None:
        pytest.skip('bash not available')
    return path


def test_submit_script_is_valid_bash_with_the_server_rules():
    assert subprocess.run([_bash(), '-n', str(SCRIPT)]).returncode == 0
    text = SCRIPT.read_text(encoding='utf-8')
    assert '\r' not in text
    for needle in ('set -euo pipefail', 'CONDA_BIN="${CONDA_BIN:-/home/uet/miniconda3/envs/rg-lora/bin}"', 'export PATH="$CONDA_BIN:$PATH"',
                   'WORK_TMP="/tmp/uet_drivelmmo1_$$"', "trap 'rm -rf \"$WORK_TMP\"' EXIT", 'export HF_HOME="$WORK_TMP/hf_cache"',
                   'hashlib.file_digest', 'PIP_USER=0 pip install -q --no-cache-dir --no-deps --target "$WORK_TMP/pycompat"',
                   'transformers==4.46.3 tokenizers==0.20.4 sentencepiece==0.2.1 peft==0.13.2 einops',
                   'REPO_BRANCH="${REPO_BRANCH:-drivelmm-o1}"', 'OUT_HOME="${OUT_HOME:-$HOME/my_drivelmmo1/outputs_eff}"',
                   'CONFIGS="${CONFIGS:-base mvpruner_153 fastv_153}"', '--gpu-memory 22000', 'run_info.txt'):
        assert needle in text, needle
    assert not re.search(r'^\s*(pip|python\S*\s+-m\s+pip)\s+install(?!.*--target)', text, re.M)   # never into rg-lora


def _fake_bin(directory, log):
    """Stand-ins for the server tools; each logs its arguments."""
    directory.mkdir(parents=True)
    scripts = {
        'pip': 'echo "pip $*" >> "$LOG"',
        'git': 'echo "git $*" >> "$LOG"; mkdir -p "${@: -1}"',
        'curl': 'echo "curl $*" >> "$LOG"; out=""; while [ $# -gt 0 ]; do if [ "$1" = "-o" ]; then out="$2"; shift; fi; shift; done; echo zip > "$out"',
        'unzip': 'echo "unzip $*" >> "$LOG"; d="${@: -1}"; mkdir -p "$d/drivelmm_o1_cache_full"; echo {} > "$d/drivelmm_o1_cache_full/manifest.json"; echo x > "$d/drivelmm_o1_cache_full/features.f16"',
        'nvidia-smi': 'echo "NVIDIA GeForce RTX 4090"',
        'python': '''echo "python $*" >> "$LOG"
if [ "$1" = "-c" ]; then echo "python 3.10 torch x"; exit 0; fi
out=""; while [ $# -gt 0 ]; do if [ "$1" = "--output-dir" ]; then out="$2"; fi; shift; done
if [ -n "$out" ]; then mkdir -p "$out"; for f in summary.md summary.csv summary.json environment.json; do echo "| base |" > "$out/$f"; done; mkdir -p "$out/base"; echo big > "$out/base/samples.jsonl"; fi''',
    }
    for name, body in scripts.items():
        path = directory / name
        path.write_text('#!/usr/bin/env bash\nLOG="%s"\n%s\n' % (log.as_posix(), body), encoding='utf-8', newline='\n')
        path.chmod(0o755)


def test_submit_script_dry_run_with_fake_server_tools(tmp_path):
    log, home = tmp_path / 'calls.log', tmp_path / 'home'
    _fake_bin(tmp_path / 'bin', log)
    home.mkdir()
    # PATH entries are ':'-separated, so a Windows 'C:/...' directory must be given to bash in its MSYS form '/c/...'.
    msys = lambda p: re.sub(r'^([A-Za-z]):', lambda m: '/' + m.group(1).lower(), p.as_posix())  # noqa: E731
    env = dict(os.environ, CONDA_BIN=msys(tmp_path / 'bin'), HOME=msys(home))
    result = subprocess.run([_bash(), str(SCRIPT)], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = log.read_text().splitlines()
    pip = [c for c in calls if c.startswith('pip ')]
    assert len(pip) == 1 and '--target /tmp/uet_drivelmmo1_' in pip[0] and 'peft==0.13.2 einops' in pip[0]
    assert any(c.startswith('git clone --depth 1 -b drivelmm-o1 https://github.com/huyvanzzz/Log_Metrics.git') for c in calls)
    assert any('datasets/download/huyhuy12334/cache-drivelmmo1-test' in c for c in calls if c.startswith('curl'))
    run_line = next(c for c in calls if c.startswith('python -m drivelmm_o1_efficiency'))
    assert '--configs base mvpruner_153 fastv_153' in run_line and '--resume' in run_line
    assert '/drivelmm_o1_cache_full' in run_line and '--checkpoint-dir /tmp/uet_drivelmmo1_' in run_line
    assert any('download_full' in c for c in calls if c.startswith('python -c'))
    saved = sorted(p.name for p in (home / 'my_drivelmmo1' / 'outputs_eff').iterdir())
    assert saved == ['environment.json', 'run_info.txt', 'summary.csv', 'summary.json', 'summary.md']   # compact reports only
    assert 'RTX 4090' in (home / 'my_drivelmmo1' / 'outputs_eff' / 'run_info.txt').read_text()
    work = re.search(r'/tmp/uet_drivelmmo1_\d+', pip[0]).group(0)
    assert not Path(work).exists() or not any(Path(work).iterdir())               # trap removed the work folder


# ------------------------------------------------------------------ scope

def test_package_stays_in_scope():
    files = sorted((ROOT / 'drivelmm_o1_efficiency').glob('*.py'))
    assert {p.name for p in files} == {'__init__.py', '__main__.py', 'config.py', 'sampling.py', 'metrics.py', 'adapters.py',
                                      'runner.py', 'reporting.py'}
    for path in files:
        text = path.read_text(encoding='utf-8')
        assert 'max_memory_allocated' not in text and 'max_memory_reserved' not in text and 'Peak VRAM' not in text, path
        assert not re.search(r'^\s*(import|from)\s+drivelmm_o1\.(judge|scoring|attention_report)\b', text, re.M), path


def test_new_code_parses_as_python_3_10():
    """The RTX 4090 server env (rg-lora) runs Python 3.10: no 3.11+ syntax in the code the benchmark imports."""
    import ast
    names = [p for p in (ROOT / 'drivelmm_o1_efficiency').glob('*.py')] + [p for p in (ROOT / 'drivelmm_o1_prune').glob('*.py')]
    for path in names:
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path), feature_version=(3, 10))
