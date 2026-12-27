"""Latency of Prune2Drive through the efficiency harness (drivelmm_o1_select.efficiency). CPU only, tiny model."""
import numpy as np
import pytest
import torch

from tests.test_drivelmm_o1_efficiency import VIS, FakeStore, RecordingClock, projected_of, tiny32, tiny_rows

METHOD = dict(name='tfps_t', family='tfps', keep=12, before=1, views=[2, 3, 2, 2, 2, 1], seed=0)
ROW_OF = {'s0': 40, 's1': 7, 's2': 1000}


@pytest.fixture(scope='module')
def model():
    return tiny32()


@pytest.fixture
def registry(monkeypatch):
    """Registrations of a test never reach the other test files."""
    from drivelmm_o1_efficiency import adapters
    monkeypatch.setattr(adapters, 'REGISTRY', dict(adapters.REGISTRY))
    return adapters.REGISTRY


def build(model, rows, clock, new=6):
    from drivelmm_o1_select.efficiency import TfpsAdapter
    adapter = TfpsAdapter(METHOD, row_of=ROW_OF, visual_tokens=VIS)
    return adapter.build_session(model, max_prompt_length=max(len(r['input_ids']) for r in rows), max_new_tokens=new, clock=clock)


def test_importing_registers_nothing_and_register_adds_every_prune2drive_budget(registry):
    from drivelmm_o1_select import efficiency
    assert 'prune2drive_153' not in registry
    efficiency.register_adapters()
    efficiency.register_adapters()                                             # twice is harmless
    assert [n for n in registry if n.startswith('prune2drive')] == ['prune2drive_153', 'prune2drive_76', 'prune2drive_109', 'prune2drive_30']


def test_timed_session_selects_the_same_tokens_and_logits_as_the_quality_session(model):
    from drivelmm_o1_efficiency.metrics import CpuClock
    from drivelmm_o1_select.session import SelectionSession
    rows = tiny_rows(3)
    timed = build(model, rows, CpuClock())
    for row in rows:
        logits, past = timed.prefill_staged(timed.stage(row, projected_of(row)))
        kept, counts = timed.stages['1'].clone(), list(timed.layer_counts)
        token = logits[:, -1].argmax(-1, keepdim=True)
        step = timed.decode(token)
        quality = SelectionSession(model, METHOD, batch_capacity=1, max_prompt_length=len(row['input_ids']), max_new_tokens=6, visual_tokens=VIS)
        expected, _ = quality.prefill([dict(row, row=ROW_OF[row['sample_id']])], projected_of(row))
        torch.testing.assert_close(logits, expected)
        torch.testing.assert_close(step, quality.decode(token))
        assert kept.tolist() == quality.stages['1'].tolist()
        assert counts == [VIS] + [12] * 31
        assert past[0][0].shape[-2] == len(row['input_ids']) and past[1][0].shape[-2] == len(row['input_ids']) - VIS + 12
        quality.close()
    timed.close()
    assert not model.model.layers[0]._forward_hooks and not model.model.layers[1]._forward_pre_hooks


def test_selection_is_one_event_pair_inside_the_prefill_and_none_during_decode(model):
    log, rows = [], tiny_rows(1)
    session = build(model, rows, RecordingClock(log))
    prepared = session.stage(rows[0], projected_of(rows[0]))
    assert log == []
    logits, _ = session.prefill_staged(prepared)
    assert log == ['record', 'record']                                         # begin and end of the selection, no sync
    assert session.selection_ms() >= 0
    session.decode(logits[:, -1].argmax(-1))
    assert log == ['record', 'record']
    session.close()


def test_the_harness_measures_the_registered_method(model, registry, tmp_path):
    from drivelmm_o1_efficiency import config, reporting
    from drivelmm_o1_efficiency.metrics import CpuClock
    from drivelmm_o1_efficiency.runner import run_config
    from drivelmm_o1_efficiency.sampling import sample_checksum
    from drivelmm_o1_select.efficiency import TfpsAdapter
    registry['tfps_t'] = TfpsAdapter(METHOD, row_of=ROW_OF, visual_tokens=VIS)
    rows = tiny_rows(3)
    ids = [r['sample_id'] for r in rows]
    result = run_config('tfps_t', model, rows, FakeStore(), CpuClock(), tmp_path,
                        sample=dict(sample_ids=ids, sha256=sample_checksum(ids)), warmup=1, decode_steps=3)
    assert result['status'] == 'complete' and result['n_samples'] == 3 and result['selection_ms'] > 0
    assert result['tokens'] == pytest.approx((VIS + 31 * 12) / 32)
    assert config.validate_configs(['tfps_t']) == ['tfps_t']
    table = reporting.build_summary({'tfps_t': result})
    assert table[0]['Config'] == 'tfps_t' and table[0]['Speedup (Pre.)'] is None


def test_main_registers_and_defaults_to_prune2drive_153(registry, monkeypatch):
    from drivelmm_o1_efficiency import runner
    from drivelmm_o1_select import efficiency
    seen = []
    monkeypatch.setattr(runner, 'main', lambda argv: seen.append(argv))
    base = ['--output-dir', 'o', '--checkpoint-dir', 'c', '--cache-dir', 'k']
    efficiency.main(base)
    efficiency.main(base + ['--configs', 'prune2drive_76'])
    assert seen[0] == base + ['--configs', 'prune2drive_153'] and seen[1] == base + ['--configs', 'prune2drive_76']
    assert 'prune2drive_153' in registry


def test_prune2drive_109_is_measured_with_the_budget_of_the_quality_run(registry):
    """The registered method is the quality run's own config: 109 tokens after layer 0, 153.6 per layer on average."""
    from drivelmm_o1_efficiency import config
    from drivelmm_o1_select import efficiency
    from drivelmm_o1_select.config import method_config
    efficiency.register_adapters()
    assert config.validate_configs(['prune2drive_109']) == ['prune2drive_109']
    method = registry['prune2drive_109'].method
    assert method == method_config('prune2drive_109')
    assert method['before'] == 1 and method['views'] == [11, 41, 19, 11, 19, 8]
    assert (1536 + 31 * method['keep']) / 32 == pytest.approx(153.6, abs=0.05)
