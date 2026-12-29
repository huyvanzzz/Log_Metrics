"""Latency of HAWK and PruneSID-Dyn through the efficiency harness (drivelmm_o1_select.baseline_efficiency). CPU only, tiny models."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_drivelmm_o1_efficiency import HIDDEN, VIS, RecordingClock, _fake_bin, tiny32, tiny_rows
from tests.test_drivelmm_o1_prune import VIS as SMALL_VIS
from tests.test_drivelmm_o1_prune import run_setup

SCALE, CAPACITY = 60.0, 64
SID = dict(name='sid_t', family='scores', score='prunesid', keep=40, before=0, dynamic=True, seed=0)
HAWK = dict(name='hawk_t', family='scores', score='hawk', keep=9, before=0)


@pytest.fixture(scope='module')
def model():
    return tiny32()


@pytest.fixture
def registry_copy(monkeypatch):
    """Registrations of a test never reach the other test files."""
    from drivelmm_o1_efficiency import adapters
    monkeypatch.setattr(adapters, 'REGISTRY', dict(adapters.REGISTRY))
    return adapters.REGISTRY


def features_of(frame):
    """Frames that differ in how alike their tokens are, so that the budgets differ."""
    n = int(frame[1:])
    g = torch.Generator().manual_seed(n)
    centres = torch.randn(9, HIDDEN, generator=g)
    x = centres[torch.randint(9, (VIS,), generator=g)] + .6 * torch.randn(VIS, HIDDEN, generator=g) + .3 + .3 * n
    return x.half()


class Store:
    def get(self, frame):
        return features_of(frame).numpy()


def sid_session(model, clock=None, **kw):
    from drivelmm_o1_efficiency.metrics import CpuClock
    from drivelmm_o1_select.baseline_efficiency import PruneSidAdapter
    adapter = PruneSidAdapter(SID, scale=SCALE, capacity=CAPACITY, visual_tokens=VIS, **kw)
    return adapter.build_session(model, max_prompt_length=max(len(r['input_ids']) for r in tiny_rows(3)), max_new_tokens=6, clock=clock or CpuClock())


def expected_ids(frame):
    from drivelmm_o1_select import prunesid
    x = features_of(frame).float()
    rho = prunesid.similarity_mean(x)
    return prunesid.select_frame(x, round(SCALE * (1 - rho)), 0, rho).tolist()


# ------------------------------------------------------------------ PruneSID

@pytest.mark.parametrize('shape', [(96, 48), (40, 90)])
def test_components_equal_torch_with_the_same_start(shape):
    from drivelmm_o1_select import baseline_efficiency as be, prunesid
    x = torch.randn(shape, generator=torch.Generator().manual_seed(3))
    start = be.start_matrix(min(shape), 12, 0)
    torch.testing.assert_close(be.components(x, start), prunesid.components(x, 12, 0), rtol=1e-4, atol=1e-5)


def test_prunesid_keeps_the_tokens_of_the_quality_run_with_a_budget_per_question(model):
    from drivelmm_o1_select.session import SelectionSession
    session, budgets = sid_session(model), []
    for row in tiny_rows(3):
        projected = features_of(row['frame'])[None]
        logits, past = session.prefill_staged(session.stage(row, projected))
        kept, counts = session.stages['0'][0].tolist(), list(session.layer_counts)
        token = logits[:, -1].argmax(-1, keepdim=True)
        steps = [session.decode(token) for _ in range(3)]
        assert kept == expected_ids(row['frame']) and counts == [len(kept)] * 32
        assert all(k.shape[-2] == len(row['input_ids']) - VIS + len(kept) for k, _ in past[:1])
        budgets.append(len(kept))
        quality = SelectionSession(model, dict(SID, keep=CAPACITY), batch_capacity=1, max_prompt_length=len(row['input_ids']), max_new_tokens=6, visual_tokens=VIS)
        expected, _ = quality.prefill([dict(row, row=0, selected=kept)], projected)
        torch.testing.assert_close(logits, expected)
        for step in steps:
            torch.testing.assert_close(step, quality.decode(token))
        quality.close()
    session.close()
    assert len(set(budgets)) > 1
    assert not model.model.layers[0]._forward_pre_hooks


def test_the_order_inside_a_group_is_that_of_the_quality_code():
    from drivelmm_o1_select import baseline_efficiency as be
    strength = np.array([.2, .9, .2, .5, .7, .2], dtype=np.float32)
    kept = [1, 3]
    assert be.ranked(strength, kept).tolist() == kept + [i for i in np.argsort(-strength, kind='stable') if i not in kept] == [1, 3, 4, 0, 2, 5]


# ------------------------------------------------------------------ HAWK

def test_hawk_keeps_the_tokens_of_the_quality_run(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1_efficiency.metrics import CpuClock
    from drivelmm_o1_prune.positions import positions
    from drivelmm_o1_select import hawk
    from drivelmm_o1_select.baseline_efficiency import HawkAdapter
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    path = tmp_path / 'w.json'
    path.write_text(json.dumps(dict(weights=[.1, .2, .3, .4])))
    expected = hawk.select_questions(engine, source, samples, hawk.load_weights(path, 4), 9).tolist()
    rows = [dict(sample_id=e['sample']['id'], frame=e['sample']['frame'], input_ids=e['ids'], **positions(e, eos_id=engine.eos_id))
            for e in engine.encode_all(samples)]
    lm = engine.model.language_model
    session = HawkAdapter(HAWK, weights=path, visual_tokens=SMALL_VIS).build_session(
        lm, max_prompt_length=max(len(r['input_ids']) for r in rows), max_new_tokens=4, clock=CpuClock())
    for row, ids in zip(rows, expected):
        projected = torch.from_numpy(np.array(source.store.get(row['frame'])))[None]
        logits, _ = session.prefill_staged(session.stage(row, projected))
        assert session.stages['0'][0].tolist() == ids and set(session.layer_counts) == {9}
        assert torch.isfinite(logits).all()
    session.close()


# ------------------------------------------------------------------ what is timed

def test_everything_the_choice_computes_lies_between_the_two_marks(model, monkeypatch):
    from drivelmm_o1_select import baseline_efficiency as be
    log = []
    for name in ('similarity_mean', 'suppress', 'quotas'):
        real = getattr(be.prunesid, name)
        monkeypatch.setattr(be.prunesid, name, lambda *a, _r=real, _n=name: (log.append(_n), _r(*a))[1])
    real = be.components
    monkeypatch.setattr(be, 'components', lambda *a: (log.append('pca'), real(*a))[1])
    session, row = sid_session(model, RecordingClock(log)), tiny_rows(1)[0]
    hook = model.model.layers[0].register_forward_hook(lambda *a: log.append('layer0'))
    prepared = session.stage(row, features_of(row['frame'])[None])
    assert log == []                                                            # staging chooses nothing
    logits, _ = session.prefill_staged(prepared)
    hook.remove()
    assert [k for k in dict.fromkeys(log)] == ['record', 'similarity_mean', 'pca', 'suppress', 'quotas', 'layer0']
    assert log.count('record') == 2 and log[-2:] == ['record', 'layer0']
    assert session.selection_ms() > 0
    before = len(log)
    session.decode(logits[:, -1].argmax(-1))
    assert 'record' not in log[before:]
    session.close()


def test_the_clock_check_sees_time_spent_on_the_cpu():
    from drivelmm_o1_efficiency.metrics import CpuClock
    from drivelmm_o1_select.baseline_efficiency import check_clock
    assert check_clock(CpuClock()) >= 20

    class Blind(CpuClock):
        def event(self):
            event = super().event()
            event.elapsed_time = lambda end: 0.01
            return event
    with pytest.raises(RuntimeError, match='CPU'):
        check_clock(Blind())


# ------------------------------------------------------------------ harness

def test_the_harness_measures_prunesid_and_the_tokens_are_saved(model, registry_copy, tmp_path):
    from drivelmm_o1_efficiency.metrics import CpuClock
    from drivelmm_o1_efficiency.runner import run_config
    from drivelmm_o1_efficiency.sampling import sample_checksum
    from drivelmm_o1_select.baseline_efficiency import PruneSidAdapter
    registry_copy['sid_t'] = PruneSidAdapter(SID, scale=SCALE, capacity=CAPACITY, visual_tokens=VIS, output_dir=tmp_path)
    rows = tiny_rows(3)
    ids = [r['sample_id'] for r in rows]
    result = run_config('sid_t', model, rows, Store(), CpuClock(), tmp_path, sample=dict(sample_ids=ids, sha256=sample_checksum(ids)),
                        warmup=2, decode_steps=3)
    expected = [expected_ids(r['frame']) for r in rows]
    assert result['status'] == 'complete' and result['n_samples'] == 3 and result['selection_ms'] > 0
    assert result['tokens'] == pytest.approx(np.mean([len(e) for e in expected]))
    saved = [json.loads(line) for line in (tmp_path / 'sid_t' / 'tokens.jsonl').read_text().splitlines()]
    assert [s['sample_id'] for s in saved] == ids and [s['selected'] for s in saved] == expected
    assert all(0 < s['cpu_ms'] for s in saved)


def test_only_the_two_153_configs_are_registered(registry_copy):
    from drivelmm_o1_efficiency import config
    from drivelmm_o1_select import baseline_efficiency as be, efficiency
    from drivelmm_o1_select.config import method_config
    efficiency.register_adapters()
    efficiency.register_adapters()
    assert [n for n in registry_copy if n.startswith(('hawk', 'prunesid'))] == ['hawk_all_153', 'prunesid_dyn_153']
    assert config.validate_configs(['hawk_all_153', 'prunesid_dyn_153']) == ['hawk_all_153', 'prunesid_dyn_153']
    assert all(registry_copy[n].method == method_config(n) for n in ('hawk_all_153', 'prunesid_dyn_153'))
    assert registry_copy['hawk_all_153'].weights.name == 'hawk_weights_8b_all_layers.json'
    assert (be.SCALE, be.CAPACITY) == (229.47906996031352, 166)


def test_main_gives_the_output_folder_to_the_new_adapters(registry_copy, monkeypatch, tmp_path):
    from drivelmm_o1_efficiency import runner
    from drivelmm_o1_select import efficiency
    monkeypatch.setattr(runner, 'main', lambda argv: None)
    efficiency.main(['--output-dir', str(tmp_path), '--checkpoint-dir', 'c', '--cache-dir', 'k', '--configs', 'hawk_all_153'])
    assert Path(registry_copy['hawk_all_153'].output_dir) == Path(registry_copy['prunesid_dyn_153'].output_dir) == tmp_path


# ------------------------------------------------------------------ job script

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'rtx_4090' / 'submit_efficiency_hawk_prunesid.sh'


@pytest.fixture
def server(tmp_path):
    bash = shutil.which('bash') or pytest.skip('bash not available')
    log, home, tools = tmp_path / 'calls.log', tmp_path / 'home', tmp_path / 'bin'
    _fake_bin(tools, log)
    home.mkdir()
    msys = lambda p: re.sub(r'^([A-Za-z]):', lambda m: '/' + m.group(1).lower(), p.as_posix())  # noqa: E731

    def fake(name, body):
        (tools / name).write_text(f'#!/usr/bin/env bash\nLOG="{log.as_posix()}"\n{body}\n', encoding='utf-8', newline='\n')
        (tools / name).chmod(0o755)
    fake('nvidia-smi', 'case "$*" in *utilization.gpu*) echo "[HAMI-core Msg]: Initializing....."; echo "${UTIL:-0}";; *) echo "00000000:01:00.0, RTX 4090";; esac')
    fake('sleep', ':')
    fake('git', 'echo "git $*" >> "$LOG"\nif [ "$1" = clone ]; then for d in "$@"; do :; done; mkdir -p "$d/drivelmm_o1_select"\n'
                '[ -n "${OLD:-}" ] || echo > "$d/drivelmm_o1_select/baseline_efficiency.py"; else echo abc; fi')
    fake('python', 'echo "python $*" >> "$LOG"\ncase "$*" in *check_clock*) exit ${CLOCK_RC:-0};;\n'
                   '*"-m drivelmm_o1_select.efficiency"*) while [ $# -gt 0 ]; do [ "$1" = --output-dir ] && out="$2"; shift; done\n'
                   'mkdir -p "$out/hawk_all_153"; echo "{}" > "$out/hawk_all_153/result.json"; [ -n "${RC:-}" ] && exit $RC; echo TABLE > "$out/summary.md";;\nesac')

    def go(**extra):
        env = dict(os.environ, CONDA_BIN=msys(tools), HOME=msys(home), **extra)
        done = subprocess.run([bash, str(SCRIPT)], env=env, capture_output=True, text=True, encoding='utf-8', timeout=120)
        return done, log.read_text().splitlines() if log.exists() else [], home / 'my_drivelmmo1' / 'outputs_eff_hawk_prunesid'
    return go


def test_script_line_endings_and_memory():
    assert b'\r' not in SCRIPT.read_bytes()
    text = SCRIPT.read_text(encoding='utf-8')
    assert '--gpu-memory 22000' in text and 'LIMIT' not in text


def test_script_checks_the_clock_and_measures_both_in_one_run(server):
    done, calls, out = server()
    assert done.returncode == 0, done.stdout + done.stderr
    clock = next(i for i, c in enumerate(calls) if 'check_clock' in c)
    measured = [i for i, c in enumerate(calls) if c.startswith('python -m drivelmm_o1_select.efficiency')]
    assert len(measured) == 1 and clock < measured[0]
    assert '--configs hawk_all_153 prunesid_dyn_153' in calls[measured[0]] and '--resume' in calls[measured[0]]
    info = next(out.glob('run_info_*.txt')).read_text()
    assert '00000000:01:00.0' in info and 'load' in info and 'TABLE' in done.stdout
    work = re.search(r'/tmp/uet_\w+', '\n'.join(calls)).group(0)
    assert not Path(work).exists()


def test_script_keeps_what_is_finished_when_a_later_config_fails(server):
    done, _, out = server(RC='5')
    assert done.returncode == 5 and (out / 'hawk_all_153' / 'result.json').exists()


@pytest.mark.parametrize('util, message', [('99', 'the GPU is in use'), ('N/A', 'cannot read')])
def test_script_stops_before_any_download_when_the_gpu_is_busy(server, util, message):
    done, calls, _ = server(UTIL=util)
    assert done.returncode == 3 and message in done.stderr and not calls


def test_script_stops_on_an_old_branch_or_a_blind_clock(server):
    done, calls, _ = server(OLD='1')
    assert done.returncode == 2 and 'was it pushed' in done.stderr and not any('datasets/download' in c for c in calls)
    done, calls, _ = server(CLOCK_RC='1')
    assert done.returncode != 0 and not any('-m drivelmm_o1_select.efficiency' in c for c in calls)
