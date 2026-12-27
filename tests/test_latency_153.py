"""CPU tests for internvl_latency_153: prune2drive_153, prune2drive_93 and mvpruner_l16_153 in one latency job.

Timing numbers need the real RTX 4090; these tests check the token choice, the sessions, the CLI and the job script.
"""
import os
import subprocess
from pathlib import Path

import pytest
import torch

from test_internvl_efficiency import (FakeCache, RecordingClock, TINY_LLM, find_bash, native_type,  # noqa: F401
                                      tiny24, tiny_rows)
from test_internvl_prune2drive import clean_registry, prefill, reference_tfps  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'rtx_4090' / 'submit_latency_153.sh'
P153, P93, MVP = NAMES = ['prune2drive_153', 'prune2drive_93', 'mvpruner_l16_153']
COUNTS_93 = [35, 10, 16, 16, 6, 10]           # Front, Front-Left, Front-Right, Back, Back-Left, Back-Right
LAYERS = {P153: [1536] + [153] * 23, P93: [1536] + [93] * 23, MVP: [200] * 16 + [60] * 8}


def build(name, model, rows, clock=None, new=6):
    from internvl_efficiency import adapters
    from internvl_efficiency.metrics import make_clock
    from internvl_latency_153.session import register_adapters
    register_adapters()
    return adapters.get_adapter(name).build_session(
        model, max_prompt_length=max(len(r['input_ids']) for r in rows), max_new_tokens=new,
        clock=clock or make_clock('cpu'))


# ------------------------------------------------------------------ token choice

def test_names_and_camera_counts():
    from internvl_latency_153 import config
    from internvl_prune2drive.config import view_counts
    assert list(config.NAMES) == NAMES
    assert view_counts(config.KEEP_93) == COUNTS_93 and sum(COUNTS_93) == config.KEEP_93 == 93


@pytest.mark.parametrize('name,average', [(P153, 210.625), (P93, 153.125), (MVP, 460 / 3)])
def test_every_layer_runs_with_the_agreed_number_of_tokens(clean_registry, tiny24, name, average):
    rows, cache = tiny_rows(1), FakeCache()
    session = build(name, tiny24, rows)
    _, past = prefill(session, rows[0], cache)
    n = len(rows[0]['input_ids'])
    assert session.layer_counts == LAYERS[name]
    assert sum(session.layer_counts) / 24 == pytest.approx(average)
    assert [p[0].shape[-2] for p in past] == [n - 1536 + c for c in LAYERS[name]]
    session.close()


def test_prune2drive_93_is_the_sequential_tfps_and_a_subset_of_the_153_tokens(clean_registry, tiny24):
    rows, cache = tiny_rows(1), FakeCache()
    chosen, visual = {}, {}
    for name in (P153, P93):
        session = build(name, tiny24, rows)
        prefill(session, rows[0], cache)
        chosen[name] = session.stages['1'][0].tolist()
        if name == P93:                                       # hidden states of all tokens entering layer 1
            hook = tiny24.model.layers[1].register_forward_pre_hook(
                lambda module, args: visual.__setitem__(1, args[0].clone()))
            try:
                session._run_prefill(session.stage(rows[0], [cache[0]])['state'], use_cache=False,
                                     disable_pruning=True, record=False)
            finally:
                hook.remove()
        session.close()
    states = visual[1][0, rows[0]['image_positions']]
    assert chosen[P93] == sorted(v * 256 + i for v, k in enumerate(COUNTS_93)
                                 for i in reference_tfps(states[v * 256:(v + 1) * 256], k))
    assert [sum(i // 256 == v for i in chosen[P93]) for v in range(6)] == COUNTS_93
    assert set(chosen[P93]) < set(chosen[P153])


def test_mvpruner_l16_picks_the_tokens_of_the_quality_benchmark(clean_registry, tiny24):
    from internvl_baseline_bench.engine import BaselinePruningSession
    from internvl_mvpruner_l16.config import method_config
    rows, cache = tiny_rows(1), FakeCache()
    session = build(MVP, tiny24, rows)
    logits, _ = prefill(session, rows[0], cache)
    timed = {k: v.tolist() for k, v in session.stages.items()}
    session.close()
    quality = BaselinePruningSession(tiny24, method_config(MVP), batch_capacity=1,
                                     max_prompt_length=len(rows[0]['input_ids']), max_new_tokens=6)
    expected, _ = quality.prefill(rows, [cache[0]])
    assert timed == {k: v.tolist() for k, v in quality.stages.items()}
    assert {k: len(v[0]) for k, v in timed.items()} == {'0': 200, '16': 60}
    torch.testing.assert_close(logits, expected, atol=0, rtol=0)
    quality.close()


@pytest.mark.parametrize('name', [P93, MVP])
def test_cached_prefill_and_decode_equal_the_uncached_recompute(clean_registry, tiny24, name):
    rows, cache = tiny_rows(1), FakeCache()
    session = build(name, tiny24, rows)
    with torch.inference_mode():
        logits, _ = prefill(session, rows[0], cache)
        stages = {k: v.clone() for k, v in session.stages.items()}
        cached, token, generated = [logits], logits[:, -1].argmax(-1), []
        for _ in range(3):
            generated.append(token)
            logits = session.decode(token)
            cached.append(logits)
            token = logits[:, -1].argmax(-1)
        ids = torch.stack(generated, 1)
        for steps, got in enumerate(cached):
            expected = session.recompute(rows, [cache[0]], ids[:, :steps], frozen_stages=stages)
            torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    session.close()


@pytest.mark.parametrize('name,events', [(P93, 4), (MVP, 8)])
def test_measure_sample_checks_kv_and_syncs_once_in_prefill(clean_registry, tiny24, name, events):
    """events: the prefill pair + one pair for T-FPS, or three pairs for MVPruner (stage 1, attention, stage 2)."""
    from internvl_efficiency.runner import measure_sample
    rows, cache, log = tiny_rows(1), FakeCache(), []
    session = build(name, tiny24, rows, RecordingClock(log), new=4)
    result = measure_sample(session, rows[0], cache, session.clock, decode_steps=3, check_kv=True,
                            kv_geometry=dict(kv_heads=2, head_dim=8, dtype_bytes=4), flops_config=TINY_LLM)
    assert result['layer_counts'] == LAYERS[name]
    assert 0.0 < result['selection_ms'] <= result['prefill_ms']
    assert log[:log.index('sync') + 1] == ['record'] * events + ['sync'] and log.count('sync') == 1 + 3
    session.close()


# ------------------------------------------------------------------ registration and CLI

def test_importing_the_package_registers_nothing(clean_registry):
    import internvl_latency_153.__main__  # noqa: F401
    from internvl_efficiency import config
    assert not set(NAMES) & set(config.known_configs())


def test_main_measures_the_three_configurations_by_default(clean_registry, monkeypatch):
    from internvl_efficiency import config, runner
    from internvl_latency_153 import __main__ as cli
    calls = []
    monkeypatch.setattr(runner, 'main', lambda argv: calls.append(argv))
    cli.main(['--output-dir', 'o'])
    cli.main(['--output-dir', 'o', '--configs', MVP])
    assert calls == [['--output-dir', 'o', '--configs'] + NAMES, ['--output-dir', 'o', '--configs', MVP]]
    assert config.known_configs() == list(config.CONFIGS) + NAMES
    assert config.validate_configs(NAMES) == NAMES
    assert runner.parse_args(calls[0]).decode_steps == 32


# ------------------------------------------------------------------ job script

def test_script_is_valid_bash_and_measures_like_the_earlier_rows():
    raw = SCRIPT.read_bytes()
    text = raw.decode('utf-8')
    assert b'\r' not in raw and text.startswith('#!/usr/bin/env bash') and 'set -euo pipefail' in text
    for wanted in ('-m internvl_latency_153', 'my_internvl/outputs_latency_153', 'efficiency_sample_ids_2000.json',
                   '--decode-steps 32', 'gpu_log.csv', 'transformers==4.46.3', 'internvl2-5-2b-benchmark'):
        assert wanted in text, wanted
    done = subprocess.run([find_bash(), '-n', SCRIPT.relative_to(ROOT).as_posix()], cwd=ROOT, capture_output=True,
                          text=True, timeout=30)
    assert done.returncode == 0, done.stderr


def run_script(tmp_path, smi, extra=None):
    """Run the real script with stand-ins on PATH; the stand-in pip, the first step after the GPU check, exits 42."""
    tools = tmp_path / 'bin'
    tools.mkdir()
    fakes = dict({'nvidia-smi': smi, 'sleep': 'exit 0', 'pip': 'exit 42'}, **(extra or {}))
    for name, body in fakes.items():
        (tools / name).write_bytes(f'#!/usr/bin/env bash\n{body}\n'.encode())
        (tools / name).chmod(0o755)
    bash = find_bash()
    path = subprocess.run([bash, '-c', 'cd bin && pwd'], cwd=tmp_path, capture_output=True, text=True).stdout.strip()
    env = dict(os.environ, CONDA_BIN=path, OUT_HOME=(tmp_path / 'out').as_posix())
    return subprocess.run([bash, SCRIPT.as_posix()], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize('smi,code', [
    ('echo "[HAMI-core Msg(1:2:libvgpu.c:879)]: Initializing....."; echo 0', 42),   # idle: goes on to pip
    ('echo 9', 42),
    ('echo 10', 3),
    ('n=$(cat n 2>/dev/null || echo 0); echo $((n+1)) > n; [ "$n" = 3 ] && echo 99 || echo 0', 3),   # busy once
    ('exit 1', 3),
    ('echo "[N/A]"', 3),
])
def test_script_stops_before_any_download_unless_the_gpu_is_idle(tmp_path, smi, code):
    done = run_script(tmp_path, smi)
    assert done.returncode == code, done.stdout + done.stderr
    if code == 3:
        assert 'GPU' in done.stderr and not (tmp_path / 'out').exists()


def test_script_saves_finished_configurations_when_the_measurement_fails(tmp_path):
    git = r'''if [ "$1" = clone ]; then d="${@: -1}"; mkdir -p "$d/internvl_latency_153"; : > "$d/internvl_latency_153/__main__.py"
else echo abc123; fi'''
    python = r'''case "$*" in
*internvl_latency_153*)
  while [ $# -gt 0 ]; do [ "$1" = --output-dir ] && out="$2"; shift; done
  mkdir -p "$out/prune2drive_153" "$out/prune2drive_93"
  echo r > "$out/prune2drive_153/result.json"; echo s > "$out/prune2drive_153/samples.jsonl"
  echo p > "$out/prune2drive_93/samples.partial.jsonl"
  exit 7;;
*) echo sha;;
esac'''
    unzip = 'd="${@: -1}"; mkdir -p "$d/c"; : > "$d/c/projected.npy"'
    curl = 'while [ $# -gt 0 ]; do [ "$1" = -o ] && : > "$2"; shift; done'
    done = run_script(tmp_path, 'echo 0', dict(pip='exit 0', git=git, python3=python, unzip=unzip, curl=curl))
    out = tmp_path / 'out'
    assert done.returncode == 7, done.stdout + done.stderr
    assert (out / 'prune2drive_153' / 'result.json').read_text().strip() == 'r'
    assert (out / 'prune2drive_153' / 'samples.jsonl').exists() and (out / 'run_info.txt').exists()
    assert (out / 'gpu_log.csv').exists() and not (out / 'prune2drive_93').exists()
