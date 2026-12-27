"""Prune2Drive at the papers' average budgets (prune2drive_109, prune2drive_30), T-FPS before the LLM (tfps_pre_76) and their
two-GPU RTX 4090 script. CPU only, tiny model."""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch

from tests.conftest import ROOT
from tests.test_drivelmm_o1_diversity import feature_store
from tests.test_drivelmm_o1_efficiency import _fake_bin
from tests.test_drivelmm_o1_prune import quiet, read_lines, run_setup
from tests.test_drivelmm_o1_select import author_fps

SCRIPT = ROOT / 'scripts' / 'rtx_4090' / 'submit_p2d_2gpu.sh'
P90, P95, PRE = 'prune2drive_109', 'prune2drive_30', 'tfps_pre_76'
SMALL_VIEWS = [2, 3, 2, 1, 1, 1]


# ------------------------------------------------------------------ config

def test_the_three_configs_and_the_old_ones_unchanged():
    from drivelmm_o1_select import config
    ratios = [0.06, 0.22, 0.10, 0.06, 0.10, 0.04]
    old = dict(name='prune2drive_76', family='tfps', keep=76, before=1, views=[8, 29, 13, 8, 13, 5], ratios=ratios, seed=0)
    assert config.method_config('prune2drive_76') == old             # run.json of the finished runs stores this dict
    assert config.method_config(P90) == dict(old, name=P90, keep=109, views=[11, 41, 19, 11, 19, 8])
    assert config.method_config(P95) == dict(old, name=P95, keep=30, views=[3, 12, 5, 3, 5, 2])
    assert config.method_config(PRE) == dict(name=PRE, family='scores', score='tfps', keep=76, before=0, views=old['views'], ratios=ratios, seed=0)
    assert [c['name'] for c in config.CONFIGS] == ['sum32_76', 'qcts_76', 'prune2drive_153', 'prune2drive_76']


def test_the_average_over_the_layers_matches_mvpruner():
    from drivelmm_o1_prune import config as prune
    from drivelmm_o1_select import config
    mean = lambda m: (prune.VISUAL * m['before'] + m['keep'] * (prune.LAYERS - m['before'])) / prune.LAYERS  # noqa: E731
    mvpruner = lambda name: np.mean(prune.layer_token_counts(prune.method_config(name)))  # noqa: E731
    for name, other in ((P90, 'mvpruner_153'), (P95, 'mvpruner_76')):
        assert abs(mean(config.method_config(name)) - mvpruner(other)) < 0.5
        keep = config.method_config(name)['keep']                    # no other whole number of tokens is closer
        gaps = {k: abs(mean(dict(before=1, keep=k)) - mvpruner(other)) for k in (keep - 1, keep, keep + 1)}
        assert min(gaps, key=gaps.get) == keep


def test_a_smaller_budget_keeps_a_subset_of_a_larger_one():
    from drivelmm_o1_select import config
    from drivelmm_o1_select.tfps import select_views
    x = torch.randn(2, 1536, 32, generator=torch.Generator().manual_seed(0))
    kept = {k: select_views(x, [5, 4000], config.view_counts(k), 0).tolist() for k in (30, 76, 109, 153)}
    for less, more in ((30, 76), (76, 109), (109, 153)):
        assert all(set(a) < set(b) for a, b in zip(kept[less], kept[more]))


# ------------------------------------------------------------------ select

def small():
    from drivelmm_o1_select import config
    return dict(config.method_config(PRE), keep=10, views=SMALL_VIEWS)


def test_pre_llm_selection_is_the_authors_rule_on_the_projected_features(tmp_path):
    from drivelmm_o1_select import runner
    from drivelmm_o1_select.tfps import first_tokens
    samples = [dict(id=f'q{i}', frame=f'f{i % 2}') for i in range(8)]
    store = feature_store(tmp_path / 'cache', ['f1', 'f0'])          # the cache rows are in another order
    method = small()
    out = runner.select(method, samples, None, tmp_path / 'sel', layers=3, visual=24, features=store)
    assert out.shape == (8, 10) and out.dtype == np.uint16
    for n, sample in enumerate(samples):
        x = torch.from_numpy(np.array(store.get(sample['frame']))).float().reshape(6, 4, -1)
        first = first_tokens([n], 6, 4, 0).tolist()                  # the start of prune2drive_* for the same question
        expected = sorted(v * 4 + i for v in range(6) for i in author_fps(x[v], SMALL_VIEWS[v], first[v]))
        assert out[n].tolist() == expected
    assert len({tuple(r) for r in out[::2].tolist()}) > 1            # random start per question, as in prune2drive_*
    np.testing.assert_array_equal(out, runner.load_selection(tmp_path / 'sel', method, samples))
    stats = json.loads((tmp_path / 'sel' / f'{PRE}_stats.json').read_text())
    assert stats['config'] == method and stats['tokens_per_camera'] == SMALL_VIEWS


def test_select_says_what_is_missing(tmp_path):
    from drivelmm_o1_select import runner
    samples = [dict(id='q0', frame='f0')]
    with pytest.raises(ValueError, match='cache-dir'):
        runner.select(small(), samples, None, tmp_path / 'sel', layers=3, visual=24)
    with pytest.raises(ValueError, match='visual tokens'):
        runner.select(small(), samples, None, tmp_path / 'sel', layers=3, visual=48, features=feature_store(tmp_path / 'cache', ['f0']))
    assert not (tmp_path / 'sel').exists()


def test_the_select_command_needs_the_cache_and_no_attention(tmp_path, monkeypatch):
    import drivelmm_o1.data
    from drivelmm_o1_select import __main__ as cli
    from drivelmm_o1_select import runner
    store = feature_store(tmp_path / 'cache', ['f0'])
    seen = []
    monkeypatch.setattr(drivelmm_o1.data, 'load_samples', lambda: [dict(id='q0', frame='f0')])
    monkeypatch.setattr(runner, 'select', lambda method, *a, **k: (seen.append((method['name'], k)), np.zeros((1, 76)))[1])
    cli.main(['select', '--config', PRE, '--cache-dir', str(store.directory), '--out', str(tmp_path / 's')])
    assert seen[0][0] == PRE and seen[0][1]['features'].get('f0').shape == (24, 32)
    with pytest.raises(SystemExit, match='cache-dir'):
        cli.main(['select', '--config', PRE, '--out', str(tmp_path / 's')])


# ------------------------------------------------------------------ select -> generate -> acc

def test_selected_tokens_reach_the_model_and_a_stopped_run_continues(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1_prune.acc import accuracy
    from drivelmm_o1_select import runner
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    method = small()
    store = feature_store(tmp_path / 'features', sorted({s['frame'] for s in samples}))
    runner.select(method, samples, None, tmp_path / 'sel', layers=3, visual=24, features=store)
    selected = runner.load_selection(tmp_path / 'sel', method, samples)
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        whole = runner.run(engine, source, samples, method, tmp_path / 'whole', 2, monitor, selected=selected, log=quiet)
        part = runner.run(engine, source, samples, method, tmp_path / 'part', 2, monitor, selected=selected, log=quiet, max_batches=1)
        assert 0 < len(part.done) < len(samples)
        part = runner.run(engine, source, samples, method, tmp_path / 'part', 2, monitor, selected=selected, log=quiet)
    finally:
        monitor.stop()
    assert part.answers() == whole.answers() and len(whole.done) == len(samples)
    for row in read_lines(tmp_path / 'whole' / 'stages.jsonl'):
        n = [s['id'] for s in samples].index(row['id'])
        assert row['stages'][0]['before'] == 0 and row['stages'][0]['indices'] == selected[n].tolist()
        assert row['stages'][0]['camera_counts'] == SMALL_VIEWS and set(row['layer_counts']) == {10}
    assert accuracy(tmp_path / 'whole', samples)['missing'] == 0


# ------------------------------------------------------------------ script

def _bash():
    return shutil.which('bash') or pytest.skip('bash not available')


@pytest.fixture
def server(tmp_path):
    """Fake server tools. FAKE_GPUS: usable GPU ids (default "0 1"); FAKE_SAME=1: both ids are one card; FAKE_REPO=old: a clone
    without the configs; FAKE_FAIL=<config>: generating it fails. The first configs of the two GPUs wait for each other, so a
    script that runs them one after the other fails; the slower GPU checks that its downloads are still there at its end."""
    log, home, meet = tmp_path / 'calls.log', tmp_path / 'home', tmp_path / 'meet'
    _fake_bin(tmp_path / 'bin', log)
    fakes = {
        'python': '''gpu="${CUDA_VISIBLE_DEVICES:-none}"
line="gpu=$gpu python $*"
echo "${line//$'\\n'/ }" > "$LOG.$$"          # one file per call: the two GPUs log at the same time
if [ "$1" = "-c" ]; then
    case "$2" in
        *uuid*) case " ${FAKE_GPUS-0 1} " in *" $gpu "*) echo "noise"; if [ -n "${FAKE_SAME:-}" ]; then echo "UUID GPU-x"; else echo "UUID GPU-$gpu"; fi; echo "[HAMI-core Msg($$:1:limit.c:895)]: Exit cleanup complete for PID $$";; *) echo "no device" >&2; exit 1;; esac;;
        *method_config*) if [ "${FAKE_REPO:-}" = old ]; then echo "Unknown configuration" >&2; exit 1; fi;;
    esac
    exit 0
fi
if [ "$1" = "--version" ]; then exit 0; fi
cmd="$3"; out=""; cfg=""; cache=""; ckpt=""
while [ $# -gt 0 ]; do case "$1" in --out) out="$2";; --config) cfg="$2";; --cache-dir) cache="$2";; --checkpoint-dir) ckpt="$2";; esac; shift; done
if [ "$cmd" = select ]; then mkdir -p "$out"; echo x > "$out/$cfg.npz"; echo {} > "$out/${cfg}_stats.json"; fi
if [ "$cmd" = generate ]; then
    echo "answering $cfg"
    if [ "$cfg" = "${FAKE_FAIL:-}" ]; then touch "$MEET/$cfg"; echo "disk full" >&2; exit 1; fi
    touch "$MEET/$cfg"
    other=""; if [ "$cfg" = tfps_pre_76 ]; then other=prune2drive_109; elif [ "$cfg" = prune2drive_109 ]; then other=tfps_pre_76; fi
    if [ -n "$other" ]; then n=0; while [ ! -e "$MEET/$other" ]; do n=$((n+1)); if [ $n -gt 100 ]; then echo "never ran together" >&2; exit 1; fi; sleep 0.1; done; fi
    if [ "$cfg" = prune2drive_30 ]; then sleep 1; fi
    if [ ! -f "$cache/features.f16" ] || [ ! -d "$ckpt" ]; then echo "downloads are gone" >&2; exit 1; fi
fi''',
        'git': '''echo "git $*" >> "$LOG"; if [ "$1" = clone ]; then mkdir -p "${@: -1}/drivelmm_o1_select"; fi''',
        'nvidia-smi': '''echo "[HAMI-core Msg(51:1:libvgpu.c:879)]: Initializing....."
for g in ${FAKE_GPUS-0 1}; do echo "GPU $g: NVIDIA GeForce RTX 4090 (UUID: GPU-$g)"; done''',
        'unzip': '''echo "unzip $*" >> "$LOG"; d="${@: -1}"; mkdir -p "$d/c"; echo {} > "$d/c/manifest.json"; echo x > "$d/c/features.f16"''',
    }
    msys = lambda p: re.sub(r'^([A-Za-z]):', lambda m: '/' + m.group(1).lower(), p.as_posix())  # noqa: E731
    for name, body in fakes.items():
        (tmp_path / 'bin' / name).write_text('#!/usr/bin/env bash\nLOG="%s"\nMEET="%s"\n%s\n' % (log.as_posix(), msys(meet), body), encoding='utf-8', newline='\n')
        (tmp_path / 'bin' / name).chmod(0o755)
    home.mkdir()
    env = dict(os.environ, CONDA_BIN=msys(tmp_path / 'bin'), HOME=msys(home), CUDA_VISIBLE_DEVICES='0')      # the server presets 0, also for two GPUs
    for name in ('OUT_HOME', 'SEL_DIR', 'BATCH_SIZE', 'FAKE_GPUS', 'FAKE_SAME', 'FAKE_REPO', 'FAKE_FAIL'):
        env.pop(name, None)

    def go(**extra):
        log.write_text('')
        shutil.rmtree(meet, ignore_errors=True)
        meet.mkdir()
        result = subprocess.run([_bash(), str(SCRIPT)], env=dict(env, **extra), capture_output=True, text=True, encoding='utf-8', timeout=120)
        own = sorted(tmp_path.glob('calls.log.*'), key=lambda p: p.stat().st_mtime_ns)
        calls = log.read_text().splitlines() + [p.read_text().strip() for p in own]
        for path in own:
            path.unlink()
        return result, calls

    return go, home / 'my_drivelmmo1'


def steps(calls, gpu=None):
    """(command, config) of the package calls, of one GPU when given."""
    out = []
    for call in calls:
        match = re.match(r'gpu=(\S+) python -m \S+ (\S+) (.*)', call)
        if match and gpu in (None, match[1]):
            name = re.search(r'--config (\S+)', match[3]) or re.search(r'/([^/ ]+)\s*$', match[3])
            out.append((match[2], name[1]))
    return out


def both(name):
    return [('generate', name), ('acc', name)]


def test_script_is_valid_bash_with_unix_line_endings():
    assert subprocess.run([_bash(), '-n', str(SCRIPT)]).returncode == 0
    assert b'\r' not in SCRIPT.read_bytes()
    assert '--gpu-memory 26000 --gpus 2' in SCRIPT.read_text(encoding='utf-8')


def test_script_downloads_once_and_runs_the_two_gpus_together(server):
    go, home = server
    result, calls = go()                                             # exactly `submit script`: nothing in the environment
    assert result.returncode == 0, result.stdout + result.stderr
    assert steps(calls, '0') == [('select', PRE)] + both(PRE) + both(P95) and steps(calls, '1') == both(P90)
    assert [s for s in steps(calls) if s[0] == 'select'] == [('select', PRE)]
    curls = [c for c in calls if c.startswith('curl ')]
    assert len(curls) == 1 and curls[0].endswith('/datasets/download/huyhuy12334/cache-drivelmmo1-test')
    assert sum('download_full' in c for c in calls) == 1
    generated = [c for c in calls if 'drivelmm_o1_select generate' in c]
    assert all('--batch-size 8' in c and '--device cuda:0' in c and '--limit' not in c for c in generated)
    assert [('--selection ' in c) for c in generated] == [PRE in c for c in generated]
    out = home / 'outputs_quality'
    assert (out / PRE / f'{PRE}.npz').exists() and (out / PRE / f'{PRE}_stats.json').exists()
    first, second = ((out / f'log_p2d_gpu{g}.txt').read_text() for g in (0, 1))
    assert f'answering {PRE}' in first and f'answering {P95}' in first and f'answering {P90}' in second and P90 not in first
    assert f'[gpu0] answering {PRE}' in result.stdout and f'[gpu1] answering {P90}' in result.stdout and 'Done!' in result.stdout
    work = re.search(r'/tmp/uet_drivelmmo1_\w+', ' '.join(calls)).group(0)
    assert subprocess.run([_bash(), '-c', f'test -e {work}']).returncode == 1        # removed at the end
    result, calls = go()                                             # resubmit: the selection exists
    assert result.returncode == 0 and 'select' not in [s[0] for s in steps(calls)]


@pytest.mark.parametrize('broken', [PRE, P95, P90])
def test_a_failing_config_does_not_stop_the_others_and_is_reported(server, broken):
    go, _ = server
    result, calls = go(FAKE_FAIL=broken)
    assert result.returncode == 1 and 'Done!' not in result.stdout, result.stdout + result.stderr
    assert re.search(r'FAILED: *(\S+)', result.stderr)[1] == broken
    assert sorted(s[1] for s in steps(calls) if s[0] == 'generate') == sorted([PRE, P95, P90])
    assert sorted(s[1] for s in steps(calls) if s[0] == 'acc') == sorted({PRE, P95, P90} - {broken})


@pytest.mark.parametrize('extra,message', [(dict(FAKE_GPUS='0'), '--gpus 2'), (dict(FAKE_GPUS=''), '--gpus 2'),
                                           (dict(FAKE_SAME='1'), '--gpus 2'), (dict(FAKE_REPO='old'), 'pushed')])
def test_script_stops_before_any_download(server, extra, message):
    go, _ = server
    result, calls = go(**extra)
    assert result.returncode == 2 and message in result.stderr, result.stdout + result.stderr
    assert not [c for c in calls if c.startswith('curl ') or 'download_full' in c] and steps(calls) == []


def test_script_uses_the_gpu_ids_the_server_gives(server):
    go, _ = server
    result, calls = go(CUDA_VISIBLE_DEVICES='2,5', FAKE_GPUS='2 5')
    assert result.returncode == 0, result.stdout + result.stderr
    assert [s for s in steps(calls, '2') if s[0] != 'select'] == both(PRE) + both(P95) and steps(calls, '5') == both(P90)
