"""prune2drive_76_pre: the 76 tokens the finished prune2drive_76 run kept after layer 0, cut before the LLM instead. CPU only, tiny model."""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

from tests.conftest import ROOT
from tests.test_drivelmm_o1_efficiency import _fake_bin
from tests.test_drivelmm_o1_prune import quiet, read_lines, run_setup

SCRIPT = ROOT / 'scripts' / 'rtx_4090' / 'submit_p2d_76_pre.sh'
NAME, SOURCE = 'prune2drive_76_pre', 'prune2drive_76'
SMALL_VIEWS = [2, 3, 2, 1, 1, 1]


def test_the_config_and_its_source():
    from drivelmm_o1_select import config
    assert config.method_config(NAME) == dict(name=NAME, family='scores', score='replay', keep=76, before=0, source=SOURCE)
    assert config.method_config(SOURCE) == dict(name=SOURCE, family='tfps', keep=76, before=1, views=[8, 29, 13, 8, 13, 5],
                                                ratios=[0.06, 0.22, 0.10, 0.06, 0.10, 0.04], seed=0)
    assert len({c['name'] for c in config.ALL_CONFIGS}) == len(config.ALL_CONFIGS)


# ------------------------------------------------------------------ the tokens of a finished run

SAMPLES = [dict(id=f'q{i}', frame=f'f{i}') for i in range(3)]
KEPT = [[0, 5, 23], [1, 2, 3], [4, 9, 20]]


def small():
    from drivelmm_o1_select import config
    return dict(config.method_config(NAME), keep=3)


def finished(path, *, source=None, rows=None):
    path.mkdir()
    source = dict(dict(name=SOURCE, keep=3, before=1), **(source or {}))
    (path / 'run.json').write_text(json.dumps(dict(config=source)))
    rows = [2, 0, 1] if rows is None else rows                       # a run answers the long prompts first
    lines = [r if isinstance(r, dict) else dict(id=f'q{r}', stages=[dict(before=1, indices=KEPT[r])]) for r in rows]
    (path / 'stages.jsonl').write_text('\n'.join(map(json.dumps, lines)) + '\n')
    return path


def test_replay_takes_the_tokens_by_question(tmp_path):
    from drivelmm_o1_select import runner
    out = runner.replay(small(), SAMPLES, finished(tmp_path / 'run'), tmp_path / 'sel', visual=24)
    assert out.tolist() == KEPT and out.dtype == np.uint16
    np.testing.assert_array_equal(runner.load_selection(tmp_path / 'sel', small(), SAMPLES), KEPT)


def row(indices, before=1, number=1):
    return dict(id=f'q{number}', stages=[dict(before=before, indices=indices)])


@pytest.mark.parametrize('change,message', [
    (dict(source=dict(name='prune2drive_153')), 'prune2drive_153'),
    (dict(source=dict(keep=4)), 'keeps'),
    (dict(rows=[0, 2]), 'questions'),
    (dict(rows=[0, 1, 2, row([1, 2, 3], number=7)]), 'questions'),
    (dict(rows=[0, 2, row([1, 2])]), 'q1'),
    (dict(rows=[0, 2, row([1, 2, 2])]), 'q1'),
    (dict(rows=[0, 2, row([1, 2, 24])]), 'q1'),
    (dict(rows=[0, 2, row([-1, 2, 3])]), 'q1'),
])
def test_replay_refuses_another_or_a_damaged_run(tmp_path, change, message):
    from drivelmm_o1_select import runner
    with pytest.raises(ValueError, match=message):
        runner.replay(small(), SAMPLES, finished(tmp_path / 'run', **change), tmp_path / 'sel', visual=24)
    assert not (tmp_path / 'sel').exists()


def test_the_select_command(tmp_path, monkeypatch):
    import drivelmm_o1.data
    from drivelmm_o1_select import __main__ as cli
    from drivelmm_o1_select import runner
    seen = []
    monkeypatch.setattr(drivelmm_o1.data, 'load_samples', lambda: SAMPLES)
    monkeypatch.setattr(runner, 'replay', lambda method, samples, run_dir, out: (seen.append((method['name'], str(run_dir), str(out))), np.zeros((3, 76)))[1])
    cli.main(['select', '--config', NAME, '--from-run', 'RUN', '--out', 'SEL'])
    assert seen == [(NAME, 'RUN', 'SEL')]
    with pytest.raises(SystemExit, match='from-run'):
        cli.main(['select', '--config', NAME, '--out', 'SEL'])
    with pytest.raises(SystemExit, match='from-run'):
        cli.main(['select', '--config', 'tfps_pre_76', '--from-run', 'RUN', '--out', 'SEL'])


def test_the_shipped_file_fits_the_split():
    from drivelmm_o1.data import load_samples
    from drivelmm_o1_select import config, runner
    method = config.method_config(NAME)
    kept = runner.load_selection(ROOT / 'drivelmm_o1_select' / 'data', method, load_samples())
    assert kept.shape == (4634, 76) and kept.max() < 1536 and (np.diff(kept.astype(int), axis=1) > 0).all()
    per_camera = np.stack([(kept // 256 == v).sum(1) for v in range(6)], 1)
    assert (per_camera == [8, 29, 13, 8, 13, 5]).all()


# ------------------------------------------------------------------ Prune2Drive -> replay -> generate -> acc

def test_same_tokens_as_the_source_run_but_cut_before_the_llm(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1_prune.acc import accuracy
    from drivelmm_o1_select import config, runner
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    after = dict(config.method_config(SOURCE), keep=10, views=SMALL_VIEWS)
    method = dict(config.method_config(NAME), keep=10)
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        runner.run(engine, source, samples, after, tmp_path / 'after', 2, monitor, log=quiet)
        runner.replay(method, samples, tmp_path / 'after', tmp_path / 'sel', visual=24)
        selected = runner.load_selection(tmp_path / 'sel', method, samples)
        whole = runner.run(engine, source, samples, method, tmp_path / 'whole', 2, monitor, selected=selected, log=quiet)
        part = runner.run(engine, source, samples, method, tmp_path / 'part', 2, monitor, selected=selected, log=quiet, max_batches=1)
        assert 0 < len(part.done) < len(samples)
        part = runner.run(engine, source, samples, method, tmp_path / 'part', 2, monitor, selected=selected, log=quiet)
    finally:
        monitor.stop()
    assert part.answers() == whole.answers() and len(whole.done) == len(samples)
    a, b = ({r['id']: r for r in read_lines(tmp_path / d / 'stages.jsonl')} for d in ('after', 'whole'))
    assert set(a) == set(b) == {s['id'] for s in samples}
    for i in a:
        assert a[i]['stages'][0]['indices'] == b[i]['stages'][0]['indices']
        assert (a[i]['stages'][0]['before'], b[i]['stages'][0]['before']) == (1, 0)
        assert a[i]['layer_counts'] == [24, 10, 10] and b[i]['layer_counts'] == [10, 10, 10]
    assert accuracy(tmp_path / 'whole', samples)['missing'] == 0


# ------------------------------------------------------------------ script

def _bash():
    return shutil.which('bash') or pytest.skip('bash not available')


@pytest.fixture
def server(tmp_path):
    """Fake server tools. FAKE_REPO: `old` = clone without the config, `nofile` = clone without the token file; FAKE_FAIL=1: generate fails."""
    log, home = tmp_path / 'calls.log', tmp_path / 'home'
    _fake_bin(tmp_path / 'bin', log)
    fakes = {
        'python': '''line="python $*"; echo "${line//$'\\n'/ }" >> "$LOG"
if [ "$1" = "-c" ]; then
    case "$2" in *method_config*) if [ "${FAKE_REPO:-}" = old ]; then exit 1; fi;; esac
    exit 0
fi
if [ "$3" = generate ]; then
    if [ -n "${FAKE_FAIL:-}" ]; then echo "disk full" >&2; exit 1; fi
    while [ $# -gt 0 ]; do case "$1" in --selection) test -f "$2/prune2drive_76_pre.npz" || exit 1;; --cache-dir) test -f "$2/features.f16" || exit 1;; esac; shift; done
fi''',
        'git': '''echo "git $*" >> "$LOG"
if [ "$1" = clone ]; then
    d="${@: -1}/drivelmm_o1_select/data"; mkdir -p "$d"
    if [ "${FAKE_REPO:-}" != nofile ]; then echo x > "$d/prune2drive_76_pre.npz"; echo {} > "$d/prune2drive_76_pre_stats.json"; fi
fi''',
        'unzip': '''echo "unzip $*" >> "$LOG"; d="${@: -1}"; mkdir -p "$d/c"; echo {} > "$d/c/manifest.json"; echo x > "$d/c/features.f16"''',
    }
    msys = lambda p: re.sub(r'^([A-Za-z]):', lambda m: '/' + m.group(1).lower(), p.as_posix())  # noqa: E731
    for name, body in fakes.items():
        (tmp_path / 'bin' / name).write_text('#!/usr/bin/env bash\nLOG="%s"\n%s\n' % (log.as_posix(), body), encoding='utf-8', newline='\n')
        (tmp_path / 'bin' / name).chmod(0o755)
    home.mkdir()
    env = dict(os.environ, CONDA_BIN=msys(tmp_path / 'bin'), HOME=msys(home))
    for name in ('OUT_HOME', 'BATCH_SIZE', 'REPO_URL', 'REPO_BRANCH', 'CACHE_DATASET', 'CUDA_VISIBLE_DEVICES'):
        env.pop(name, None)

    def go(**extra):
        log.write_text('')
        result = subprocess.run([_bash(), str(SCRIPT)], env=dict(env, **extra), capture_output=True, text=True, encoding='utf-8', timeout=60)
        return result, log.read_text().splitlines()

    return go, home / 'my_drivelmmo1' / 'outputs_quality' / NAME


def downloads(calls):
    return [c for c in calls if c.startswith('curl ') or 'download_full' in c]


def steps(calls):
    return [c.split()[3] for c in calls if c.startswith('python -m ')]


def test_script_is_valid_bash_with_unix_line_endings():
    assert subprocess.run([_bash(), '-n', str(SCRIPT)]).returncode == 0
    assert b'\r' not in SCRIPT.read_bytes()
    assert '--gpu-memory 26000' in SCRIPT.read_text(encoding='utf-8')


def test_script_generates_with_the_shipped_tokens(server):
    go, out = server
    result, calls = go()
    assert result.returncode == 0 and 'Done!' in result.stdout, result.stdout + result.stderr
    assert steps(calls) == ['generate', 'acc'] and len(downloads(calls)) == 2
    generate = next(c for c in calls if ' generate ' in c)
    assert f'--config {NAME} ' in generate and '--batch-size 8' in generate and '--limit' not in generate
    assert re.search(r'--selection \S*/repo/drivelmm_o1_select/data', generate)
    assert next(c for c in calls if ' acc ' in c).endswith('/outputs_quality/' + NAME)
    assert (out / f'{NAME}.npz').exists() and (out / f'{NAME}_stats.json').exists()
    work = re.search(r'/tmp/uet_drivelmmo1_\w+', ' '.join(calls)).group(0)
    assert subprocess.run([_bash(), '-c', f'test -e {work}']).returncode == 1        # removed at the end


@pytest.mark.parametrize('repo', ['old', 'nofile'])
def test_script_stops_before_any_download_when_not_pushed(server, repo):
    go, _ = server
    result, calls = go(FAKE_REPO=repo)
    assert result.returncode == 2 and 'pushed' in result.stderr, result.stdout + result.stderr
    assert downloads(calls) == [] and steps(calls) == []


def test_script_skips_a_finished_run_and_reports_a_failure(server):
    go, out = server
    result, calls = go(FAKE_FAIL='1')
    assert result.returncode != 0 and 'disk full' in result.stderr and 'Done!' not in result.stdout and steps(calls) == ['generate']
    (out / 'acc.json').write_text(json.dumps(dict(complete=False), indent=2))
    assert steps(go()[1]) == ['generate', 'acc']
    (out / 'acc.json').write_text(json.dumps(dict(complete=True), indent=2))
    result, calls = go()
    assert result.returncode == 0 and calls == []
