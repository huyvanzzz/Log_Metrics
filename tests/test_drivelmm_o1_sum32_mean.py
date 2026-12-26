"""Sum32 on the attention averaged over the question and its options (sum32_mean_qa_76) and its RTX 4090 script. CPU only."""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest

from tests.conftest import ROOT
from tests.test_drivelmm_o1_efficiency import _fake_bin
from tests.test_drivelmm_o1_select import random_attention

SCRIPT = ROOT / 'scripts' / 'rtx_4090' / 'submit_sum32_mean.sh'
NAME = 'sum32_mean_qa_76'
Q = 'sum32_mean_q_76'


def test_the_new_config_and_the_others_unchanged():
    from drivelmm_o1_select import config
    assert config.method_config(NAME) == dict(name=NAME, family='scores', score='sum32', keep=76, before=0, query='mean_qa')
    assert config.method_config(Q) == dict(name=Q, family='scores', score='sum32', keep=76, before=0, query='mean_q')
    # run.json of the finished runs stores these dicts: a new key would make them "a different run"
    assert config.method_config('sum32_76') == dict(name='sum32_76', family='scores', score='sum32', keep=76, before=0)
    assert config.method_config('qcts_76') == dict(name='qcts_76', family='scores', score='qcts', keep=76, before=0)
    assert config.method_config('qcts_mean_qa_76') == dict(name='qcts_mean_qa_76', family='scores', score='qcts', keep=76, before=0, query='mean_qa')


def test_select_sums_the_question_mean_over_the_layers_without_a_reference(tmp_path):
    from drivelmm_o1.runner import ids_digest
    from drivelmm_o1_select import config, runner
    samples = [dict(id=f'q{i}', frame='scene_frame0') for i in range(5)]
    attn = tmp_path / 'attn'
    attn.mkdir()
    a = random_attention(n=5, layers=3, visual=24, seed=1)
    np.save(attn / 'attn_mean_qa.npy', a)
    np.save(attn / 'attn_last.npy', random_attention(n=5, layers=3, visual=24, seed=2))    # must not be read
    meta = attn / 'run.json'
    meta.write_text(json.dumps(dict(ids_sha256=ids_digest([s['id'] for s in samples]))))
    method = dict(config.method_config(NAME), keep=6)
    out = runner.select(method, samples, attn, tmp_path / 'sel', layers=3, visual=24)
    for n in range(5):
        total = a[n].astype(np.float64).sum(0)
        assert out[n].tolist() == sorted(np.argsort(-total, kind='stable')[:6].tolist())
    stats = json.loads((tmp_path / 'sel' / f'{NAME}_stats.json').read_text())
    assert stats['config'] == method and stats['rows'] == 5
    meta.write_text(json.dumps(dict(ids_sha256=ids_digest(['other']))))
    with pytest.raises(ValueError, match='another question set'):
        runner.select(method, samples, attn, tmp_path / 'sel2', layers=3, visual=24)


# ------------------------------------------------------------------ script


def _bash():
    return shutil.which('bash') or pytest.skip('bash not available')


@pytest.fixture
def server(tmp_path):
    """Fake server tools. FAKE_FILES: what the attention dataset holds. FAKE_REPO=old: a clone without the new config."""
    log, home = tmp_path / 'calls.log', tmp_path / 'home'
    _fake_bin(tmp_path / 'bin', log)
    fakes = {
        'python': '''echo "python $*" >> "$LOG"
if [ "$1" = "-c" ] || [ "$1" = "--version" ]; then exit 0; fi
cmd="$3"; out=""; cfg=""; attn=""
while [ $# -gt 0 ]; do case "$1" in --out) out="$2";; --config) cfg="$2";; --attn) attn="$2";; esac; shift; done
if [ "$cmd" = select ]; then
    kind="${cfg#sum32_}"; kind="${kind%_76}"
    if [ ! -f "$attn/attn_$kind.npy" ] || [ ! -f "$attn/run.json" ]; then echo "no attention at $attn" >&2; exit 1; fi
    mkdir -p "$out"; echo x > "$out/$cfg.npz"; echo {} > "$out/${cfg}_stats.json"
fi''',
        'git': '''echo "git $*" >> "$LOG"
if [ "$1" = clone ]; then
    d="${@: -1}"; mkdir -p "$d/drivelmm_o1_select"
    if [ "${FAKE_REPO:-}" = old ]; then echo "sum32_76" > "$d/drivelmm_o1_select/config.py"; else echo "sum32_mean_qa_76 sum32_mean_q_76" > "$d/drivelmm_o1_select/config.py"; fi
fi''',
        'unzip': '''echo "unzip $*" >> "$LOG"
d="${@: -1}"
case "$d" in
    */attn) mkdir -p "$d/upload"; for f in ${FAKE_FILES-attn_mean_qa.npy attn_mean_q.npy run.json}; do echo x > "$d/upload/$f"; done ;;
    *) mkdir -p "$d/c"; echo {} > "$d/c/manifest.json"; echo x > "$d/c/features.f16" ;;
esac''',
    }
    for name, body in fakes.items():
        (tmp_path / 'bin' / name).write_text('#!/usr/bin/env bash\nLOG="%s"\n%s\n' % (log.as_posix(), body), encoding='utf-8', newline='\n')
        (tmp_path / 'bin' / name).chmod(0o755)
    home.mkdir()
    msys = lambda p: re.sub(r'^([A-Za-z]):', lambda m: '/' + m.group(1).lower(), p.as_posix())  # noqa: E731
    env = dict(os.environ, CONDA_BIN=msys(tmp_path / 'bin'), HOME=msys(home))
    for name in ('CONFIGS', 'LIMIT', 'OUT_HOME', 'SEL_DIR', 'ATTN_DATASET', 'FAKE_FILES', 'FAKE_REPO'):
        env.pop(name, None)

    def go(**extra):
        log.write_text('')
        result = subprocess.run([_bash(), str(SCRIPT)], env=dict(env, **extra), capture_output=True, text=True, encoding='utf-8')
        return result, log.read_text().splitlines()

    return go, home / 'my_drivelmmo1'


def modules(calls):
    return [c.split()[3] for c in calls if c.startswith('python -m')]


def test_script_is_valid_bash_with_unix_line_endings():
    assert subprocess.run([_bash(), '-n', str(SCRIPT)]).returncode == 0
    assert b'\r' not in SCRIPT.read_bytes()


def gens(calls):
    return [c for c in calls if 'drivelmm_o1_select generate' in c]


def test_script_runs_both_configs_with_no_variables_and_reuses_the_open_answers(server):
    go, home = server
    result, calls = go()                                             # exactly `submit script`: nothing in the environment
    assert result.returncode == 0, result.stdout + result.stderr
    assert modules(calls) == ['select', 'select', 'generate', 'acc', 'generate', 'acc']
    curls = [c for c in calls if c.startswith('curl ')]
    assert len(curls) == 2 and curls[0].endswith('/datasets/download/huynguyn12123/attn-mean-2b')
    assert curls[1].endswith('/datasets/download/huyhuy12334/cache-drivelmmo1-test')
    last_select = max(i for i, c in enumerate(calls) if 'drivelmm_o1_select select' in c)
    assert last_select < next(i for i, c in enumerate(calls) if 'download_full' in c)
    qa, q = gens(calls)
    assert f'--config {NAME}' in qa and '--batch-size 8' in qa and '--reuse-open' not in qa and '--limit' not in qa
    assert f'--config {Q}' in q                                      # no acc.json in the fake qa folder yet
    for name in (NAME, Q):
        assert (home / 'outputs_quality' / name / f'{name}.npz').exists()
    assert (home / 'outputs_quality' / 'run_info_sum32_mean.txt').exists()
    (home / 'outputs_quality' / NAME / 'acc.json').write_text('{}')   # what `acc` leaves after a full run
    result, calls = go()                                             # resubmit: selections exist, attention not downloaded
    assert result.returncode == 0, result.stdout + result.stderr
    assert modules(calls) == ['generate', 'acc', 'generate', 'acc'] and len([c for c in calls if c.startswith('curl ')]) == 1
    qa, q = gens(calls)
    assert '--reuse-open' not in qa
    assert q.rstrip().endswith(f'--reuse-open {q.split("--out ")[1].split()[0]}/{NAME}'), q
    result, calls = go(LIMIT='10')
    joined = ' '.join(gens(calls))
    assert 'outputs_quality_smoke10' in joined and '--limit 10' in joined and '--reuse-open' not in joined


def test_script_can_run_one_config(server):
    go, _ = server
    result, calls = go(CONFIGS=Q, FAKE_FILES='attn_mean_q.npy run.json')
    assert result.returncode == 0, result.stdout + result.stderr
    assert modules(calls) == ['select', 'generate', 'acc'] and f'--config {Q}' in gens(calls)[0]


def test_script_stops_when_the_dataset_lacks_a_file(server):
    go, _ = server
    result, calls = go(FAKE_FILES='attn_mean_qa.npy run.json')
    assert result.returncode == 2 and 'attn_mean_q.npy' in result.stderr, result.stdout + result.stderr
    assert modules(calls) == [] and not [c for c in calls if 'download_full' in c]


def test_script_stops_when_the_branch_was_not_pushed(server):
    go, _ = server
    result, calls = go(FAKE_REPO='old')
    assert result.returncode == 2 and 'pushed' in result.stderr
    assert not [c for c in calls if c.startswith('curl ')]


def test_script_refuses_another_config(server):
    go, _ = server
    result, calls = go(CONFIGS='sum32_76')
    assert result.returncode == 2 and 'unknown config' in result.stderr and not calls
