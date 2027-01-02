"""The agile_* configs: token selection, generation on the tiny model and the RTX 4090 script. CPU only."""
import json
import os
import re
import subprocess

import numpy as np
import pytest

from tests.conftest import ROOT
from tests.test_drivelmm_o1_diversity import _bash, exported, feature_store, first, modules      # noqa: F401 (exported: a fixture)
from tests.test_drivelmm_o1_efficiency import _fake_bin
from tests.test_drivelmm_o1_prune import quiet, read_lines, run_setup
from tests.test_drivelmm_o1_select import random_attention

SCRIPT = ROOT / 'scripts' / 'rtx_4090' / 'submit_agile.sh'
VARIANT = dict(agile_76='same', agile_exph_76='exp_entropy', agile_stretch_76='erank_stretch', agile_erank_76='erank')      # in the order of the job
NAMES = list(VARIANT)


def small(name):
    from drivelmm_o1_select import config
    return dict(config.method_config(name), keep=10, slope=0.1, cap=0.9)          # 24 tokens: a strong threshold, so that the rule acts


def test_configs():
    from drivelmm_o1_select import config
    for name, variant in VARIANT.items():
        assert config.method_config(name) == dict(name=name, family='scores', score='qcts', keep=76, before=0, query='mean_q',
                                                  variant=variant, slope=0.01, cap=0.55)


def test_effective_rank_centres_every_camera_on_its_own_mean():
    from drivelmm_o1_select import agile
    x = np.random.default_rng(0).normal(size=(24, 40)) + np.repeat(np.arange(6) * 3.0, 4)[:, None]
    centred = np.concatenate([part - part.mean(0) for part in np.split(x, 6)])
    s = np.linalg.svd(centred, compute_uv=False)
    p = s / s.sum()
    assert agile.effective_rank(x, views=6) == pytest.approx(np.exp(-(p * np.log(p + 1e-12)).sum()), rel=1e-4)
    assert agile.effective_rank(x) == agile.effective_rank(x, views=1) != agile.effective_rank(x, views=6)
    with pytest.raises(ValueError, match='images'):
        agile.effective_rank(x, views=5)


def test_entropy():
    from drivelmm_o1_select import agile
    assert agile.entropy([[2, 2, 2, 2], [0, 5, 0, 0], [1, 1, 0, 0]]) == pytest.approx([np.log(4), 0, np.log(2)])


@pytest.mark.parametrize('name', NAMES)
def test_select(exported, tmp_path, name):                                                       # noqa: F811
    from drivelmm_o1_select import agile, runner, scores
    samples, attn, store = exported
    method = small(name)
    out = runner.select(method, samples, attn, tmp_path / 'sel', reference_dir=attn, layers=3, visual=24, features=store)
    layer, values, _ = scores.qcts(np.load(attn / 'attn_mean_q.npy'), np.load(attn / 'ref_attention_mean.npy'), [0, 1, 0, 1, 0, 1])
    erank = np.array([agile.effective_rank(store.get(frame), views=6) for frame in ('f0', 'f1')])
    p = values.astype(np.float64) / values.astype(np.float64).sum(1, keepdims=True)
    exp_h = np.exp(-(p * np.log(p)).sum(1))
    slot = np.array([0, 1, 0, 1, 0, 1])
    factor = dict(same=np.ones(6), exp_entropy=exp_h / exp_h.mean(), erank=(erank / erank.mean())[slot],
                  erank_stretch=(1 + 0.2 * (erank - erank.mean()) / erank.std())[slot])[VARIANT[name]]
    found = []
    for n, s in enumerate(samples):
        ids, count = agile.select(np.argsort(-values[n], kind='stable'), agile.distances(store.get(s['frame'])), 10, 0.1, 0.9, factor[n])
        assert out[n].tolist() == sorted(ids.tolist()) and len(set(out[n].tolist())) == 10
        found.append(count)
    top = scores.top_k(values, 10)
    assert (out != top).any()
    np.testing.assert_array_equal(out, runner.load_selection(tmp_path / 'sel', method, samples))
    with np.load(tmp_path / 'sel' / f'{name}.npz') as data:
        assert data['factor'] == pytest.approx(factor) and data['found'].tolist() == found and data['layer'].tolist() == layer.tolist()
        assert ('erank' in data) == ('erank' in VARIANT[name])
    stats = json.loads((tmp_path / 'sel' / f'{name}_stats.json').read_text())
    assert stats['config'] == method and stats['filled_share'] == np.mean(np.array(found) < 10)
    assert stats['mean_overlap_with_top_k'] == np.mean([len(set(a) & set(b)) for a, b in zip(out.tolist(), top.tolist())])


def test_select_needs_the_features_and_the_right_cache(exported, tmp_path):                      # noqa: F811
    from drivelmm_o1_select import runner
    samples, attn, store = exported
    with pytest.raises(ValueError, match='cache-dir'):
        runner.select(small('agile_76'), samples, attn, tmp_path / 'sel', reference_dir=attn, layers=3, visual=24)
    with pytest.raises(ValueError, match='visual tokens'):
        runner._without_near_duplicates(small('agile_76'), samples, store, np.ones((6, 48)), 48)


def test_the_select_command_opens_the_cache(exported, tmp_path, monkeypatch):                    # noqa: F811
    import drivelmm_o1.data
    from drivelmm_o1_select import __main__ as cli
    from drivelmm_o1_select import runner
    samples, attn, store = exported
    seen = []
    monkeypatch.setattr(drivelmm_o1.data, 'load_samples', lambda: samples)
    monkeypatch.setattr(runner, 'select', lambda method, *a, **k: (seen.append((a, k)), np.zeros((6, 76)))[1])
    cli.main(['select', '--config', 'agile_erank_76', '--cache-dir', str(store.directory), '--attn', str(attn), '--out', str(tmp_path / 's')])
    assert seen[0][0][1] == str(attn) and seen[0][1]['reference_dir'] == str(attn) and seen[0][1]['features'].get('f0').shape == (24, 32)
    with pytest.raises(SystemExit, match='cache-dir'):
        cli.main(['select', '--config', 'agile_76', '--attn', str(attn), '--out', str(tmp_path / 's')])


def test_selected_tokens_reach_the_model_and_a_stopped_run_continues(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1.runner import ids_digest
    from drivelmm_o1_prune.acc import accuracy
    from drivelmm_o1_select import runner
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    frames = sorted({s['frame'] for s in samples})
    attn = tmp_path / 'attn'
    attn.mkdir()
    np.save(attn / 'attn_mean_q.npy', random_attention(n=len(samples), layers=3, seed=1))
    np.save(attn / 'ref_attention_mean.npy', random_attention(n=len(frames), layers=3, seed=2))
    (attn / 'ref_meta_mean.json').write_text(json.dumps(dict(question='ref?', frames=frames)))
    (attn / 'run.json').write_text(json.dumps(dict(ids_sha256=ids_digest([s['id'] for s in samples]))))
    method = small('agile_exph_76')
    runner.select(method, samples, attn, tmp_path / 'sel', reference_dir=attn, layers=3, visual=24, features=feature_store(tmp_path / 'features', frames))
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
    kept = {r['id']: r['stages'][0]['indices'] for r in read_lines(tmp_path / 'whole' / 'stages.jsonl')}
    assert kept == {s['id']: selected[n].tolist() for n, s in enumerate(samples)}
    assert json.loads((tmp_path / 'whole' / 'run.json').read_text())['config'] == method
    assert accuracy(tmp_path / 'whole', samples)['missing'] == 0


# ------------------------------------------------------------------ script

@pytest.fixture
def server(tmp_path):
    """Fake server tools. FAKE_FILES: what the attention dataset holds. FAKE_REPO=old: no agile configs. FAKE_FAIL=<config>: generating fails."""
    log, home = tmp_path / 'calls.log', tmp_path / 'home'
    _fake_bin(tmp_path / 'bin', log)
    fakes = {
        'python': '''echo "python $*" >> "$LOG"
if [ "$1" = "-c" ]; then case "$2" in *method_config*) [ "${FAKE_REPO:-}" != old ]; exit $?;; esac; exit 0; fi
if [ "$1" = "--version" ]; then exit 0; fi
cmd="$3"; out=""; cfg=""; attn=""; cache=""; run=""
while [ $# -gt 0 ]; do case "$1" in --out) out="$2";; --config) cfg="$2";; --attn) attn="$2";; --cache-dir) cache="$2";; --run-dir) run="$2";; esac; shift; done
if [ "$cmd" = generate ] && [ "$cfg" = "${FAKE_FAIL:-}" ]; then echo "disk full" >&2; exit 1; fi
if [ "$cmd" = acc ]; then echo '{"complete": true}' > "$run/acc.json"; fi
if [ "$cmd" = select ]; then
    if [ ! -f "$cache/features.f16" ] || [ ! -f "$attn/attn_mean_q.npy" ]; then echo "missing input" >&2; exit 1; fi
    mkdir -p "$out"; echo x > "$out/$cfg.npz"; echo {} > "$out/${cfg}_stats.json"
fi''',
        'git': '''echo "git $*" >> "$LOG"
if [ "$1" = clone ]; then mkdir -p "${@: -1}"; fi''',
        'unzip': '''echo "unzip $*" >> "$LOG"
d="${@: -1}"
case "$d" in
    */attn) mkdir -p "$d/upload"; for f in ${FAKE_FILES-attn_mean_q.npy ref_attention_mean.npy ref_meta_mean.json run.json}; do echo x > "$d/upload/$f"; done ;;
    *) mkdir -p "$d/c"; echo {} > "$d/c/manifest.json"; echo x > "$d/c/features.f16" ;;
esac''',
        'rm': '''echo "rm $*" >> "$LOG"; exec /bin/rm "$@"''',
    }
    for name, body in fakes.items():
        (tmp_path / 'bin' / name).write_text('#!/usr/bin/env bash\nLOG="%s"\n%s\n' % (log.as_posix(), body), encoding='utf-8', newline='\n')
        (tmp_path / 'bin' / name).chmod(0o755)
    home.mkdir()
    msys = lambda p: re.sub(r'^([A-Za-z]):', lambda m: '/' + m.group(1).lower(), p.as_posix())  # noqa: E731
    env = dict(os.environ, CONDA_BIN=msys(tmp_path / 'bin'), HOME=msys(home))
    for name in ('OUT_HOME', 'SEL_DIR', 'ATTN_DATASET', 'CACHE_DATASET', 'BATCH_SIZE', 'FAKE_FILES', 'FAKE_REPO', 'FAKE_FAIL'):
        env.pop(name, None)

    def go(**extra):
        log.write_text('')
        result = subprocess.run([_bash(), str(SCRIPT)], env=dict(env, **extra), capture_output=True, text=True, encoding='utf-8')
        return result, log.read_text().splitlines()

    return go, home / 'my_drivelmmo1'


def generated(calls):
    return [c.split('--config ')[1].split()[0] for c in calls if 'drivelmm_o1_select generate' in c]


def curls(calls):
    return [c for c in calls if c.startswith('curl ')]


def test_script_is_valid_bash_with_unix_line_endings():
    assert subprocess.run([_bash(), '-n', str(SCRIPT)]).returncode == 0
    assert b'\r' not in SCRIPT.read_bytes()


def test_script_runs_everything_once_and_skips_finished_configs(server):
    go, home = server
    result, calls = go()
    assert result.returncode == 0, result.stdout + result.stderr
    assert modules(calls) == ['select'] * 4 + ['generate', 'acc'] * 4 and generated(calls) == NAMES
    assert all('--batch-size 8' in c and '--limit' not in c for c in calls if 'drivelmm_o1_select generate' in c)
    assert [c.rsplit('/download/')[1] for c in curls(calls)] == ['huynguyn12123/attn-mean-2b', 'huyhuy12334/cache-drivelmmo1-test']
    removed = next(i for i, c in enumerate(calls) if c.startswith('rm ') and c.rstrip().endswith('/data/attn'))
    assert max(i for i, c in enumerate(calls) if 'drivelmm_o1_select select' in c) < removed < first(calls, 'download_full')
    for name in NAMES:
        assert (home / 'outputs_quality' / name / f'{name}.npz').exists()
    result, calls = go()
    assert result.returncode == 0 and 'Nothing left' in result.stdout and modules(calls) == [] and curls(calls) == []


def test_script_stops_at_an_error_and_continues_when_resubmitted(server):
    go, _ = server
    result, calls = go(FAKE_FAIL='agile_stretch_76')
    assert result.returncode != 0 and 'disk full' in result.stderr and 'Done!' not in result.stdout and generated(calls) == NAMES[:3]
    result, calls = go()
    assert result.returncode == 0, result.stdout + result.stderr
    assert modules(calls) == ['generate', 'acc'] * 2 and generated(calls) == NAMES[2:] and len(curls(calls)) == 1


@pytest.mark.parametrize('missing', ['attn_mean_q.npy', 'ref_attention_mean.npy', 'ref_meta_mean.json', 'run.json'])
def test_script_stops_before_the_cache_when_the_dataset_lacks_a_file(server, missing):
    go, _ = server
    files = ' '.join(f for f in ('attn_mean_q.npy', 'ref_attention_mean.npy', 'ref_meta_mean.json', 'run.json') if f != missing)
    result, calls = go(FAKE_FILES=files)
    assert result.returncode == 2 and 'next to run.json' in result.stderr and modules(calls) == [] and len(curls(calls)) == 1


def test_script_stops_when_the_branch_was_not_pushed(server):
    go, _ = server
    result, calls = go(FAKE_REPO='old')
    assert result.returncode == 2 and 'pushed' in result.stderr and curls(calls) == []
