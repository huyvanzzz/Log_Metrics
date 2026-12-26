"""Target + diverse tokens (qcts_mean_q_57_div19, div_76, div_raw_76) and their RTX 4090 script. CPU only, tiny model."""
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
from tests.test_drivelmm_o1_select import random_attention

SCRIPT = ROOT / 'scripts' / 'rtx_4090' / 'submit_diversity.sh'
MIX, UNIT, RAW = 'qcts_mean_q_57_div19', 'div_76', 'div_raw_76'


# ------------------------------------------------------------------ config

def test_the_three_configs_and_the_old_ones_unchanged():
    from drivelmm_o1_select import config
    base = dict(family='scores', keep=76, before=0)
    assert config.method_config(MIX) == dict(base, name=MIX, score='qcts', query='mean_q', target=57, diversity='unit')
    assert config.method_config(UNIT) == dict(base, name=UNIT, score='diversity', target=0, diversity='unit')
    assert config.method_config(RAW) == dict(base, name=RAW, score='diversity', target=0, diversity='raw')
    # run.json of the finished runs stores these dicts: a new key would make them "a different run"
    assert config.method_config('qcts_mean_q_76') == dict(base, name='qcts_mean_q_76', score='qcts', query='mean_q')
    assert config.method_config('sum32_76') == dict(base, name='sum32_76', score='sum32')


# ------------------------------------------------------------------ the choice of the diverse tokens

def token_features(tokens=60, hidden=48, seed=0):
    """Groups of near-duplicates with different lengths, stored as fp16 like the cache."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(12, hidden))[rng.integers(0, 12, tokens)] + 0.3 * rng.normal(size=(tokens, hidden))
    return (x * rng.uniform(0.5, 4.0, (tokens, 1))).astype(np.float16)


def gram_schmidt(features, seed, keep, unit):
    """Reference: the rule written directly on the vectors, one orthonormal basis vector per kept token."""
    x = features.astype(np.float64)
    if unit:
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
    chosen = list(seed)
    if not chosen:
        chosen = [int(np.argmin([np.mean([a @ b for b in x]) for a in x]))] if unit else [int(np.argmax([a @ a for a in x]))]
    while len(chosen) < keep:
        basis = np.linalg.qr(x[chosen].T)[0]
        left = [-1.0 if i in chosen else np.linalg.norm(v - basis @ (basis.T @ v)) for i, v in enumerate(x)]
        chosen.append(int(np.argmax(left)))
    return chosen


@pytest.mark.parametrize('mode', ['unit', 'raw'])
@pytest.mark.parametrize('seed_tokens', [[], [7, 3, 41, 22, 5]], ids=['no target', 'target'])
def test_complete_equals_gram_schmidt_on_the_vectors(mode, seed_tokens):
    from drivelmm_o1_select import diversity
    for seed in range(4):
        x = token_features(seed=seed)
        out = diversity.complete(diversity.gram(x, mode), seed_tokens, 20, mode)
        assert out.tolist() == gram_schmidt(x, seed_tokens, 20, mode == 'unit')
        assert len(set(out.tolist())) == 20 and out[:len(seed_tokens)].tolist() == seed_tokens


def test_unit_ignores_the_token_length_and_raw_does_not():
    from drivelmm_o1_select import diversity
    x = token_features().astype(np.float64)
    longer = x * np.random.default_rng(1).choice([0.5, 1.0, 2.0, 8.0], (len(x), 1))
    pick = lambda v, mode: diversity.complete(diversity.gram(v, mode), [], 20, mode).tolist()  # noqa: E731
    assert pick(x, 'unit') == pick(longer, 'unit')
    assert pick(x, 'raw') != pick(longer, 'raw')
    assert pick(longer, 'raw')[0] == int(np.linalg.norm(longer, axis=1).argmax())


def test_complete_never_repeats_when_nothing_new_is_left():
    from drivelmm_o1_select import diversity
    x = np.tile(np.array([[1.0, 2.0, 0.0]]), (10, 1))                 # rank 1: every residual is 0 after the first token
    for mode in ('unit', 'raw'):
        out = diversity.complete(diversity.gram(x, mode), [], 6, mode)
        assert len(set(out.tolist())) == 6 and np.isfinite(out).all()
        assert len(set(diversity.complete(diversity.gram(x, mode), [4, 2, 9], 6, mode).tolist())) == 6


def test_gram_is_float64_and_refuses_bad_features():
    from drivelmm_o1_select import diversity
    x = token_features()
    assert diversity.gram(x, 'unit').dtype == np.float64
    np.testing.assert_allclose(np.diag(diversity.gram(x, 'unit')), 1.0, atol=1e-12)
    bad = x.copy()
    bad[3] = 0
    with pytest.raises(ValueError, match='zero'):
        diversity.gram(bad, 'unit')
    bad[3, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        diversity.gram(bad, 'raw')
    with pytest.raises(ValueError, match='diversity'):
        diversity.gram(x, 'cosine')


# ------------------------------------------------------------------ select

def feature_store(directory, frames, tokens=24, hidden=32):
    from drivelmm_o1.vision_cache.cache import FeatureStore
    store = FeatureStore.create(directory, frames, {}, tokens=tokens, hidden=hidden)
    for i, frame in enumerate(frames):
        store.put(frame, token_features(tokens, hidden, seed=10 + i), {})
    store.checkpoint()
    return FeatureStore.open(directory)


@pytest.fixture
def exported(tmp_path):
    """Six questions on two frames (cache rows in another order), attention files of `question-mean`."""
    from drivelmm_o1.runner import ids_digest
    samples = [dict(id=f'q{i}', frame=f'f{i % 2}') for i in range(6)]
    attn = tmp_path / 'attn'
    attn.mkdir()
    np.save(attn / 'attn_mean_q.npy', random_attention(n=6, layers=3, seed=1))
    np.save(attn / 'ref_attention_mean.npy', random_attention(n=2, layers=3, seed=2))
    (attn / 'ref_meta_mean.json').write_text(json.dumps(dict(question='ref?', frames=['f0', 'f1'])))
    (attn / 'run.json').write_text(json.dumps(dict(ids_sha256=ids_digest([s['id'] for s in samples]))))
    return samples, attn, feature_store(tmp_path / 'cache', ['f1', 'f0'])


def small(name, keep=10, target=6):
    from drivelmm_o1_select import config
    method = dict(config.method_config(name), keep=keep)
    return dict(method, target=target) if method['target'] else method


def test_select_adds_diverse_tokens_to_the_top_of_the_qcts_layer(exported, tmp_path):
    from drivelmm_o1_select import runner, scores
    samples, attn, store = exported
    method = small(MIX)
    out = runner.select(method, samples, attn, tmp_path / 'sel', reference_dir=attn, layers=3, visual=24, features=store)
    layer, values, _ = scores.qcts(np.load(attn / 'attn_mean_q.npy'), np.load(attn / 'ref_attention_mean.npy'), [0, 1, 0, 1, 0, 1])
    for n, s in enumerate(samples):
        target = np.argsort(-values[n], kind='stable')[:6].tolist()
        assert out[n].tolist() == sorted(gram_schmidt(np.asarray(store.get(s['frame'])), sorted(target), 10, True))
        assert set(target) <= set(out[n].tolist())
    np.testing.assert_array_equal(out, runner.load_selection(tmp_path / 'sel', method, samples))
    with np.load(tmp_path / 'sel' / f'{MIX}.npz') as data:
        assert data['layer'].tolist() == layer.tolist()
    stats = json.loads((tmp_path / 'sel' / f'{MIX}_stats.json').read_text())
    top = scores.top_k(values, 10)
    assert stats['config'] == method and stats['mean_overlap_with_top_k'] == np.mean([len(set(a) & set(b)) for a, b in zip(out.tolist(), top.tolist())])


@pytest.mark.parametrize('name', [UNIT, RAW])
def test_diversity_alone_needs_no_attention_and_is_the_same_for_a_frame(exported, tmp_path, name):
    from drivelmm_o1_select import runner
    samples, _, store = exported
    method = small(name)
    out = runner.select(method, samples, None, tmp_path / 'sel', layers=3, visual=24, features=store)
    assert out.shape == (6, 10) and out.dtype == np.uint16
    for n, s in enumerate(samples):
        assert out[n].tolist() == sorted(gram_schmidt(np.asarray(store.get(s['frame'])), [], 10, name == UNIT))
        assert out[n].tolist() == out[n % 2].tolist()
    assert out[0].tolist() != out[1].tolist()
    stats = json.loads((tmp_path / 'sel' / f'{name}_stats.json').read_text())
    assert stats['config'] == method and stats['rows'] == 6 and sum(stats['tokens_per_camera']) == 10
    np.testing.assert_array_equal(out, runner.load_selection(tmp_path / 'sel', method, samples))


def test_select_says_what_is_missing(exported, tmp_path):
    from drivelmm_o1_select import runner
    samples, attn, store = exported
    with pytest.raises(ValueError, match='cache-dir'):
        runner.select(small(UNIT), samples, None, tmp_path / 'sel', layers=3, visual=24)
    with pytest.raises(ValueError, match='--attn'):
        runner.select(small(MIX), samples, None, tmp_path / 'sel', layers=3, visual=24, features=store)
    with pytest.raises(ValueError, match='visual tokens'):
        runner.select(small(UNIT), samples, None, tmp_path / 'sel', layers=3, visual=48, features=store)
    assert not (tmp_path / 'sel').exists() or not list((tmp_path / 'sel').iterdir())


def test_the_old_configs_select_the_same_tokens_as_before(exported, tmp_path):
    from drivelmm_o1_select import config, runner, scores
    samples, attn, _ = exported
    method = dict(config.method_config('qcts_mean_q_76'), keep=10)
    out = runner.select(method, samples, attn, tmp_path / 'sel', reference_dir=attn, layers=3, visual=24)
    values = scores.qcts(np.load(attn / 'attn_mean_q.npy'), np.load(attn / 'ref_attention_mean.npy'), [0, 1, 0, 1, 0, 1])[1]
    np.testing.assert_array_equal(out, scores.top_k(values, 10))
    assert sorted(json.loads((tmp_path / 'sel' / 'qcts_mean_q_76_stats.json').read_text())) == [
        'config', 'layer_histogram', 'mean_js', 'question', 'rows', 'tokens_per_camera']


def test_the_select_command_passes_the_cache_and_does_not_need_attention(exported, tmp_path, monkeypatch):
    import drivelmm_o1.data
    from drivelmm_o1_select import __main__ as cli
    from drivelmm_o1_select import runner
    samples, attn, store = exported
    seen = []
    monkeypatch.setattr(drivelmm_o1.data, 'load_samples', lambda: samples)
    monkeypatch.setattr(runner, 'select', lambda method, *a, **k: (seen.append((method['name'], a, k)), np.zeros((6, 76)))[1])
    cli.main(['select', '--config', UNIT, '--cache-dir', str(store.directory), '--out', str(tmp_path / 's')])
    cli.main(['select', '--config', MIX, '--cache-dir', str(store.directory), '--attn', str(attn), '--out', str(tmp_path / 's')])
    cli.main(['select', '--config', 'qcts_mean_q_76', '--attn', str(attn), '--out', str(tmp_path / 's')])
    assert [s[0] for s in seen] == [UNIT, MIX, 'qcts_mean_q_76']
    assert seen[0][1][1] is None and seen[0][2]['features'].get('f0').shape == (24, 32)
    assert seen[1][1][1] == str(attn) and seen[1][2]['reference_dir'] == str(attn) and seen[1][2]['features'] is not None
    assert seen[2][2].get('features') is None


# ------------------------------------------------------------------ select -> generate -> acc

@pytest.mark.parametrize('name', [MIX, UNIT, RAW])
def test_selected_tokens_reach_the_model_and_a_stopped_run_continues(tiny_model, tokenizer, tmp_path, name):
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
    method = small(name)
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

def _bash():
    return shutil.which('bash') or pytest.skip('bash not available')


@pytest.fixture
def server(tmp_path):
    """Fake server tools. FAKE_FILES: what the attention dataset holds. FAKE_REPO=old: a clone without the new configs.
    FAKE_FAIL=<config>: generating it fails."""
    log, home = tmp_path / 'calls.log', tmp_path / 'home'
    _fake_bin(tmp_path / 'bin', log)
    fakes = {
        'python': '''echo "python $*" >> "$LOG"
if [ "$1" = "-c" ] || [ "$1" = "--version" ]; then exit 0; fi
cmd="$3"; out=""; cfg=""; attn=""; cache=""
while [ $# -gt 0 ]; do case "$1" in --out) out="$2";; --config) cfg="$2";; --attn) attn="$2";; --cache-dir) cache="$2";; esac; shift; done
if [ "$cmd" = generate ] && [ "$cfg" = "${FAKE_FAIL:-}" ]; then echo "disk full" >&2; exit 1; fi
if [ "$cmd" = select ]; then
    if [ ! -f "$cache/features.f16" ]; then echo "no cache at $cache" >&2; exit 1; fi
    if [ "$cfg" = qcts_mean_q_57_div19 ] && [ ! -f "$attn/attn_mean_q.npy" ]; then echo "no attention at $attn" >&2; exit 1; fi
    mkdir -p "$out"; echo x > "$out/$cfg.npz"; echo {} > "$out/${cfg}_stats.json"
fi''',
        'git': '''echo "git $*" >> "$LOG"
if [ "$1" = clone ]; then
    d="${@: -1}"; mkdir -p "$d/drivelmm_o1_select"
    if [ "${FAKE_REPO:-}" = old ]; then echo "'qcts_mean_q_76'" > "$d/drivelmm_o1_select/config.py"; else echo "'qcts_mean_q_57_div19' 'div_76' 'div_raw_76'" > "$d/drivelmm_o1_select/config.py"; fi
fi''',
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
    for name in ('CONFIGS', 'LIMIT', 'OUT_HOME', 'SEL_DIR', 'ATTN_DATASET', 'FAKE_FILES', 'FAKE_REPO', 'FAKE_FAIL'):
        env.pop(name, None)

    def go(**extra):
        log.write_text('')
        result = subprocess.run([_bash(), str(SCRIPT)], env=dict(env, **extra), capture_output=True, text=True, encoding='utf-8')
        return result, log.read_text().splitlines()

    return go, home / 'my_drivelmmo1'


def modules(calls):
    return [c.split()[3] for c in calls if c.startswith('python -m')]


def first(calls, text):
    return next(i for i, c in enumerate(calls) if text in c)


def test_script_is_valid_bash_with_unix_line_endings():
    assert subprocess.run([_bash(), '-n', str(SCRIPT)]).returncode == 0
    assert b'\r' not in SCRIPT.read_bytes()


def test_script_runs_the_three_configs_in_order_and_resumes(server):
    go, home = server
    result, calls = go()                                             # exactly `submit script`: nothing in the environment
    assert result.returncode == 0, result.stdout + result.stderr
    assert modules(calls) == ['select'] * 3 + ['generate', 'acc'] * 3
    generated = [c for c in calls if 'drivelmm_o1_select generate' in c]
    assert [c.split('--config ')[1].split()[0] for c in generated] == [MIX, UNIT, RAW]
    assert all('--batch-size 8' in c and '--limit' not in c and '--selection ' in c for c in generated)
    curls = [c for c in calls if c.startswith('curl ')]
    assert len(curls) == 2 and curls[0].endswith('/datasets/download/huynguyn12123/attn-mean-2b')
    assert curls[1].endswith('/datasets/download/huyhuy12334/cache-drivelmmo1-test')
    # the attention is gone before the 16 GB checkpoint arrives
    removed = next(i for i, c in enumerate(calls) if c.startswith('rm ') and c.rstrip().endswith('/data/attn'))
    last_select = max(i for i, c in enumerate(calls) if 'drivelmm_o1_select select' in c)
    assert last_select < removed < first(calls, 'download_full')
    for name in (MIX, UNIT, RAW):
        assert (home / 'outputs_quality' / name / f'{name}.npz').exists()
    result, calls = go()                                             # resubmit: the selections exist
    assert result.returncode == 0, result.stdout + result.stderr
    assert modules(calls) == ['generate', 'acc'] * 3 and len([c for c in calls if c.startswith('curl ')]) == 1


def test_script_downloads_the_attention_only_for_the_config_that_needs_it(server):
    go, home = server
    (home / 'selection').mkdir(parents=True)
    for suffix in ('.npz', '_stats.json'):
        (home / 'selection' / f'{MIX}{suffix}').write_text('x')
    result, calls = go()
    assert result.returncode == 0, result.stdout + result.stderr
    assert modules(calls)[:3] == ['select', 'select', 'generate'] and len([c for c in calls if c.startswith('curl ')]) == 1


@pytest.mark.parametrize('missing', ['attn_mean_q.npy', 'ref_attention_mean.npy', 'ref_meta_mean.json'])
def test_script_stops_before_the_cache_when_the_dataset_lacks_a_file(server, missing):
    go, _ = server
    files = ' '.join(f for f in ('attn_mean_q.npy', 'ref_attention_mean.npy', 'ref_meta_mean.json', 'run.json') if f != missing)
    result, calls = go(FAKE_FILES=files)
    assert result.returncode == 2 and missing in result.stderr, result.stdout + result.stderr
    assert modules(calls) == [] and len([c for c in calls if c.startswith('curl ')]) == 1


def test_script_stops_when_the_branch_was_not_pushed(server):
    go, _ = server
    result, calls = go(FAKE_REPO='old')
    assert result.returncode == 2 and 'pushed' in result.stderr
    assert not [c for c in calls if c.startswith('curl ')]


def test_script_fails_loudly_when_a_config_fails(server):
    go, _ = server
    result, calls = go(FAKE_FAIL=UNIT)
    assert result.returncode != 0 and 'disk full' in result.stderr and 'Done!' not in result.stdout
    assert modules(calls)[3:] == ['generate', 'acc', 'generate']
