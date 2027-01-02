"""agile_76 on another attention layer (agile_minent_76, agile_layer19_76, agile_minent500_76): scores, selection, generation, script. CPU only."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from tests import test_drivelmm_o1_agile_run as agile_run
from tests.conftest import ROOT
from tests.test_drivelmm_o1_agile_run import curls, generated, server                            # noqa: F401 (server: a fixture)
from tests.test_drivelmm_o1_diversity import _bash, exported, feature_store, first, modules      # noqa: F401 (exported: a fixture)
from tests.test_drivelmm_o1_prune import quiet, read_lines, run_setup
from tests.test_drivelmm_o1_select import random_attention

SCRIPT = ROOT / 'scripts' / 'rtx_4090' / 'submit_agile_layers.sh'
NAMES = ['agile_minent_76', 'agile_layer19_76', 'agile_minent500_76']           # in the order of the job


def small(name):
    from drivelmm_o1_select import config
    method = dict(config.method_config(name), keep=10, slope=0.1, cap=0.9)      # 3 layers, 24 tokens
    method.update(layer=1) if 'layer' in method else method.update(layers=[1, 2])
    return dict(method, top=7) if 'top' in method else method


def by_hand(row, first_layer, last, top=None):
    """(layer, entropy) of one question [layers, visual], the slow way."""
    best = None
    for layer in range(first_layer, last + 1):
        p = sorted((float(x) for x in row[layer]), reverse=True)[:top]
        p = [x / sum(p) for x in p]
        h = -sum(x * np.log(x) for x in p if x > 0)
        if best is None or h < best[1]:
            best = layer, h
    return best


def test_configs():
    from drivelmm_o1_select import config
    same = dict(family='scores', keep=76, before=0, query='mean_q', variant='same', slope=0.01, cap=0.55)
    assert config.method_config('agile_minent_76') == dict(same, name='agile_minent_76', score='minent', layers=[12, 24])
    assert config.method_config('agile_minent500_76') == dict(same, name='agile_minent500_76', score='minent', layers=[12, 24], top=500)
    assert config.method_config('agile_layer19_76') == dict(same, name='agile_layer19_76', score='layer', layer=19)
    for name in NAMES:                                   # run.json stores the dict: a resumed run compares it after a JSON round trip
        assert json.loads(json.dumps(config.method_config(name))) == config.method_config(name)


@pytest.mark.parametrize('top', [None, 7, 24])
def test_lowest_entropy(top, monkeypatch):
    from drivelmm_o1_select import scores
    attention = random_attention(n=9, layers=5, seed=3) ** 2
    monkeypatch.setattr(scores, 'CHUNK', 4)
    layer, values, entropy = scores.lowest_entropy(attention, 1, 3, top=top)
    hand = [by_hand(row, 1, 3, top) for row in attention]
    assert layer.tolist() == [h[0] for h in hand] and len(set(layer.tolist())) > 1
    assert entropy == pytest.approx([h[1] for h in hand], rel=1e-5)
    for n in range(9):                                   # the scores keep every token, also with `top`
        assert values[n] == pytest.approx(attention[n, layer[n]] / attention[n, layer[n]].sum(), rel=1e-5)


def test_lowest_entropy_ends_ties_and_zeros():
    from drivelmm_o1_select import scores
    flat, sharp = np.full(8, 0.05), np.array([0.3, 0, 0, 0, 0, 0, 0, 0])
    attention = np.array([[sharp, flat, flat, sharp], [flat, flat, sharp, sharp]], dtype=np.float32)
    assert scores.lowest_entropy(attention, 1, 2)[0].tolist() == [1, 2]         # layer 0 and 3 outside; equal layers: the lower one
    assert scores.lowest_entropy(attention, 0, 3)[0].tolist() == [0, 2]
    assert scores.lowest_entropy(attention, 1, 3)[0].tolist() == [3, 2]         # the last layer of the range counts
    for bad in ((2, 1, None), (0, 4, None), (-1, 2, None), (0, 3, 9), (0, 3, 0)):
        with pytest.raises(ValueError):
            scores.lowest_entropy(attention, bad[0], bad[1], top=bad[2])
    with pytest.raises(ValueError):
        scores.one_layer(attention, 4)


@pytest.mark.parametrize('name', NAMES)
def test_select_needs_no_reference_question(exported, tmp_path, name):                           # noqa: F811
    from drivelmm_o1_select import agile, runner
    samples, attn, store = exported
    only = tmp_path / 'only'
    only.mkdir()
    for file in ('attn_mean_q.npy', 'run.json'):
        shutil.copy(attn / file, only / file)
    method = small(name)
    out = runner.select(method, samples, only, tmp_path / 'sel', reference_dir=only, layers=3, visual=24, features=store)
    attention = np.load(attn / 'attn_mean_q.npy')
    layer = [1] * 6 if 'layer' in method else [by_hand(row, 1, 2, method.get('top'))[0] for row in attention]
    top = []
    for n, s in enumerate(samples):
        order = np.argsort(-attention[n, layer[n]], kind='stable')
        ids, _ = agile.select(order, agile.distances(np.array(store.get(s['frame']))), 10, 0.1, 0.9)
        assert out[n].tolist() == sorted(ids.tolist())
        top.append(set(order[:10].tolist()))
    assert any(set(row) != t for row, t in zip(out.tolist(), top))
    np.testing.assert_array_equal(out, runner.load_selection(tmp_path / 'sel', method, samples))
    stats = json.loads((tmp_path / 'sel' / f'{name}_stats.json').read_text())
    assert stats['config'] == method and 'filled_share' in stats and 'mean_js' not in stats
    assert stats['mean_overlap_with_top_k'] == pytest.approx(np.mean([len(set(a) & t) for a, t in zip(out.tolist(), top)]))
    with np.load(tmp_path / 'sel' / f'{name}.npz') as data:
        assert ('layer' in data) == ('entropy' in data) == ('layers' in method)
        if 'layers' in method:
            assert data['layer'].tolist() == layer and stats['layer_histogram'] == np.bincount(layer, minlength=3).tolist()


def test_selected_tokens_reach_the_model_and_a_stopped_run_continues(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1.runner import ids_digest
    from drivelmm_o1_prune.acc import accuracy
    from drivelmm_o1_select import runner
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    attn = tmp_path / 'attn'
    attn.mkdir()
    np.save(attn / 'attn_mean_q.npy', random_attention(n=len(samples), layers=3, seed=1))
    (attn / 'run.json').write_text(json.dumps(dict(ids_sha256=ids_digest([s['id'] for s in samples]))))
    method = small('agile_minent500_76')
    features = feature_store(tmp_path / 'features', sorted({s['frame'] for s in samples}))
    runner.select(method, samples, attn, tmp_path / 'sel', reference_dir=attn, layers=3, visual=24, features=features)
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
    assert accuracy(tmp_path / 'whole', samples)['missing'] == 0


# ------------------------------------------------------------------ script

@pytest.fixture
def go(server, monkeypatch):                                                                     # noqa: F811
    monkeypatch.setattr(agile_run, 'SCRIPT', SCRIPT)
    return server


def test_script_is_valid_bash_with_unix_line_endings():
    assert subprocess.run([_bash(), '-n', str(SCRIPT)]).returncode == 0
    assert b'\r' not in SCRIPT.read_bytes()


def test_script_runs_everything_once_and_skips_finished_configs(go):
    run, home = go
    result, calls = run(FAKE_FILES='attn_mean_q.npy run.json')                   # no reference files needed
    assert result.returncode == 0, result.stdout + result.stderr
    assert modules(calls) == ['select'] * 3 + ['generate', 'acc'] * 3 and generated(calls) == NAMES
    removed = next(i for i, c in enumerate(calls) if c.startswith('rm ') and c.rstrip().endswith('/data/attn'))
    assert max(i for i, c in enumerate(calls) if 'drivelmm_o1_select select' in c) < removed < first(calls, 'download_full')
    assert all((home / 'outputs_quality' / name / f'{name}.npz').exists() for name in NAMES)
    assert (home / 'outputs_quality' / 'run_info_agile_layers.txt').exists()
    result, calls = run()
    assert result.returncode == 0 and 'Nothing left' in result.stdout and modules(calls) == [] and curls(calls) == []


def test_script_stops_at_an_error_and_continues_when_resubmitted(go):
    run, _ = go
    result, calls = run(FAKE_FAIL='agile_layer19_76')
    assert result.returncode != 0 and 'disk full' in result.stderr and 'Done!' not in result.stdout and generated(calls) == NAMES[:2]
    result, calls = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert modules(calls) == ['generate', 'acc'] * 2 and generated(calls) == NAMES[1:] and len(curls(calls)) == 1


@pytest.mark.parametrize('files', ['attn_mean_q.npy', 'run.json'])
def test_script_stops_before_the_cache_when_the_dataset_lacks_a_file(go, files):
    result, calls = go[0](FAKE_FILES=files)
    assert result.returncode == 2 and 'next to run.json' in result.stderr and modules(calls) == [] and len(curls(calls)) == 1


def test_script_stops_when_the_branch_was_not_pushed(go):
    result, calls = go[0](FAKE_REPO='old')
    assert result.returncode == 2 and 'pushed' in result.stderr and curls(calls) == []
