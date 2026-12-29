"""HAWK on DriveLMM-o1: scores of layer 0, the measurement of the head weights, the job script. CPU only, tiny model."""
import collections
import json
import math
import re
import subprocess
import zipfile

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from tests.conftest import ROOT, make_samples
from tests.test_drivelmm_o1_prune import VIS, quiet, read_lines, run_setup
from tests.test_drivelmm_o1_prunesid import _bash, fake_server

HEADS = 4                                                     # of the tiny model (hidden 64, 2 key heads)


# ------------------------------------------------------------------ scores

def by_hand(lm, text_ids, features, weights):
    """The formula head by head in fp64-free plain loops: norm, q / k without RoPE, mean over the text, unit length, weighted sum."""
    layer, d = lm.model.layers[0], 16
    pack = lambda x: layer.attention.wqkv(layer.attention_norm(x)).view(len(x), 2, 4, d)      # noqa: E731  2 key heads x (2 q + k + v)
    q, k = pack(lm.get_input_embeddings()(torch.tensor(text_ids))), pack(features)
    total = torch.zeros(len(features))
    for head in range(HEADS):
        s = (q[:, head // 2, head % 2] @ k[:, head // 2, 2].T / math.sqrt(d)).mean(0)
        total += weights[head] * s / s.norm()
    return total


def test_hawk_keeps_the_best_tokens_of_the_text_after_the_images(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1_select import config, runner
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    weights = [.1, .2, .3, .4]
    path = tmp_path / 'w.json'
    path.write_text(json.dumps(dict(weights=weights)))
    method = dict(config.method_config('hawk_76'), keep=9)
    selected = runner.select(method, samples, None, tmp_path / 'sel', visual=VIS, engine=engine, source=source, weights=path)
    assert selected.shape == (len(samples), 9)
    for n, s in enumerate(samples):
        ids = engine.encode(s)['ids']
        text = ids[max(i for i, t in enumerate(ids) if t == 92545) + 1:max(i for i, t in enumerate(ids) if t == engine.eos_id)]
        assert tokenizer.decode(text).strip() == s['question']                                 # question + options, nothing else
        scores = by_hand(engine.model.language_model, text, torch.from_numpy(np.array(source.store.get(s['frame']))).float(), weights)
        assert selected[n].tolist() == sorted(scores.topk(9).indices.tolist())
    assert json.loads((tmp_path / 'sel' / 'hawk_76_stats.json').read_text())['head_weights'] == weights


@pytest.mark.parametrize('bad', [[.5, .5], [.5, .5, .5, .5], [1.2, -.2, 0, 0], [float('nan'), 0, 0, 1]])
def test_wrong_weights_are_refused(tmp_path, bad):
    from drivelmm_o1_select import hawk
    path = tmp_path / 'w.json'
    path.write_text(json.dumps(dict(weights=bad)))
    with pytest.raises(ValueError, match='weights'):
        hawk.load_weights(path, HEADS)


def test_the_all_layer_weights_have_their_own_configs():
    from drivelmm_o1_select import config, hawk, hawk_weights as hw
    for keep in (153, 76):
        new, old = config.method_config(f'hawk_all_{keep}'), config.method_config(f'hawk_{keep}')
        assert new == dict(old, name=f'hawk_all_{keep}', blind_layers='all') and 'blind_layers' not in old
    for name, blind in (('hawk_weights_8b.json', 'first'), ('hawk_weights_8b_all_layers.json', 'all')):
        path = hw.CALIBRATION.with_name(name)
        report = json.loads(path.read_text(encoding='utf-8'))
        assert report['complete'] and report['questions'] == 1500 and report['calibration']['blind'] == hw.BLIND[blind]
        assert hawk.load_weights(path, 32).tolist() == pytest.approx(report['weights'])


# ------------------------------------------------------------------ calibration questions

def records(frames=30, types=(1, 2, 3)):
    return [dict(idx=f's_f{f}_{t}', image=[f'samples/C/{f}.jpg'] * 6, question=f' q{f} ',
                 answer='I cannot help.' if (f + t) % 5 == 0 else 'Because. **Final Answer**: A ') for f in range(frames) for t in types if t != 3 or f < 20]


def test_sampling_is_balanced_with_distinct_frames_and_real_answers():
    from drivelmm_o1_select import hawk_weights as hw
    ids = hw.sample_questions(records(), per_type=6, seed=0)
    assert ids == hw.sample_questions(records()[::-1], per_type=6, seed=0) != hw.sample_questions(records(), per_type=6, seed=1)
    assert len({i.rpartition('_')[0] for i in ids}) == 18
    assert all(sorted(i[-1] for i in ids[n:n + 3]) == ['1', '2', '3'] for n in range(0, 18, 3))  # any prefix covers the types evenly
    good = {r['idx'] for r in records() if 'Final Answer' in r['answer']}
    assert set(ids) <= good
    with pytest.raises(ValueError, match='type'):
        hw.sample_questions(records(), per_type=15, seed=0)


def test_the_shipped_list():
    from drivelmm_o1.data import load_samples
    from drivelmm_o1_select import hawk_weights as hw
    listed = json.loads(hw.CALIBRATION.read_text(encoding='utf-8'))
    ids = listed['ids']
    assert len(set(ids)) == 1500 and len({i.rpartition('_')[0] for i in ids}) == 1500 and listed['seed'] == 0
    assert collections.Counter(int(i.rpartition('_')[2]) for i in ids) == {t: 150 for t in range(1, 11)}
    assert not {i.rpartition('_')[0] for i in ids} & {s['frame'] for s in load_samples()}


# ------------------------------------------------------------------ the loss with one head blinded

def prompt(engine, source, sample):
    from drivelmm_o1_select import hawk_weights as hw
    features = torch.from_numpy(np.array(source.store.get(sample['frame']))).float()
    return hw.build_input(engine, sample, features)


def slow_loss(lm, item, blind=None, layers=1):
    """One plain forward of the whole model; `blind`: this head of the first `layers` layers gets a full [heads, T, T] mask without the
    image columns."""
    T = item['hidden'].shape[1]
    attentions = [layer.attention for layer in lm.model.layers[:layers]]
    allowed = torch.ones(T, T, dtype=torch.bool).tril().expand(1, HEADS, T, T).clone()
    if blind is not None:
        allowed[:, blind, :, item['image'][0]:item['image'][1]] = False
    previous = [a.forward for a in attentions]
    for attention, forward in zip(attentions, previous):
        attention.forward = lambda *a, _forward=forward, **k: _forward(*a, **dict(k, attention_mask=allowed))
    try:
        hidden = lm.model(inputs_embeds=item['hidden'], use_cache=False).last_hidden_state
    finally:
        for attention, forward in zip(attentions, previous):
            attention.forward = forward
    return float(F.cross_entropy(lm.output.head(hidden)[0, item['start'] - 1:-1].float(), item['answer']))


def test_losses_equal_one_plain_forward_per_head(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1_select import hawk_weights as hw
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    lm = engine.model.language_model
    item = prompt(engine, source, samples[1])
    assert tokenizer.decode(item['answer']) == samples[1]['answer']                            # the text only, no <|im_end|>
    for chunk in (2, 5):
        losses = hw.answer_losses(lm, item, chunk=chunk)
        assert losses == pytest.approx([slow_loss(lm, item)] + [slow_loss(lm, item, h) for h in range(HEADS)], abs=2e-5)
    assert len(set(losses)) == HEADS + 1
    assert not lm.model.layers[0].attention._unpadded


def test_a_head_can_be_blinded_in_every_layer(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1_select import hawk_weights as hw
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    lm = engine.model.language_model
    item = prompt(engine, source, samples[1])
    first = hw.answer_losses(lm, item)
    for chunk in (2, 5):
        losses = hw.answer_losses(lm, item, chunk=chunk, blind_layers='all')
        assert losses == pytest.approx([slow_loss(lm, item)] + [slow_loss(lm, item, h, layers=len(lm.model.layers)) for h in range(HEADS)], abs=2e-5)
    assert losses[0] == pytest.approx(first[0], abs=2e-5) and np.abs(np.subtract(losses, first))[1:].min() > 1e-5
    with pytest.raises(ValueError, match='blind_layers'):
        hw.answer_losses(lm, item, blind_layers='some')


# ------------------------------------------------------------------ weights

def lines(types=(1, 2), rounds=4):
    rng = np.random.default_rng(0)
    return [dict(id=f'f{r}{t}_{t}', row=r * len(types) + i, qtype=t, tokens=5, losses=[1.0] + (1 + rng.random(3) * t).tolist())
            for r in range(rounds) for i, t in enumerate(types)]


def test_weights_follow_equation_3_per_type_and_average_the_types():
    from drivelmm_o1_select import hawk_weights as hw
    rows = [dict(row=0, qtype=1, losses=[1., 1.1, 1.3, 1.0]), dict(row=1, qtype=2, losses=[2., 1.9, 2.0, 2.4]), dict(row=2, qtype=1, losses=[1., 1.1, 1.1, 1.0])]
    # type 1: rises .1 .2 0 -> 1/3 2/3 0; type 2: -.1 0 .4 -> shifted 0 .1 .5 -> 0 1/6 5/6
    assert hw.weights_from_losses(rows)['weights'] == pytest.approx([1 / 6, 5 / 12, 5 / 12])
    report = hw.weights_from_losses(lines())
    halves = [hw.weights_from_losses([r for r in lines() if r['row'] // 2 % 2 == h])['weights'] for h in (0, 1)]
    np.testing.assert_allclose(report['halves'], halves)
    assert report['half_correlation'] == pytest.approx(np.corrcoef(*halves)[0, 1]) and report['questions'] == 8
    assert 'halves' not in hw.weights_from_losses(lines(rounds=1))


def test_measure_reads_the_zip_resumes_and_writes_the_weights(tiny_model, tokenizer, tmp_path):
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1_select import hawk, hawk_weights as hw
    engine, _, _ = run_setup(tiny_model, tokenizer, tmp_path)
    samples = make_samples(tmp_path / 'train', count=4, frames=4)
    with zipfile.ZipFile(tmp_path / 'images.zip', 'w') as z:
        for p in sorted((tmp_path / 'train').rglob('*.jpg')):
            z.write(p, 'nuscenes/' + p.relative_to(tmp_path / 'train').as_posix())
    images = hw.ZipImages(tmp_path / 'images.zip')
    pixels = []

    def encode(batch):
        pixels.append(batch)
        return batch.reshape(6, 3, -1)[:, :, :4 * 64].mean(1).reshape(VIS, 64)
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        go = lambda name, **k: hw.measure(engine, encode, images, samples, tmp_path / name, monitor, size=56, log=quiet, **k)     # noqa: E731
        whole = go('whole')
        first = go('part', limit=2)
        assert first['questions'] == 2 and not first['complete']
        with open(tmp_path / 'part' / 'losses.jsonl', 'a') as handle:
            handle.write('{"id": "cut')                                                        # killed while writing
        seen = len(pixels)
        part = go('part')
        assert len(pixels) == seen + 2
    finally:
        monitor.stop()
    assert part == whole == json.loads((tmp_path / 'whole' / 'weights.json').read_text()) and whole['complete']
    assert [r['id'] for r in read_lines(tmp_path / 'part' / 'losses.jsonl')] == [s['id'] for s in samples]
    assert hawk.load_weights(tmp_path / 'whole' / 'weights.json', HEADS).tolist() == pytest.approx(whole['weights'])
    from drivelmm_o1.images import load_pixel_values
    torch.testing.assert_close(pixels[0], load_pixel_values([tmp_path / 'train' / p for p in samples[0]['images']], 56))
    with pytest.raises(ValueError, match='different'):
        hw.measure(engine, encode, images, samples[:3], tmp_path / 'whole', None, size=56, log=quiet)
    with pytest.raises(ValueError, match='different'):                                         # never mixed with the layer 0 measurement
        hw.measure(engine, encode, images, samples, tmp_path / 'whole', None, size=56, log=quiet, blind_layers='all')
    with pytest.raises(FileNotFoundError, match='images'):
        hw.measure(engine, encode, images, [dict(samples[0], images=['a/no.jpg'] * 6)], tmp_path / 'none', None, size=56, log=quiet)


def test_the_commands_from_checkpoint_to_selection(tiny_checkpoint, tokenizer, tmp_path, monkeypatch, capsys):
    """hawk-measure (vision tower, zip, train file), hawk-weights and select, as the two jobs call them, on the tiny checkpoint."""
    import drivelmm_o1.data
    from drivelmm_o1_select import __main__ as cli, config, hawk_weights as hw, runner
    from tests.test_drivelmm_o1_prune import tiny_cache
    samples = make_samples(tmp_path / 'train', count=4, frames=4)
    with zipfile.ZipFile(tmp_path / 'images.zip', 'w') as z:
        for p in sorted((tmp_path / 'train').rglob('*.jpg')):
            z.write(p, p.name)
    (tmp_path / 'train.json').write_text(json.dumps([dict(idx=s['id'], image=s['images'], question=s['question'], answer=s['answer']) for s in samples]))
    (tmp_path / 'list.json').write_text(json.dumps(dict(ids=[s['id'] for s in samples])))
    monkeypatch.setattr(hw, 'CALIBRATION', tmp_path / 'list.json')
    for name, value in dict(LAYERS=3, VISUAL=VIS, DTYPE='float32').items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(drivelmm_o1.data, 'load_samples', lambda: samples)
    common = ['--checkpoint-dir', str(tiny_checkpoint), '--device', 'cpu']
    cli.main(['hawk-measure', '--images-zip', str(tmp_path / 'images.zip'), '--train-json', str(tmp_path / 'train.json'), '--out', str(tmp_path / 'w')] + common)
    first = (tmp_path / 'w' / 'weights.json').read_text()
    cli.main(['hawk-weights', '--out', str(tmp_path / 'w')])
    assert (tmp_path / 'w' / 'weights.json').read_text() == first and json.loads(first)['complete']
    cli.main(['hawk-measure', '--images-zip', str(tmp_path / 'images.zip'), '--train-json', str(tmp_path / 'train.json'), '--out', str(tmp_path / 'w_all'),
              '--blind-layers', 'all'] + common)
    every = json.loads((tmp_path / 'w_all' / 'weights.json').read_text())
    assert every['complete'] and 'every layer' in every['calibration']['blind'] and every['weights'] != json.loads(first)['weights']
    assert json.loads(first)['calibration']['blind'] == 'one head of layer 0, image keys, every query'      # finished runs stay valid
    assert 'complete: True' in capsys.readouterr().out and (tmp_path / 'w' / 'resources.json').exists()
    tiny_cache(tmp_path / 'cache', samples)
    monkeypatch.setattr(config, 'ALL_CONFIGS', (dict(config.method_config('hawk_76'), keep=9),))
    cli.main(['select', '--config', 'hawk_76', '--weights', str(tmp_path / 'w' / 'weights.json'), '--cache-dir', str(tmp_path / 'cache'), '--out', str(tmp_path / 'sel')] + common)
    assert runner.load_selection(tmp_path / 'sel', dict(name='hawk_76'), samples).shape == (4, 9)
    with pytest.raises(SystemExit, match='weights'):
        cli.main(['select', '--config', 'hawk_76', '--out', str(tmp_path / 'sel')])


# ------------------------------------------------------------------ job 1

SCRIPTS = {'hawk_weights': ROOT / 'scripts' / 'rtx_4090' / 'submit_hawk_weights.sh',
           'hawk_weights_all_layers': ROOT / 'scripts' / 'rtx_4090' / 'submit_hawk_weights_all_layers.sh'}


@pytest.fixture(params=SCRIPTS)
def job(request):
    return request.param


@pytest.fixture
def server(tmp_path, job):
    return fake_server(tmp_path, SCRIPTS[job], {
        'python': '''line="python $*"; echo "${line//$'\\n'/ }" >> "$LOG"
if [ "$1" = "-c" ]; then case "$2" in *hawk_weights*) if [ -n "${FAKE_OLD:-}" ]; then exit 1; fi;; esac; exit 0; fi
while [ $# -gt 0 ]; do case "$1" in --images-zip|--train-json) test -f "$2" || exit 1;; esac; shift; done
if [ -n "${FAKE_FAIL:-}" ]; then echo "no memory" >&2; exit 1; fi''',
        'git': 'echo "git $*" >> "$LOG"; if [ "$1" = clone ]; then mkdir -p "${@: -1}"; fi',
    }, ('OUT_DIR', 'LIMIT', 'REPO_URL', 'REPO_BRANCH', 'IMAGE_DATASET', 'CUDA_VISIBLE_DEVICES'))


def test_script_measures_and_never_unpacks_the_images(server, job):
    script = SCRIPTS[job]
    assert subprocess.run([_bash(), '-n', str(script)]).returncode == 0
    assert b'\r' not in script.read_bytes() and '--gpu-memory 26000' in script.read_text(encoding='utf-8')
    go, home = server
    result, calls = go()
    assert result.returncode == 0 and 'Done!' in result.stdout, result.stdout + result.stderr
    measure, = [c for c in calls if ' hawk-measure ' in c]
    assert '--limit' not in measure and f'/my_drivelmmo1/{job} ' in measure and ('--blind-layers all' in measure) == (job == 'hawk_weights_all_layers')
    assert not [c for c in calls if c.startswith('unzip')] and any('huynguyn12123/image-drivelm' in c for c in calls if c.startswith('curl'))
    work = re.search(r'/tmp/uet_drivelmmo1_\w+', measure).group(0)
    assert subprocess.run([_bash(), '-c', f'test -e {work}']).returncode == 1
    assert '--limit 10' in next(c for c in go(LIMIT='10')[1] if ' hawk-measure ' in c)
    (home / job).mkdir(exist_ok=True)
    (home / job / 'weights.json').write_text(json.dumps(dict(complete=True), indent=2))
    assert go()[1] == []


def test_script_reports_a_failure_and_an_old_clone(server):
    go, _ = server
    result, _ = go(FAKE_FAIL='1')
    assert result.returncode != 0 and 'Done!' not in result.stdout
    result, calls = go(FAKE_OLD='1')
    assert result.returncode == 2 and 'pushed' in result.stderr and not [c for c in calls if c.startswith('curl')]
