"""MAP-QCTS with the mean over the question tokens (drivelmm_o1_select.question_mean). CPU only, tiny model, real tokenizer."""
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch

from tests.conftest import ROOT
from tests.test_drivelmm_o1_efficiency import _fake_bin
from tests.test_drivelmm_o1_prune import quiet, read_lines, run_setup
from tests.test_drivelmm_o1_select import brute_js, random_attention

LEAD = 'Choose from the following answers only'
OPTIONS = f' {LEAD}\n                    A) Come to a complete stop.\n                    B) Brake suddenly.\n         F) None of the options.'
SCRIPT = ROOT / 'scripts' / 'rtx_4090' / 'submit_qcts_mean.sh'


def tiny(query, keep=6):
    return dict(name=f'{query}_t', family='scores', score='qcts', keep=keep, before=0, query=query)


@pytest.fixture
def setup(tiny_model, tokenizer, tmp_path):
    """Five questions on two frames: MCQ (rows 0, 2, 4) in the DriveLMM-o1 wording, open (1, 3); the model records question means."""
    from drivelmm_o1.model import install
    from drivelmm_o1_select.question_mean import SpanCapture
    model, old = tiny_model
    engine, source, samples = run_setup(tiny_model, tokenizer, tmp_path)
    for i, s in enumerate(samples):
        s['question'] = f'What should the ego vehicle do about object <o{i},CAM_BACK,0.{i}18,0.532>?' + (OPTIONS if s['is_mcq'] else ' Why?' + ' Explain.' * i)
    assert [s['is_mcq'] for s in samples] == [True, False, True, False, True]
    engine.capture = SpanCapture(3, 24)
    install(model, engine.capture)
    yield engine, source, samples
    install(model, old)


# ------------------------------------------------------------------ config

def test_the_two_mean_configs_and_the_old_ones_unchanged():
    from drivelmm_o1_select import config
    assert config.method_config('qcts_mean_q_76') == dict(name='qcts_mean_q_76', family='scores', score='qcts', keep=76, before=0, query='mean_q')
    assert config.method_config('qcts_mean_qa_76') == dict(name='qcts_mean_qa_76', family='scores', score='qcts', keep=76, before=0, query='mean_qa')
    # run.json of the finished runs stores these dicts: a new key would make them "a different run"
    assert config.method_config('qcts_76') == dict(name='qcts_76', family='scores', score='qcts', keep=76, before=0)
    assert config.method_config('sum32_76') == dict(name='sum32_76', family='scores', score='sum32', keep=76, before=0)


# ------------------------------------------------------------------ spans

def test_spans_cover_exactly_the_question_text(setup):
    from drivelmm_o1_select.question_mean import question_spans
    engine, _, samples = setup
    text = lambda entry, span: engine.tokenizer.decode([entry['ids'][i] for i in span]).strip()
    for s in samples:
        entry = engine.encode(s)
        spans = question_spans(engine, entry)
        assert text(entry, spans['mean_qa']) == s['question']
        assert text(entry, spans['mean_q']) == s['question'].split(LEAD)[0].strip()
        assert (spans['mean_q'] == spans['mean_qa']) == (not s['is_mcq'])
        assert entry['ids'][spans['mean_q'][0] - 1] == 364                       # the \n after </img> is outside
    entry = engine.encode(dict(id='r', frame='r', images=samples[0]['images'], question='What is shown in these images?'))
    assert text(entry, question_spans(engine, entry)['mean_q']) == 'What is shown in these images?'


def test_spans_refuse_a_question_that_does_not_match_its_type(setup):
    from drivelmm_o1_select.question_mean import question_spans
    engine, _, samples = setup
    for bad in (dict(samples[0], question='What now? A) stop B) go'), dict(samples[1], question=samples[0]['question'])):
        with pytest.raises(ValueError, match='lead-in'):
            question_spans(engine, engine.encode(bad))


# ------------------------------------------------------------------ attention

def eager_attention(engine, source, entry):
    """Per-layer [H, Q, K] of the checkpoint's own eager attention, one unpadded prompt."""
    from drivelmm_o1 import attention
    model = engine.model
    layers = attention._find_layers(model.language_model)
    patched = [layer.attention.forward for layer in layers]
    for layer in layers:
        del layer.attention.forward
    try:
        ids = torch.tensor([entry['ids']])
        embeds = model.language_model.get_input_embeddings()(ids)
        features = source.visual([entry])['visual_features']
        embeds[ids == model.img_context_token_id] = features.reshape(-1, features.shape[-1])
        out = model.language_model(inputs_embeds=embeds, attention_mask=torch.ones_like(ids), output_attentions=True, use_cache=False, return_dict=True)
        return [a[0] for a in out.attentions]
    finally:
        for layer, forward in zip(layers, patched):
            layer.attention.forward = forward


def test_means_equal_the_eager_attention_in_a_padded_batch(setup):
    from drivelmm_o1_select.question_mean import measure
    engine, source, samples = setup
    entries = engine.encode_all(samples)
    assert len({len(e['ids']) for e in entries}) > 1
    results = measure(engine, source, entries)
    for entry, result in zip(entries, results):
        ids = engine.tokenizer.convert_ids_to_tokens(entry['ids'])
        first = entry['span']['text_start'] + 1
        end = ids.index('<|im_end|>', first)
        stem = first + next(k for k in range(1, end - first + 1) if '?' in engine.tokenizer.decode(entry['ids'][first:first + k]))
        image = slice(entry['span']['image_start'], entry['span']['image_end'])
        for layer, probs in enumerate(eager_attention(engine, source, entry)):
            np.testing.assert_allclose(result['mean_qa'][layer], probs[:, first:end, image].mean((0, 1)).numpy(), atol=1e-5)
            if entry['sample']['is_mcq']:
                np.testing.assert_allclose(result['mean_q'][layer], probs[:, first:stem, image].mean((0, 1)).numpy(), atol=1e-5)
        if not entry['sample']['is_mcq']:
            np.testing.assert_array_equal(result['mean_q'], result['mean_qa'])
        else:
            assert np.abs(result['mean_q'] - result['mean_qa']).max() > 1e-6


def test_the_old_last_and_mean_exports_do_not_change(setup, tiny_model):
    from drivelmm_o1.model import install
    from drivelmm_o1_select.question_mean import question_spans
    engine, source, samples = setup
    entries = engine.encode_all(samples[:3])
    engine.capture.spans = [question_spans(engine, e) for e in entries]
    new = engine.generate(entries, source.visual(entries), max_new_tokens=1)
    model, old = tiny_model
    install(model, old)
    engine.capture = old
    for a, b in zip(new, engine.generate(entries, source.visual(entries), max_new_tokens=1)):
        np.testing.assert_array_equal(a['attn_last'], b['attn_last'])
        np.testing.assert_array_equal(a['attn_mean'], b['attn_mean'])


def test_question_means_resume_and_are_reused(setup, tmp_path):
    from drivelmm_o1_select import question_mean as qm
    engine, source, samples = setup
    qm.extract_question_means(engine, source, samples, tmp_path / 'whole', batch_size=2, log=quiet)
    out = tmp_path / 'part'
    assert not qm.extract_question_means(engine, source, samples, out, batch_size=2, log=quiet, max_batches=1)
    assert not (out / 'run.json').exists() and not (out / 'attn_mean_q.npy').exists()
    calls, original = [], engine.generate
    engine.generate = lambda batch, *a, **k: (calls.append(len(batch)), original(batch, *a, **k))[1]
    assert qm.extract_question_means(engine, source, samples, out, batch_size=2, log=quiet)
    assert sum(calls) == len(samples) - 2
    for name in ('attn_mean_q.npy', 'attn_mean_qa.npy'):
        np.testing.assert_array_equal(np.load(out / name), np.load(tmp_path / 'whole' / name))
        assert np.load(out / name).shape == (5, 3, 24)
    calls.clear()
    assert qm.extract_question_means(engine, source, samples, out, batch_size=2, log=quiet) and not calls
    assert sorted(p.name for p in out.iterdir()) == ['attn_mean_q.npy', 'attn_mean_qa.npy', 'run.json']
    with pytest.raises(ValueError, match='order'):
        qm.extract_question_means(engine, source, samples[::-1], out, batch_size=2, log=quiet)


# ------------------------------------------------------------------ selection

def measured_dir(engine, source, samples, directory):
    from drivelmm_o1_select import question_mean as qm
    qm.extract_question_means(engine, source, samples, directory, batch_size=2, log=quiet)
    qm.extract_reference_mean(engine, source, samples, directory, batch_size=2, log=quiet)
    return directory


def test_select_uses_the_files_of_its_query(setup, tmp_path):
    from drivelmm_o1_select import runner
    engine, source, samples = setup
    attn = measured_dir(engine, source, samples, tmp_path / 'attn')
    meta = json.loads((attn / 'ref_meta_mean.json').read_text())
    assert meta['question'] == 'What is shown in these images?' and meta['frames'] == ['scene_frame0', 'scene_frame1']
    reference = np.load(attn / 'ref_attention_mean.npy')
    picked = {}
    for query in ('mean_q', 'mean_qa'):
        out = runner.select(tiny(query), samples, attn, tmp_path / 'sel', reference_dir=attn, layers=3, visual=24)
        picked[query] = out
        a = np.load(attn / f'attn_{query}.npy')
        for n, s in enumerate(samples):
            ref = reference[meta['frames'].index(s['frame'])]
            layer = int(np.argmax([brute_js(a[n, l].astype(float).tolist(), ref[l].astype(float).tolist()) for l in range(3)]))
            assert out[n].tolist() == sorted(np.argsort(-a[n, layer], kind='stable')[:6].tolist())
        stats = json.loads((tmp_path / 'sel' / f'{query}_t_stats.json').read_text())
        assert sum(stats['layer_histogram']) == 5 and stats['config']['query'] == query
    for n in (1, 3):
        assert picked['mean_q'][n].tolist() == picked['mean_qa'][n].tolist()


def test_reference_mean_is_reused_and_not_mixed(setup, tmp_path):
    from drivelmm_o1_select import question_mean as qm
    engine, source, samples = setup
    first = qm.extract_reference_mean(engine, source, samples, tmp_path / 'r', batch_size=2, log=quiet)
    engine.generate = None                                                           # a second measurement would fail
    np.testing.assert_array_equal(first, qm.extract_reference_mean(engine, source, samples, tmp_path / 'r', batch_size=2, log=quiet))
    with pytest.raises(ValueError, match='another question'):
        qm.extract_reference_mean(engine, source, samples, tmp_path / 'r', batch_size=2, question='What is this?', log=quiet)


# ------------------------------------------------------------------ reuse of the open questions

def selections(samples):
    q = np.tile(np.arange(6, dtype=np.uint16) * 3, (len(samples), 1))
    qa = q.copy()
    qa[[i for i, s in enumerate(samples) if s['is_mcq']]] += 1
    return q, qa


def test_open_answers_are_copied_and_only_mcq_is_generated(setup, tmp_path):
    from drivelmm_o1.judge import read_predictions
    from drivelmm_o1.monitor import ResourceMonitor
    from drivelmm_o1_select.runner import run
    engine, source, samples = setup
    q, qa = selections(samples)
    monitor = ResourceMonitor([tmp_path]).start()
    go = lambda method, out, sel, **k: run(engine, source, samples, method, tmp_path / out, 2, monitor, selected=sel, log=quiet, **k)
    try:
        go(tiny('mean_q'), 'q', q, max_batches=1)
        with pytest.raises(ValueError, match='not complete'):
            go(tiny('mean_qa'), 'early', qa, reuse=tmp_path / 'q')
        go(tiny('mean_q'), 'q', q)
        wrong = qa.copy()
        wrong[1] += 1
        with pytest.raises(ValueError, match='other visual tokens'):
            go(tiny('mean_qa'), 'wrong', wrong, reuse=tmp_path / 'q')
        assert not (tmp_path / 'wrong' / 'predictions.jsonl').exists()                # nothing copied before the check
        full = go(tiny('mean_qa'), 'full', qa)
        go(tiny('mean_qa'), 'qa', qa, reuse=tmp_path / 'q', max_batches=1)
        resumed = go(tiny('mean_qa'), 'qa', qa, reuse=tmp_path / 'q')
    finally:
        monitor.stop()
    base = read_predictions(tmp_path / 'q')
    assert len(resumed.done) == 5 and read_predictions(tmp_path / 'qa') == full.answers()
    records = {r['id']: r for r in read_lines(tmp_path / 'qa' / 'predictions.jsonl')}
    source_records = {r['id']: r for r in read_lines(tmp_path / 'q' / 'predictions.jsonl')}
    stages = {r['id']: r['stages'][0]['indices'] for r in read_lines(tmp_path / 'qa' / 'stages.jsonl')}
    assert len(records) == len(read_lines(tmp_path / 'qa' / 'predictions.jsonl')) == 5
    for n, s in enumerate(samples):
        assert stages[s['id']] == qa[n].tolist()
        if not s['is_mcq']:
            assert records[s['id']] == source_records[s['id']] and records[s['id']]['answer'] == base[s['id']]
    note = json.loads((tmp_path / 'qa' / 'reused.json').read_text())
    assert note['rows'] == 2 and note['config'] == 'mean_q_t'


# ------------------------------------------------------------------ script

def _bash():
    return shutil.which('bash') or pytest.skip('bash not available')


def test_script_dry_run_measures_once_and_reuses_the_open_answers(tmp_path):
    assert subprocess.run([_bash(), '-n', str(SCRIPT)]).returncode == 0
    assert b'\r' not in SCRIPT.read_bytes()
    log, home = tmp_path / 'calls.log', tmp_path / 'home'
    _fake_bin(tmp_path / 'bin', log)
    fake = '''#!/usr/bin/env bash
echo "python $*" >> "%s"
if [ "$1" = "-c" ] || [ "$1" = "--version" ]; then exit 0; fi
cmd="$3"; out=""; cfg=""
while [ $# -gt 0 ]; do case "$1" in --out) out="$2";; --config) cfg="$2";; esac; shift; done
if [ "$cmd" = question-mean ]; then mkdir -p "$out"; echo {} > "$out/run.json"; echo {} > "$out/ref_meta_mean.json"; fi
if [ "$cmd" = select ]; then mkdir -p "$out"; echo x > "$out/$cfg.npz"; echo {} > "$out/${cfg}_stats.json"; fi
''' % log.as_posix()
    (tmp_path / 'bin' / 'python').write_text(fake, encoding='utf-8', newline='\n')
    (tmp_path / 'bin' / 'git').write_text('#!/usr/bin/env bash\nif [ "$1" = clone ]; then d="${@: -1}"; mkdir -p "$d/drivelmm_o1_select"; touch "$d/drivelmm_o1_select/question_mean.py"; fi\n',
                                          encoding='utf-8', newline='\n')
    home.mkdir()
    msys = lambda p: re.sub(r'^([A-Za-z]):', lambda m: '/' + m.group(1).lower(), p.as_posix())
    env = dict(os.environ, CONDA_BIN=msys(tmp_path / 'bin'), HOME=msys(home))
    for name in ('CONFIGS', 'LIMIT', 'OUT_HOME', 'SEL_DIR', 'ATTN_DIR'):
        env.pop(name, None)

    def go(**extra):
        log.write_text('')
        result = subprocess.run([_bash(), str(SCRIPT)], env=dict(env, **extra), capture_output=True, text=True, encoding='utf-8')
        assert result.returncode == 0, result.stdout + result.stderr
        return [c for c in log.read_text().splitlines() if c.startswith('python -m')]

    calls = go()
    assert [c.split()[3] for c in calls] == ['question-mean', 'select', 'select', 'generate', 'acc', 'generate', 'acc']
    assert '--batch-size 4' in calls[0] and '/my_drivelmmo1/attention_4090_mean' in calls[0]
    first, second = calls[3], calls[5]
    assert '--config qcts_mean_q_76' in first and '--reuse-open' not in first and '--batch-size 8' in first
    assert '--config qcts_mean_qa_76' in second and second.rstrip().endswith('/my_drivelmmo1/outputs_quality/qcts_mean_q_76')
    assert '--limit' not in ' '.join(calls)
    out = home / 'my_drivelmmo1' / 'outputs_quality'
    assert (out / 'qcts_mean_qa_76' / 'qcts_mean_qa_76_stats.json').exists()
    assert [c.split()[3] for c in go()] == ['generate', 'acc', 'generate', 'acc']      # a second submit measures and selects nothing
    smoke = go(LIMIT='10')
    assert all('outputs_quality_smoke10' in c for c in smoke) and '--limit 10' in smoke[0] and '--partial' in smoke[1]
