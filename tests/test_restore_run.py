"""scripts/restore_run.py: a lost run is rebuilt from the Drive backup and generation carries on to exactly the result of an uninterrupted run."""
import glob
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from drivelmm_o1.monitor import ResourceMonitor
from drivelmm_o1.runner import Engine, ImageSource, run
from tests.conftest import make_samples

SCRIPTS = Path(__file__).parents[1] / 'scripts'


def _module(name, monkeypatch=None, **env):
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    spec = importlib.util.spec_from_file_location(name + '_under_test', SCRIPTS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    if monkeypatch:
        monkeypatch.setattr(sys, 'argv', [f'{name}.py', 'full', '0.001'])
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def restore_module():
    return _module('restore_run')


def _setup(tiny_model, tokenizer, tmp_path, count=6):
    model, capture = tiny_model
    samples = make_samples(tmp_path / 'img', count=count, frames=2)
    engine = Engine(model, tokenizer, capture=capture, device='cpu', max_new_tokens=4, min_new_tokens=2)
    source = ImageSource(tmp_path / 'img', samples, 'cpu', dtype=torch.float32, size=56)
    return engine, source, samples


def _go(engine, source, samples, out, **kwargs):
    monitor = ResourceMonitor([out.parent]).start()
    try:
        return run(engine, source, samples, out, 1, monitor, log=lambda *_: None, **kwargs)
    finally:
        monitor.stop()


def _backup_of(monkeypatch, run_dir, drive, tmp_path):
    """One pass of the real backup script over a (stopped) run folder."""
    backup = _module('vm_backup', monkeypatch, BACKUP_SRC=run_dir, BACKUP_DST=drive, BACKUP_EXIT=tmp_path / 'none.exit', BACKUP_LOG=tmp_path / 'none.log')
    (Path(drive) / 'attn_chunks').mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / 'samples.json').write_text(json.dumps([s['id'] for s in SAMPLES_OF[str(run_dir)]]))
    backup.once(set())
    return backup


SAMPLES_OF = {}


def _interrupted(engine, source, samples, tmp_path, monkeypatch, batches=3):
    part = tmp_path / 'part'
    _go(engine, source, samples, part, max_batches=batches)
    SAMPLES_OF[str(part)] = samples
    drive = tmp_path / 'drive'
    _backup_of(monkeypatch, part, drive, tmp_path)
    return part, drive


def test_restored_run_finishes_like_an_uninterrupted_one(tiny_model, tokenizer, tmp_path, monkeypatch, restore_module):
    engine, source, samples = _setup(tiny_model, tokenizer, tmp_path)
    whole = _go(engine, source, samples, tmp_path / 'whole')
    part, drive = _interrupted(engine, source, samples, tmp_path, monkeypatch)
    shutil.rmtree(part)                                                   # the runtime is gone
    report = restore_module.restore(drive, tmp_path / 'new', log=lambda *_: None)
    assert report['restored'] == 3 and report['remaining'] == 3 and not report['warnings']
    resumed = _go(engine, source, samples, tmp_path / 'new')
    assert resumed.answers() == whole.answers()
    for name in ('attn_last', 'attn_mean'):
        assert np.array_equal(np.load(tmp_path / 'new' / f'{name}.npy'), np.load(tmp_path / 'whole' / f'{name}.npy'))


def test_a_prediction_without_attention_is_generated_again(tiny_model, tokenizer, tmp_path, monkeypatch, restore_module):
    engine, source, samples = _setup(tiny_model, tokenizer, tmp_path)
    whole = _go(engine, source, samples, tmp_path / 'whole')
    part, drive = _interrupted(engine, source, samples, tmp_path, monkeypatch)
    os.remove(sorted(glob.glob(str(drive / 'attn_chunks' / 'rows_*.npz')))[0])        # the chunk never reached Drive
    report = restore_module.restore(drive, tmp_path / 'new', log=lambda *_: None)
    assert report['restored'] == 0 and len(report['dropped_without_attention']) == 3
    assert _go(engine, source, samples, tmp_path / 'new').answers() == whole.answers()


def test_a_truncated_chunk_is_skipped(tiny_model, tokenizer, tmp_path, monkeypatch, restore_module):
    engine, source, samples = _setup(tiny_model, tokenizer, tmp_path)
    part, drive = _interrupted(engine, source, samples, tmp_path, monkeypatch)
    chunk = Path(sorted(glob.glob(str(drive / 'attn_chunks' / 'rows_*.npz')))[0])
    chunk.write_bytes(chunk.read_bytes()[:200])                                      # half uploaded
    report = restore_module.restore(drive, tmp_path / 'new', log=lambda *_: None)
    assert report['chunks_skipped'] and report['restored'] == 0 and any('skipped' in w for w in report['warnings'])


def test_a_non_finite_chunk_is_skipped(tiny_model, tokenizer, tmp_path, monkeypatch, restore_module):
    engine, source, samples = _setup(tiny_model, tokenizer, tmp_path)
    part, drive = _interrupted(engine, source, samples, tmp_path, monkeypatch)
    chunk = Path(sorted(glob.glob(str(drive / 'attn_chunks' / 'rows_*.npz')))[0])
    with np.load(chunk) as data:
        contents = {k: data[k] for k in data.files}
    contents['last'][0, 0, 0] = np.nan
    np.savez(chunk, **contents)
    report = restore_module.restore(drive, tmp_path / 'new', log=lambda *_: None)
    assert report['restored'] == 0 and 'non-finite' in report['chunks_skipped'][0][1]


def test_a_cut_last_line_is_ignored_but_a_broken_middle_line_is_an_error(tiny_model, tokenizer, tmp_path, monkeypatch, restore_module):
    engine, source, samples = _setup(tiny_model, tokenizer, tmp_path)
    part, drive = _interrupted(engine, source, samples, tmp_path, monkeypatch)
    path = drive / 'predictions.jsonl'
    good = path.read_bytes()
    path.write_bytes(good + b'{"row": 5, "id": "x", "ans')
    report = restore_module.restore(drive, tmp_path / 'new', log=lambda *_: None)
    assert report['restored'] == 3 and any('cut off' in w for w in report['warnings'])
    first, rest = good.split(b'\n', 1)
    path.write_bytes(first[:20] + b'\n' + rest)
    with pytest.raises(restore_module.RestoreError, match='not valid JSON'):
        restore_module.restore(drive, tmp_path / 'other', log=lambda *_: None)


def test_it_refuses_to_write_into_an_existing_run(tiny_model, tokenizer, tmp_path, monkeypatch, restore_module):
    engine, source, samples = _setup(tiny_model, tokenizer, tmp_path)
    part, drive = _interrupted(engine, source, samples, tmp_path, monkeypatch)
    before = (part / 'predictions.jsonl').read_bytes()
    with pytest.raises(restore_module.RestoreError, match='already holds a run'):
        restore_module.restore(drive, part, log=lambda *_: None)
    assert (part / 'predictions.jsonl').read_bytes() == before


def test_report_only_writes_nothing(tiny_model, tokenizer, tmp_path, monkeypatch, restore_module):
    engine, source, samples = _setup(tiny_model, tokenizer, tmp_path)
    part, drive = _interrupted(engine, source, samples, tmp_path, monkeypatch)
    report = restore_module.restore(drive, tmp_path / 'never', report_only=True, log=lambda *_: None)
    assert report['restored'] == 3 and not (tmp_path / 'never').exists()


def test_shape_that_does_not_match_run_json_is_not_used(tiny_model, tokenizer, tmp_path, monkeypatch, restore_module):
    engine, source, samples = _setup(tiny_model, tokenizer, tmp_path)
    part, drive = _interrupted(engine, source, samples, tmp_path, monkeypatch)
    meta = json.loads((drive / 'run.json').read_text())
    meta['image_tokens'] += 1
    (drive / 'run.json').write_text(json.dumps(meta))
    report = restore_module.restore(drive, tmp_path / 'new', log=lambda *_: None)
    assert report['restored'] == 0 and 'shape' in report['chunks_skipped'][0][1]


def test_compare_with_a_live_run_is_bit_equal_and_catches_a_difference(tiny_model, tokenizer, tmp_path, monkeypatch, restore_module):
    engine, source, samples = _setup(tiny_model, tokenizer, tmp_path)
    part, drive = _interrupted(engine, source, samples, tmp_path, monkeypatch)        # `part` plays the run that is still going
    report = restore_module.restore(drive, tmp_path / 'scratch', compare_with=part, log=lambda *_: None)
    assert report['compare'] == dict(rows_compared=3, attention_differs=0, prediction_differs=0)
    live = np.load(part / 'attn_last.npy', mmap_mode='r+')
    row = json.loads((part / 'predictions.jsonl').read_text().splitlines()[0])['row']
    live[row, 0, 0] += 1
    live.flush()
    report = restore_module.restore(drive, tmp_path / 'scratch2', compare_with=part, log=lambda *_: None)
    assert report['compare']['attention_differs'] == 1
    assert restore_module.main(['--drive', str(drive), '--out', str(tmp_path / 'scratch3'), '--compare-with', str(part)]) == 3
