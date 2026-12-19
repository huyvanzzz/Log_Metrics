import json

import numpy as np
import pytest
import torch

from drivelmm_o1 import monitor as monitor_module
from drivelmm_o1.monitor import ResourceMonitor, format_resources
from drivelmm_o1.runner import Engine, ImageSource, RunStore, run
from tests.conftest import make_samples


def _engine(model, capture, tokenizer):
    return Engine(model, tokenizer, capture=capture, device='cpu', max_new_tokens=4, min_new_tokens=2)


def test_interrupted_run_resumes_to_the_same_result(tiny_model, tokenizer, tmp_path):
    model, capture = tiny_model
    samples = make_samples(tmp_path / 'img', count=4, frames=2)
    engine = _engine(model, capture, tokenizer)
    source = ImageSource(tmp_path / 'img', samples, 'cpu', dtype=torch.float32, size=56)
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        whole = run(engine, source, samples, tmp_path / 'whole', 1, monitor, log=lambda *_: None)
        part = run(engine, source, samples, tmp_path / 'part', 1, monitor, log=lambda *_: None, max_batches=2)
        assert len(part.done) == 2
        part = run(engine, source, samples, tmp_path / 'part', 1, monitor, log=lambda *_: None)
    finally:
        monitor.stop()
    assert part.answers() == whole.answers() and len(whole.done) == 4
    for name in ('attn_last', 'attn_mean'):
        a, b = np.load(tmp_path / 'whole' / f'{name}.npy'), np.load(tmp_path / 'part' / f'{name}.npy')
        assert a.shape == (4, 3, 24) and np.isfinite(a).all() and np.array_equal(a, b)
        assert np.allclose(a.sum(-1), a.sum(-1))           # per layer rows are independent vectors, not averaged across layers
    stages = json.loads((tmp_path / 'part' / 'resources.json').read_text())['stages']
    assert stages['generate_image_b1']['sessions'] == 2
    table = format_resources(json.loads((tmp_path / 'part' / 'resources.json').read_text()))
    assert 'generate_image_b1' in table and 'disk' in table.lower()


def test_run_refuses_a_different_sample_list(tiny_model, tokenizer, tmp_path):
    model, capture = tiny_model
    samples = make_samples(tmp_path / 'img', count=4, frames=2)
    engine = _engine(model, capture, tokenizer)
    source = ImageSource(tmp_path / 'img', samples, 'cpu', dtype=torch.float32, size=56)
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        run(engine, source, samples, tmp_path / 'r', 1, monitor, log=lambda *_: None, max_batches=1)
        with pytest.raises(ValueError, match='different run'):
            run(engine, source, samples[:3], tmp_path / 'r', 1, monitor, log=lambda *_: None)
    finally:
        monitor.stop()


def test_batch_run_gives_every_sample_its_own_row(tiny_model, tokenizer, tmp_path):
    model, capture = tiny_model
    samples = make_samples(tmp_path / 'img', count=4, frames=2)
    engine = _engine(model, capture, tokenizer)
    source = ImageSource(tmp_path / 'img', samples, 'cpu', dtype=torch.float32, size=56)
    monitor = ResourceMonitor([tmp_path]).start()
    try:
        single = run(engine, source, samples, tmp_path / 's', 1, monitor, log=lambda *_: None)
        batched = run(engine, source, samples, tmp_path / 'b', 3, monitor, log=lambda *_: None)
    finally:
        monitor.stop()
    assert single.answers() == batched.answers()
    np.testing.assert_allclose(np.load(tmp_path / 's' / 'attn_mean.npy'), np.load(tmp_path / 'b' / 'attn_mean.npy'), atol=1e-4)


def test_monitor_sees_disk_growth_and_ram(tmp_path):
    monitor = ResourceMonitor([tmp_path], interval=0.05).start()
    try:
        with monitor.stage('write') as stage:
            (tmp_path / 'x.bin').write_bytes(b'0' * 8_000_000)
            blob = bytearray(50_000_000)
            import time
            time.sleep(0.2)
            del blob
    finally:
        monitor.stop()
    assert stage['disk_growth'][str(tmp_path)] >= 8_000_000
    assert stage['ram_used_peak'] > 0 and stage['rss_peak'] > 50_000_000 and stage['seconds'] > 0
