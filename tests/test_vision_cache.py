import numpy as np
import pytest
import torch

from drivelmm_o1.images import load_pixel_values
from drivelmm_o1.monitor import ResourceMonitor, environment
from drivelmm_o1.runner import CacheSource, Engine, ImageSource, run
from drivelmm_o1.vision_cache.build import build_cache
from drivelmm_o1.vision_cache.cache import FeatureStore
from drivelmm_o1.vision_cache.encoder import load_tower
from drivelmm_o1.files import read_json
from tests.conftest import make_samples


def test_tower_equals_the_models_own_extract_feature(tiny_checkpoint, tiny_model):
    model, _ = tiny_model
    tower = load_tower(tiny_checkpoint, dtype=torch.float32)
    pixels = torch.randn(6, 3, 56, 56)
    torch.testing.assert_close(tower(pixels), model.extract_feature(pixels), atol=1e-5, rtol=1e-5)


def test_tower_loading_is_strict(tiny_checkpoint, tmp_path):
    import json
    import shutil
    shutil.copytree(tiny_checkpoint, tmp_path / 'c')
    index_path = tmp_path / 'c' / 'model.safetensors.index.json'
    index = json.loads(index_path.read_text())
    index['weight_map'].pop(next(k for k in index['weight_map'] if k.startswith('vision_model.')))
    index_path.write_text(json.dumps(index))
    with pytest.raises(RuntimeError, match='differ from the tower'):
        load_tower(tmp_path / 'c')


def test_build_cache_resumes_and_matches_image_mode(tiny_checkpoint, tiny_model, tokenizer, tmp_path):
    model, capture = tiny_model
    samples = make_samples(tmp_path / 'img', count=4, frames=2)
    monitor = ResourceMonitor([tmp_path]).start()
    out = tmp_path / 'cache'
    try:
        store = build_cache(tiny_checkpoint, tmp_path / 'img', out, samples, monitor, device='cpu', compute_dtype=torch.float32,
                            stop_after=1, checkpoint_every=1, workers=1, log=lambda *_: None)
        assert not store.complete and len(store.done) == 1                      # interrupted: one of two frames
        store = build_cache(tiny_checkpoint, tmp_path / 'img', out, samples, monitor, device='cpu', compute_dtype=torch.float32,
                            checkpoint_every=1, workers=1, log=lambda *_: None)
    finally:
        monitor.stop()
    assert store.complete and FeatureStore.open(out, verify=True).manifest['shape'] == [2, 24, 64]
    assert all(s['absmax'] > 0 and not s['fp32_fallback'] for s in store.state['stats'].values())
    stages = read_json(out / 'resources.json')['stages']
    assert {'load_vision', 'build_cache', 'finalize_hash'} <= set(stages)
    assert stages['build_cache']['sessions'] == 2 and stages['build_cache']['disk_growth']

    # cache mode == image mode (fp32 cache here; the real cache is fp16, whose error is measured in the smoke run)
    engine = Engine(model, tokenizer, capture=capture, device='cpu', max_new_tokens=5, min_new_tokens=5)
    entries = engine.encode_all(samples[:2])
    direct = engine.generate(entries, ImageSource(tmp_path / 'img', samples, 'cpu', dtype=torch.float32, size=56).visual(entries))
    cached = engine.generate(entries, CacheSource(FeatureStore.open(out), 'cpu', dtype=torch.float32, tokens_per_view=4).visual(entries))
    for a, b in zip(direct, cached):
        assert a['answer'] == b['answer']
        np.testing.assert_allclose(a['attn_last'], b['attn_last'], atol=2e-3)   # fp16 round trip of the features


def test_fp16_overflow_falls_back_to_fp32():
    from drivelmm_o1.vision_cache.build import encode_frame

    class Tower(torch.nn.Module):
        def __init__(self, scale):
            super().__init__()
            self.scale = scale

        def forward(self, x):
            return x[:, :1, :1, :1].reshape(-1, 1, 1).expand(-1, 4, 8) * self.scale
    pixels = torch.ones(6, 3, 8, 8)
    out, fallback = encode_frame(Tower(float('inf')), Tower(1.0), pixels, 'cpu', torch.float16)
    assert fallback and out.dtype == torch.float16 and bool(torch.isfinite(out).all())
    with pytest.raises(FloatingPointError):
        encode_frame(Tower(float('inf')), None, pixels, 'cpu', torch.float16)
    with pytest.raises(FloatingPointError, match='overflow fp16'):
        encode_frame(Tower(1e6), Tower(1e6), pixels, 'cpu', torch.float32)


def test_cache_refuses_a_different_run(tmp_path):
    FeatureStore.create(tmp_path, ['a', 'b'], dict(model='x'), tokens=4, hidden=8)
    with pytest.raises(ValueError, match='different cache'):
        FeatureStore.create(tmp_path, ['a', 'c'], dict(model='x'), tokens=4, hidden=8)
    with pytest.raises(ValueError, match='incomplete'):
        FeatureStore.open(tmp_path)


def test_environment_reports_versions(tmp_path):
    info = environment([tmp_path])
    assert info['python'] and info['torch'] and info['transformers'] == '4.46.3' and info['ram_total'] > 0
