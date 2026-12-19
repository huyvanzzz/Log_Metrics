"""SDPA == eager, the attention export == eager `output_attentions`, batch == single, cache mode == image mode (tiny model, fp32, CPU)."""
import numpy as np
import pytest
import torch

from drivelmm_o1 import attention
from drivelmm_o1.images import load_pixel_values
from drivelmm_o1.runner import CacheSource, Engine, ImageSource
from drivelmm_o1.remote import modeling_internlm2 as internlm2
from tests.conftest import make_samples


@pytest.fixture(scope='module')
def setup(tiny_model, tokenizer, tmp_path_factory):
    model, capture = tiny_model
    root = tmp_path_factory.mktemp('images')
    samples = make_samples(root, count=4, frames=2)
    engine = Engine(model, tokenizer, capture=capture, device='cpu', max_new_tokens=6, min_new_tokens=6)
    return model, capture, engine, samples, root


def _eager_reference(model, engine, entry, visual):
    """Run the unpatched eager attention class on the same inputs and return per-layer probabilities."""
    layers = attention._find_layers(model.language_model)
    patched = [layer.attention.forward for layer in layers]
    for layer in layers:
        del layer.attention.forward            # back to the class's original eager forward
    try:
        ids = torch.tensor([entry['ids']])
        embeds = model.language_model.get_input_embeddings()(ids)
        feats = model.extract_feature(visual['pixel_values'])
        embeds[ids == model.img_context_token_id] = feats.reshape(-1, feats.shape[-1])
        out = model(pixel_values=None, input_ids=None) if False else model.language_model(
            inputs_embeds=embeds, attention_mask=torch.ones_like(ids), output_attentions=True, use_cache=False, return_dict=True)
        return out.logits, out.attentions
    finally:
        for layer, forward in zip(layers, patched):
            layer.attention.forward = forward


def test_sdpa_logits_and_export_match_eager(setup):
    model, capture, engine, samples, root = setup
    source = ImageSource(root, samples, 'cpu', dtype=torch.float32, size=56)
    entry = engine.encode(samples[0])
    visual = source.visual([entry])
    logits_eager, attentions = _eager_reference(model, engine, entry, visual)

    ids = torch.tensor([entry['ids']])
    embeds = model.language_model.get_input_embeddings()(ids)
    feats = model.extract_feature(visual['pixel_values'])
    embeds[ids == model.img_context_token_id] = feats.reshape(-1, feats.shape[-1])
    capture.arm([entry['span']['text_start']], [torch.arange(entry['span']['image_start'], entry['span']['image_end'])])
    logits = model.language_model(inputs_embeds=embeds, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True).logits
    last, mean = capture.disarm()
    assert torch.allclose(logits, logits_eager, atol=1e-4, rtol=1e-4)

    image = slice(entry['span']['image_start'], entry['span']['image_end'])
    start = entry['span']['text_start']
    for layer, probs in enumerate(attentions):                      # probs [1, H, Q, K]
        expected_last = probs[0, :, -1, image].mean(0)
        expected_mean = probs[0, :, start:, image].mean(1).mean(0)
        assert torch.allclose(last[0, layer], expected_last, atol=1e-5), layer
        assert torch.allclose(mean[0, layer], expected_mean, atol=1e-5), layer
    assert last.shape == (1, 3, 24)


def test_batch_with_left_padding_matches_single(setup):
    model, capture, engine, samples, root = setup
    source = ImageSource(root, samples, 'cpu', dtype=torch.float32, size=56)
    entries = engine.encode_all(samples[:3])
    assert len({len(e['ids']) for e in entries}) > 1, 'test needs different prompt lengths'
    batched = engine.generate(entries, source.visual(entries))
    for entry, together in zip(entries, batched):
        alone = engine.generate([entry], source.visual([entry]))[0]
        assert alone['answer'] == together['answer'] and alone['new_tokens'] == together['new_tokens']
        np.testing.assert_allclose(alone['attn_last'], together['attn_last'], atol=1e-4)
        np.testing.assert_allclose(alone['attn_mean'], together['attn_mean'], atol=1e-4)


def test_cache_mode_equals_image_mode(setup, tmp_path):
    model, capture, engine, samples, root = setup
    from drivelmm_o1.vision_cache.cache import FeatureStore
    source = ImageSource(root, samples, 'cpu', dtype=torch.float32, size=56)
    entries = engine.encode_all(samples[:2])
    direct = engine.generate(entries, source.visual(entries))

    class Store:                      # same features the ViT produces, round-tripped through fp32 numpy like the on-disk path
        def get(self, frame):
            sample = next(s for s in samples if s['frame'] == frame)
            return model.extract_feature(load_pixel_values([root / p for p in sample['images']], 56))[0:6].detach().numpy().reshape(-1, 64)
    cached = engine.generate(entries, CacheSource(Store(), 'cpu', dtype=torch.float32, tokens_per_view=4).visual(entries))
    for a, b in zip(direct, cached):
        assert a['answer'] == b['answer'] and a['new_tokens'] == b['new_tokens']
        np.testing.assert_allclose(a['attn_last'], b['attn_last'], atol=1e-5)
        np.testing.assert_allclose(a['attn_mean'], b['attn_mean'], atol=1e-5)


def test_capture_requires_every_layer(setup):
    _, capture, _, _, _ = setup
    capture.arm([0], [torch.arange(24)])
    with pytest.raises(RuntimeError, match='not recorded'):
        capture.disarm()
