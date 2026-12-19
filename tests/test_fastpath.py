"""The two speed-ups (SDPA is_causal when nothing is padded, lm_head on the last position only) must not change what is generated."""
import numpy as np
import torch

from drivelmm_o1 import attention
from drivelmm_o1.model import LastPositionHead
from drivelmm_o1.runner import Engine, ImageSource
from tests.conftest import make_samples


def _generate(model, capture, tokenizer, tmp_path, count=1):
    samples = make_samples(tmp_path / 'img', count=count, frames=2)
    engine = Engine(model, tokenizer, capture=capture, device='cpu', max_new_tokens=6, min_new_tokens=3)
    source = ImageSource(tmp_path / 'img', samples, 'cpu', dtype=torch.float32, size=56)
    entries = engine.encode_all(samples)
    return engine.generate(entries, source.visual(entries))


def _same(a, b):
    assert [r['answer'] for r in a] == [r['answer'] for r in b]
    for x, y in zip(a, b):
        np.testing.assert_allclose(x['attn_last'], y['attn_last'], atol=1e-5)
        np.testing.assert_allclose(x['attn_mean'], y['attn_mean'], atol=1e-5)


def test_is_causal_path_matches_the_masked_path(tiny_model, tokenizer, tmp_path, monkeypatch):
    model, capture = tiny_model
    seen = []
    real = attention.set_unpadded
    monkeypatch.setattr(attention, 'set_unpadded', lambda lm, flag: (seen.append(flag), real(lm, flag))[1])
    fast = _generate(model, capture, tokenizer, tmp_path / 'a')
    assert seen[0] is True and seen[-1] is False                       # used for the unpadded batch, reset afterwards
    monkeypatch.setattr(attention, 'set_unpadded', lambda lm, flag: real(lm, False))
    masked = _generate(model, capture, tokenizer, tmp_path / 'b')
    _same(fast, masked)


def test_last_position_head_gives_the_same_tokens(tiny_model, tokenizer, tmp_path):
    model, capture = tiny_model
    head = model.language_model.output
    assert isinstance(head, LastPositionHead)
    patched = _generate(model, capture, tokenizer, tmp_path / 'a', count=2)
    model.language_model.output = head.head                           # the checkpoint's own full-sequence head
    try:
        original = _generate(model, capture, tokenizer, tmp_path / 'b', count=2)
    finally:
        model.language_model.output = head
    _same(patched, original)


def test_last_position_head_returns_only_the_last_row():
    head = LastPositionHead(torch.nn.Linear(8, 5))
    hidden = torch.randn(2, 7, 8)
    out = head(hidden)
    assert out.shape == (2, 1, 5)
    torch.testing.assert_close(out[:, 0], head.head(hidden)[:, -1])
