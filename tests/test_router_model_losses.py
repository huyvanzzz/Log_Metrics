import numpy as np
import pytest
import torch
from internvl_router import losses
from internvl_router.model import Router, parameter_count

SMALL = dict(d_in=24, d_model=16, heads=4, ffn=32, layers=2, bottleneck=8, dropout=0.0)


def small(max_question=12, cells=4):
    torch.manual_seed(0)
    return Router(cells=cells, max_question=max_question, arch=SMALL).eval()


def inputs(batch=2, length=7, cells=4, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 6, cells, 24, generator=g), torch.randn(batch, length, 24, generator=g)


def test_output_shape_and_parameter_count():
    model = small()
    visual, question = inputs()
    out = model(visual, question, torch.ones(2, 7, dtype=torch.bool))
    assert out.shape == (2, 6) and torch.isfinite(out).all()
    assert parameter_count(model) == sum(p.numel() for p in model.parameters())


def test_padding_is_ignored_and_real_tokens_matter():
    model = small()
    visual, question = inputs()
    mask = torch.zeros(2, 7, dtype=torch.bool)
    mask[0, :3] = True
    mask[1, :] = True
    base = model(visual, question, mask)
    padded_q = torch.cat([question, torch.randn(2, 4, 24)], dim=1)
    padded_m = torch.cat([mask, torch.zeros(2, 4, dtype=torch.bool)], dim=1)
    assert torch.allclose(base, model(visual, padded_q, padded_m), atol=1e-6)
    trimmed = model(visual[:1], question[:1, :3], torch.ones(1, 3, dtype=torch.bool))
    assert torch.allclose(base[:1], trimmed, atol=1e-6)
    # Garbage in padded positions must not change the answer; changing a real token must.
    noisy = question.clone()
    noisy[0, 3:] += 100
    assert torch.allclose(base, model(visual, noisy, mask), atol=1e-6)
    noisy[0, 1] = torch.randn(24) * 3     # a constant shift would be removed by the input LayerNorm
    assert not torch.allclose(base[0], model(visual, noisy, mask)[0], atol=1e-4)


def test_geometry_is_enforced():
    model = small(max_question=5)
    visual, question = inputs(length=7)
    with pytest.raises(ValueError):
        model(visual, question, torch.ones(2, 7, dtype=torch.bool))
    with pytest.raises(ValueError):
        model(visual[:, :5], question[:, :5], torch.ones(2, 5, dtype=torch.bool))


def test_half_visual_input_is_accepted_in_fp32_graph():
    model = small()
    visual, question = inputs()
    out = model(visual.half(), question.half(), torch.ones(2, 7, dtype=torch.bool))
    assert out.dtype == torch.float32


def test_bce_matches_hand_computation():
    logits = torch.tensor([[2., -1., 0., 0., 0., 0.], [0., 0., 0., 0., 0., 3.]])
    classes = torch.tensor([1, 6])
    sig = lambda x: 1 / (1 + np.exp(-x))
    targets = np.array([[1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=float)
    p = sig(logits.numpy())
    expected = -(targets * np.log(p) + (1 - targets) * np.log(1 - p)).mean()
    assert float(losses.bce_loss(logits, classes)) == pytest.approx(expected, rel=1e-6)


def test_corn_uses_only_conditional_pairs_and_normalises_by_pair_count():
    logits = torch.tensor([[1., 2., 3., 4., 5., 6.], [-1., 0.5, 1., 0., 2., -2.], [0.3, 0.2, 0.1, 0.0, -0.1, -0.2]])
    classes = torch.tensor([0, 2, 6])
    sig = lambda x: 1 / (1 + np.exp(-x))
    pairs = []
    for row, c in enumerate(classes.tolist()):
        for j in range(6):
            if c >= j:                                   # task j trains on samples with class >= j
                pairs.append((row, j, 1.0 if c > j else 0.0))
    total = 0.0
    for row, j, t in pairs:
        p = sig(logits[row, j].item())
        total -= t * np.log(p) + (1 - t) * np.log(1 - p)
    assert len(pairs) == 1 + 3 + 7 - 1                   # 1 pair, 3 pairs, 6 pairs ... class 6 is member of all 6 tasks
    expected = total / len(pairs)
    assert float(losses.corn_loss(logits, classes)) == pytest.approx(expected, rel=1e-6)


def test_corn_skips_empty_tasks_and_is_finite_for_extreme_logits():
    logits = torch.tensor([[50., -50., 80., -80., 0., 0.]])
    value = losses.corn_loss(logits, torch.tensor([0]))      # only task 0 has members
    assert float(value) == pytest.approx(float(torch.nn.functional.softplus(torch.tensor(50.))), rel=1e-5)
    assert torch.isfinite(losses.corn_loss(logits, torch.tensor([6])))


def test_corn_differs_from_bce_and_gradients_flow():
    logits = torch.randn(8, 6, requires_grad=True)
    classes = torch.tensor([0, 1, 2, 3, 4, 5, 6, 3])
    a, b = losses.corn_loss(logits, classes), losses.bce_loss(logits, classes)
    assert not torch.isclose(a, b)
    (a + b).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_decoders_follow_the_documented_rules():
    logits = torch.tensor([[5., 5., 5., 5., 5., 5.], [-5., 5., 5., 5., 5., 5.], [5., 5., -5., 5., 5., 5.], [0., 0., 0., 0., 0., 0.]])
    # CORN: cumulative product must stay strictly above 0.5.
    assert losses.decode_corn(logits).tolist() == [6, 0, 2, 0]
    # BCE: count of sigmoids >= 0.5 (a hard 0 logit counts, an exact tie is included).
    assert losses.decode_bce(logits).tolist() == [6, 5, 5, 6]
    assert losses.decode('corn', logits, .5).tolist() == losses.decode_corn(logits).tolist()
    for name in ('corn', 'bce'):
        for t in (.3, .5, .7):
            assert losses.decode_numpy(name, logits.numpy(), t).tolist() == losses.decode(name, logits, t).tolist()
    with pytest.raises(ValueError):
        losses.loss_fn('mse')


def test_class_range_is_validated():
    with pytest.raises(ValueError):
        losses.bce_loss(torch.zeros(1, 6), torch.tensor([7]))
    with pytest.raises(ValueError):
        losses.corn_loss(torch.zeros(1, 6), torch.tensor([-1]))
