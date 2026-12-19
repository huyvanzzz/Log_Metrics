"""The one-time LoRA merge (fp32 per module -> weight dtype): same function as the unmerged model, nothing of LoRA left, every guard fires."""
import pytest
import torch

from drivelmm_o1 import merge
from drivelmm_o1.model import load_model

IDS = torch.randint(3, 1000, (1, 24), generator=torch.Generator().manual_seed(3))


def _logits(model):
    """Logits of the LAST position (the merged model's head only computes that one; see model.LastPositionHead)."""
    return model.language_model(input_ids=IDS, use_cache=False).logits.float()[:, -1]


def test_merged_fp32_logits_equal_the_unmerged_model(tiny_model, tiny_unmerged):
    merged, _ = tiny_model
    assert torch.allclose(_logits(merged), _logits(tiny_unmerged), atol=1e-4)
    # the comparison is meaningful: every adapter of this checkpoint is non-trivial (conftest gives lora_B a random value)
    assert all(float(m.lora_B['default'].weight.abs().max()) > 0 for _, m in merge.adapted_modules(tiny_unmerged.language_model))


def test_nothing_of_lora_is_left_and_the_counts_add_up(tiny_model, tiny_unmerged):
    merged, _ = tiny_model
    report = merged.merge_report
    assert not [n for n, _ in merged.language_model.named_parameters() if 'lora' in n]
    assert not merge.adapted_modules(merged.language_model)
    assert report['modules'] == 5 * 3                                           # 5 targets x 3 tiny layers
    total = lambda m: sum(p.numel() for p in m.language_model.parameters())
    assert total(merged) == total(tiny_unmerged) - report['lora_parameters'] == report['parameters_after']
    assert all(torch.isfinite(p).all() for p in merged.language_model.parameters())


def test_report_has_everything_to_look_at(tiny_model):
    report = tiny_model[0].merge_report
    for key in ('method', 'modules', 'weight_dtype', 'oracle_relative_error_max', 'probe_tokens', 'logit_max_abs_diff',
                'logit_mean_abs_diff', 'logit_reference_mean_abs', 'top1_agreement', 'seconds'):
        assert key in report, key
    assert report['top1_agreement'] == 1.0 and report['logit_max_abs_diff'] < 1e-4 and report['oracle_relative_error_max'] < 1e-4
    assert 'LoRA merged' in merge.format_report(report)


def test_bf16_merge_stays_close_and_keeps_the_dtype(tiny_checkpoint):
    """Production dtype: one rounding of W + s*B@A to bf16. The logits move by bf16 noise only."""
    probe = torch.randint(3, 1000, (1, 32), generator=torch.Generator().manual_seed(5))
    unmerged = load_model(tiny_checkpoint, device='cpu', dtype=torch.bfloat16, merge=False)
    merged = load_model(tiny_checkpoint, device='cpu', dtype=torch.bfloat16, probe_ids=probe)
    assert {p.dtype for p in merged.language_model.parameters()} == {torch.bfloat16}
    reference = _logits(unmerged)
    assert torch.isfinite(_logits(merged)).all()
    assert float((_logits(merged) - reference).abs().max()) < 0.05      # measured ~0.009 here; the adapters themselves move the logits by ~0.8
    assert merged.merge_report['top1_agreement'] >= 0.9, merged.merge_report


def test_non_finite_adapter_is_an_error(tiny_checkpoint):
    model = load_model(tiny_checkpoint, device='cpu', dtype=torch.float32, merge=False)
    _, module = merge.adapted_modules(model.language_model)[2]
    module.lora_A['default'].weight.data[0, 0] = float('nan')
    with pytest.raises(FloatingPointError):
        merge.merge_lora(model)


def test_disagreement_with_the_peft_oracle_is_an_error(tiny_checkpoint, monkeypatch):
    from peft.tuners.lora.layer import Linear
    original = Linear.get_delta_weight
    monkeypatch.setattr(Linear, 'get_delta_weight', lambda self, adapter: original(self, adapter) * 1.5)
    model = load_model(tiny_checkpoint, device='cpu', dtype=torch.float32, merge=False)
    with pytest.raises(ValueError, match='disagrees with peft'):
        merge.merge_lora(model)


def test_a_merge_that_changes_the_predictions_is_refused(tiny_checkpoint, monkeypatch):
    """Simulates a broken merge: the weights written back are garbage, so the before/after probe must stop the run."""
    model = load_model(tiny_checkpoint, device='cpu', dtype=torch.float32, merge=False)
    real_copy = torch.Tensor.copy_
    monkeypatch.setattr(torch.Tensor, 'copy_', lambda self, src, *a, **k: real_copy(self, torch.randn_like(src) * 3, *a, **k))
    with pytest.raises(ValueError, match='top-1 agreement'):
        merge.merge_lora(model, torch.randint(3, 1000, (1, 64), generator=torch.Generator().manual_seed(1)))


def test_merging_twice_or_without_adapters_is_an_error(tiny_checkpoint):
    model = load_model(tiny_checkpoint, device='cpu', dtype=torch.float32)       # already merged by load_model
    with pytest.raises(ValueError, match='no LoRA modules'):
        merge.merge_lora(model)


def test_probe_comes_from_real_questions_and_is_bounded(tokenizer):
    samples = [dict(question=f'What is the status of object {i}? ' + 'near the ego vehicle ' * 20) for i in range(8)]
    ids = merge.make_probe(tokenizer, samples, max_tokens=50)
    assert ids.shape == (1, 50)
    with pytest.raises(ValueError, match='too short'):
        merge.make_probe(tokenizer, [dict(question='hi')])
