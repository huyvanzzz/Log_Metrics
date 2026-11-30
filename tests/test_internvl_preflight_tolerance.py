import pytest
import torch

from internvl_benchmark.preflight import _assert_close


def test_fp16_logit_tolerance_accepts_reported_difference():
    metrics = _assert_close(torch.tensor([0.0625]), torch.tensor([0.0]), 'eager/SDPA')
    assert metrics['max_abs'] == 0.0625


def test_logit_tolerance_still_rejects_large_difference():
    with pytest.raises(RuntimeError, match='failed numerical parity'):
        _assert_close(torch.tensor([0.2]), torch.tensor([0.0]), 'eager/SDPA')


def test_logit_tolerance_rejects_nan():
    with pytest.raises(RuntimeError, match='failed numerical parity'):
        _assert_close(torch.tensor([float('nan')]), torch.tensor([0.0]), 'eager/SDPA')
