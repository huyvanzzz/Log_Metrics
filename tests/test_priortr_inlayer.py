"""CPU-only tests for the isolated internvl_priortr_inlayer package."""
import pytest

from internvl_priortr_inlayer.config import (
    METRICS,
    build_dual_schedule,
    config_name,
    validate_options,
)


def test_validate_options_enforces_inlayer_bounds():
    assert validate_options([0, 10, 22], 64, 8) == ([0, 10, 22], 64, 8)
    for bad in ([], [23], [24], [-1], [2, 2], [True], ['10']):
        with pytest.raises(ValueError):
            validate_options(bad, 64, 8)
    for bad_k in (0, 1537, 64.0, True):
        with pytest.raises(ValueError):
            validate_options([2], bad_k, 8)
    with pytest.raises(ValueError):
        validate_options([2], 64, 0)
    assert config_name('priortr_s', 10, 64) == 'priortr_s_layer_10_top_0064'
    assert config_name('posterior_p', 2, 32) == 'posterior_p_layer_02_top_0032'


def test_build_dual_schedule_assigns_full_layers_per_metric():
    sched = build_dual_schedule({'priortr_s': [2, 10, 16], 'posterior_p': [2, 10, 16]})
    assert sched['mode'] == 'dual_metric_inlayer'
    assert sched['assignments'] == [
        {'rank': 0, 'metric': 'priortr_s', 'layers': [2, 10, 16]},
        {'rank': 1, 'metric': 'posterior_p', 'layers': [2, 10, 16]},
    ]
    # Single metric remaining on resume still preserves metric ownership
    partial = build_dual_schedule({'priortr_s': [], 'posterior_p': [16]})
    assert partial['assignments'] == [{'rank': 1, 'metric': 'posterior_p', 'layers': [16]}]
    assert build_dual_schedule({'priortr_s': [], 'posterior_p': []}) == {'mode': 'empty', 'assignments': []}
    assert METRICS == ('priortr_s', 'posterior_p')
