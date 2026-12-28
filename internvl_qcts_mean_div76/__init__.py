"""Oracle QCTS-mean_div76 (K=76, K0=57) 2-GPU benchmark reusing test_mean_attn_24layer.npy."""

from .runtime import (
    CONFIG_NAME,
    K,
    K0,
    SCHEMA,
    build_report,
    prepare_qcts_mean_div76_run,
    run_benchmark_and_score,
    run_ref_qcts_and_select,
)

__all__ = [
    'SCHEMA',
    'CONFIG_NAME',
    'K',
    'K0',
    'prepare_qcts_mean_div76_run',
    'run_ref_qcts_and_select',
    'run_benchmark_and_score',
    'build_report',
]
