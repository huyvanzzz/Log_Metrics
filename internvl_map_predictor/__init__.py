"""Full online MAP (arXiv:2608.06411v2, Eq. 1-4) package for InternVL2.5-2B."""

from .config import (
    ADAPTER_REPO,
    ADAPTER_REVISION,
    BENCH_BATCH_SIZE,
    EVAL_SPECS,
    EXTRACT_BATCH_SIZE,
    EXTRACT_CHUNK_SIZE,
    LAYERS,
    PREDICTOR_CFG,
    REFERENCE_QUESTION,
    SCHEMA,
    SPLIT_CFG,
    TRAIN_CFG,
    VISUAL,
    validate_eval_specs,
)
from .e1_split import E1_RATES, E1_SPLIT, E1_TRAIN_50_SHA256, make_e1_nested_split
from .runtime import (
    build_report,
    prepare_map_predictor_run,
    run_benchmark_and_score,
    run_extract_and_qcts,
    run_train_and_select,
)

__all__ = [
    'ADAPTER_REPO',
    'ADAPTER_REVISION',
    'BENCH_BATCH_SIZE',
    'E1_RATES',
    'E1_SPLIT',
    'E1_TRAIN_50_SHA256',
    'EVAL_SPECS',
    'EXTRACT_BATCH_SIZE',
    'EXTRACT_CHUNK_SIZE',
    'LAYERS',
    'PREDICTOR_CFG',
    'REFERENCE_QUESTION',
    'SCHEMA',
    'SPLIT_CFG',
    'TRAIN_CFG',
    'VISUAL',
    'make_e1_nested_split',
    'validate_eval_specs',
    'prepare_map_predictor_run',
    'run_extract_and_qcts',
    'run_train_and_select',
    'run_benchmark_and_score',
    'build_report',
]
