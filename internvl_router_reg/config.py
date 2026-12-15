"""Torch-free constants and validation for the curve-regression router."""
import math
from internvl_router.config import K_VALUES

SCHEMA = 'internvl-router-reg-v1'

# One loss per GPU: soft-label BCE on GPU0, MSE on GPU1. Both regress the 7 degradation values d_k = 1 - min(exp(-dNLL_k), 1).
LOSSES = ('soft_bce', 'mse')
RANK = {'soft_bce': 0, 'mse': 1}
OUTPUTS = len(K_VALUES)

TARGET_MEAN_K = 64
# lambda is the price of one TFLOP of LLM prefill in units of (1 - degradation); it is found by bisection, never guessed.
LAMBDA_BOUNDS = (1e-6, 1e3)
LAMBDA_ITERATIONS = 80
SWEEP_LAMBDAS = tuple(math.exp(v) for v in [math.log(1e-4) + i * (math.log(10.0) - math.log(1e-4)) / 39 for i in range(40)])


def validate_target_mean_k(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) \
            or not K_VALUES[0] <= value <= K_VALUES[-1]:
        raise ValueError(f'TARGET_MEAN_K must be a number between {K_VALUES[0]} and {K_VALUES[-1]}')
    return float(value)
