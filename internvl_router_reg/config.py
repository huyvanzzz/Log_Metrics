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


# Optional loss weighting toward heavy degradation: w = 1 + alpha * d per (row, K). 0 = the unweighted losses, bit for bit.
WEIGHT_ALPHA = 0.0
# Router input resolutions to train. The first entry is the prepared POOL (pooled.npy); 1 (all 256 cells per camera) is read
# directly from the mounted projected cache. With more than one, each loss keeps the pool with the lowest weighted val MSE.
ROUTER_POOLS = (2,)
POOL1_MICRO_BATCH = 32        # POOL=1 micro-batch; gradients are accumulated to the recipe batch size
POOL1_EVAL_BATCH = 32
EVAL_BATCH = 128


def validate_weight_alpha(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError('WEIGHT_ALPHA must be a finite number >= 0')
    return float(value)


def validate_router_pools(pools, prepared_pool):
    pools = tuple(pools) if isinstance(pools, (list, tuple)) else None
    if (not pools or any(type(p) is not int for p in pools) or len(set(pools)) != len(pools) or pools[0] != prepared_pool
            or any(p != 1 for p in pools[1:]) or prepared_pool == 1 and len(pools) > 1):
        raise ValueError(f'ROUTER_POOLS must start with the prepared POOL ({prepared_pool}); the only other allowed entry is 1')
    return pools


def variant(loss, pool):
    return f'{loss}_pool{pool}'


def micro_batch(pool, batch_size):
    return min(POOL1_MICRO_BATCH, batch_size) if pool == 1 else batch_size


def eval_batch(pool):
    return POOL1_EVAL_BATCH if pool == 1 else EVAL_BATCH
