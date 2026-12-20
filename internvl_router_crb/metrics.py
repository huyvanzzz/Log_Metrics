"""Same lambda sweep and per-split calibration as the four-router study."""
import numpy as np
from internvl_router.labels import degradation
from internvl_router_reg.metrics import curve_metrics, lambda_sweep, oracle_sweep, gain_vs_fixed
from internvl_router_reg.losses import predict_numpy
from . import BUDGET


def router_cost(variant, lengths):
    """Per-row matmul FLOPs with both attention matmuls counted for all positions."""
    length = np.asarray(lengths, np.float64)
    n = length + 1 + (96 if variant == 'E1' else 0)
    projections = length + (0 if variant == 'E0' else 96)
    heads = 2 if variant in ('E2', 'E3') else 1
    return (2 * projections * 2048 * 256 +
            2 * (8*n*256**2 + 4*n*n*256 + 4*n*256*512) +
            heads * 2 * (256*64 + 64*7))


def update_cost(flops, value):
    flops['router'] = float(value)
    flops['total'] = float(value + flops['llm'])
    flops['ratio_to_base'] = flops['total'] / flops['base_llm']


def evaluate(variant, logits, arrays, rows, sweep=False):
    delta = arrays['delta'][rows]
    truth = degradation(delta)
    pred = predict_numpy(logits)
    prompt = arrays['prompt_length'][rows]
    length = np.diff(arrays['q_offsets'])[rows]
    result = curve_metrics(pred, delta, prompt, length, cells=16, target_mean_k=BUDGET)
    cost = router_cost(variant, length).mean()
    update_cost(result['router']['flops'], cost)
    result['gain_vs_fixed_pct'] = gain_vs_fixed(result['router'], result['fixed_k'])
    z = logits.astype(np.float64)
    variance = np.square(truth - truth.mean()).sum()
    result.update(global_r2=float(1 - np.square(pred-truth).sum()/variance) if variance else None,
                  soft_bce=float(np.mean(np.logaddexp(0., z) - z * truth)),
                  mae=float(np.abs(pred - truth).mean()), r2=float(np.mean(result['r2_per_k'])))
    if sweep:
        result['sweep'] = lambda_sweep(pred, delta, prompt, length, cells=16)
        for point in result['sweep']:
            update_cost(point['flops'], cost)
        result['oracle_sweep'] = oracle_sweep(delta, prompt, length, cells=16)
    return result
