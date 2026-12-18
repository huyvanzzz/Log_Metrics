"""Same lambda sweep and per-split calibration as the four-router study."""
import numpy as np
from internvl_router.labels import degradation
from internvl_router_reg.metrics import curve_metrics, lambda_sweep, oracle_sweep, gain_vs_fixed
from internvl_router_reg.losses import predict_numpy
from . import ATTENTION, VISION, BUDGET


def router_cost(variant, lengths):
    """Per-row matmul FLOPs with both attention matmuls counted for all positions."""
    length = np.asarray(lengths, np.float64)
    total = np.zeros_like(length)
    width = 0
    if variant != 'E1':
        tokens = length + (384 if variant in VISION else 0)
        n = tokens + 1
        total += 2 * tokens * 2048 * 256
        total += 2 * (8*n*256**2 + 4*n*n*256 + 4*n*256*512)
        width += 256
    if variant in ATTENTION:
        total += 2 * 29 * 64
        width += 64
    return total + 2 * (width * 64 + 64 * 7)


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
    result = curve_metrics(pred, delta, prompt, length, cells=64, target_mean_k=BUDGET)
    cost = router_cost(variant, length).mean()
    update_cost(result['router']['flops'], cost)
    result['gain_vs_fixed_pct'] = gain_vs_fixed(result['router'], result['fixed_k'])
    z = logits.astype(np.float64)
    result.update(soft_bce=float(np.mean(np.logaddexp(0., z) - z * truth)),
                  mae=float(np.abs(pred - truth).mean()), r2=float(np.mean(result['r2_per_k'])))
    if sweep:
        result['sweep'] = lambda_sweep(pred, delta, prompt, length, cells=64)
        for point in result['sweep']:
            update_cost(point['flops'], cost)
        result['oracle_sweep'] = oracle_sweep(delta, prompt, length, cells=64)
    return result
