"""Original curve/budget metrics evaluated with a supplied, fixed lambda."""
import numpy as np

from internvl_router.labels import degradation
from internvl_router_reg.losses import predict_numpy
from internvl_router_reg.metrics import (fixed_curve, gain_vs_fixed, policy_summary, r2_per_k)
from internvl_router_reg.policy import choose, cost_matrix
from .config import config_for


def router_cost(config, lengths):
    if isinstance(config, str):
        config = config_for(config)
    length = np.asarray(lengths, dtype=np.float64)
    n = length + 1 + config.visual_tokens
    text = (2 * length * 2048 * 256 if config.text_bottleneck_dim is None else
            2 * length * (2048 * 64 + 64 * 256))
    visual = 2 * config.visual_tokens * config.visual_dim * 256
    return (text + visual + 2 * (8*n*256**2 + 4*n*n*256 + 4*n*256*512)
            + 2 * (256*64 + 64*7))


def summary(config, classes, arrays, rows, with_router=True):
    result = policy_summary(classes, arrays['delta'][rows], arrays['prompt_length'][rows],
                            np.diff(arrays['q_offsets'])[rows], cells=16, with_router=with_router)
    if with_router:
        flops = result['flops']
        flops['router'] = float(router_cost(config, np.diff(arrays['q_offsets'])[rows]).mean())
        flops['total'] = flops['router'] + flops['llm']
        flops['ratio_to_base'] = flops['total'] / flops['base_llm']
    return result


def evaluate(config, logits, arrays, rows, lam):
    rows = np.asarray(rows)
    truth = degradation(arrays['delta'][rows])
    pred = predict_numpy(logits)
    if pred.shape != (len(rows), 7) or not np.isfinite(pred).all() or not len(rows):
        raise ValueError('Expected finite [N,7] predictions on nonempty rows')
    cost = cost_matrix(arrays['prompt_length'][rows])
    classes = choose(pred, cost, lam)
    router = summary(config, classes, arrays, rows)
    fixed = fixed_curve(arrays['delta'][rows], arrays['prompt_length'][rows],
                        np.diff(arrays['q_offsets'])[rows], cells=16)
    error = np.square(pred - truth)
    variance = np.square(truth - truth.mean()).sum()
    raw_r2 = np.asarray(r2_per_k(pred, truth), dtype=np.float64)
    per_k = [float(v) if np.isfinite(v) else None for v in raw_r2]
    gain = gain_vs_fixed(router, fixed)
    z = np.asarray(logits, dtype=np.float64)
    return dict(rows=len(rows), mse=float(error.mean()), mse_per_k=error.mean(0).tolist(),
                mae=float(np.abs(pred-truth).mean()), r2_per_k=per_k,
                r2=float(np.nanmean(raw_r2)) if np.isfinite(raw_r2).any() else None,
                global_r2=float(1-error.sum()/variance) if variance else None,
                soft_bce=float(np.mean(np.logaddexp(0., z)-z*truth)), lam=float(lam),
                calibration_source='validation', router=router, fixed_k=fixed,
                gain_vs_fixed_pct=float(gain) if np.isfinite(gain) else None,
                histogram=np.bincount(classes, minlength=7).tolist(),
                oracle_at_same_lambda=summary(config, choose(truth, cost, lam), arrays, rows, False))


def operating_points(config, logits, arrays, rows, calibration):
    return [dict(target_mean_k=p['target'], **evaluate(config, logits, arrays, rows, p['lam']))
            for p in calibration['points']]
