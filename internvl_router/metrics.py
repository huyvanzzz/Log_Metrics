"""Offline router metrics on rows with measured NLL (numpy only)."""
import numpy as np
from .config import K_VALUES, NUM_CLASSES
from .flops import mean_flops
from .labels import cvar, degradation
from .losses import decode_numpy


def confusion(classes, pred):
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(matrix, (np.asarray(classes), np.asarray(pred)), 1)
    return matrix


def policy_metrics(selected, delta, prompt_length, question_tokens, *, cells, with_router=True):
    """meanK, degradation and FLOPs of one budget policy (a class per row)."""
    selected = np.asarray(selected)
    deg = degradation(delta[np.arange(len(selected)), selected])
    flops = mean_flops(prompt_length, np.asarray(K_VALUES)[selected], question_tokens, cells=cells, with_router=with_router)
    return dict(mean_k=float(np.asarray(K_VALUES)[selected].mean()), deg_pct=float(deg.mean() * 100),
                cvar95_pct=float(cvar(deg) * 100), flops=flops)


def evaluate_predictions(classes, pred, delta, prompt_length, question_tokens, *, cells):
    classes, pred = np.asarray(classes), np.asarray(pred)
    result = dict(rows=int(len(classes)), mae=float(np.abs(pred - classes).mean()), accuracy=float((pred == classes).mean()),
                  under_budget_rate=float((pred < classes).mean()), over_budget_rate=float((pred > classes).mean()),
                  confusion=confusion(classes, pred).tolist(),
                  predicted_histogram=np.bincount(pred, minlength=NUM_CLASSES).tolist(),
                  target_histogram=np.bincount(classes, minlength=NUM_CLASSES).tolist())
    result['router'] = policy_metrics(pred, delta, prompt_length, question_tokens, cells=cells)
    result['oracle'] = policy_metrics(classes, delta, prompt_length, question_tokens, cells=cells, with_router=False)
    result['fixed_k'] = {str(K_VALUES[j]): policy_metrics(np.full(len(classes), j), delta, prompt_length, question_tokens, cells=cells, with_router=False)
                         for j in range(NUM_CLASSES)}
    return result


def threshold_sweep(name, logits, delta, prompt_length, question_tokens, *, cells, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)):
    """Pareto sweep of the decode threshold on saved logits (reporting only; the run threshold is unchanged)."""
    rows = []
    for t in thresholds:
        rows.append(dict(threshold=t, **policy_metrics(decode_numpy(name, logits, t), delta, prompt_length, question_tokens, cells=cells)))
    return rows
