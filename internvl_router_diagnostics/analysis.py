"""Experiments 1, 2, and 3: monotonicity, variance decomposition, and template-mean baselines."""
import re
import numpy as np
from . import BUDGET, K_VALUES

K_ARRAY = np.asarray(K_VALUES, dtype=np.float64)


def normalize_template(question):
    """Canonical DriveLM question template matching internvl_router_crb.data."""
    return re.sub(r'<[^>]+>', '<object>', str(question)).strip().lower()


def degradation_np(delta):
    """d_{i,k} = 1 - min(exp(-delta_{i,k}), 1) in [0, 1]."""
    return 1.0 - np.minimum(np.exp(-np.asarray(delta, dtype=np.float64)), 1.0)


def _spearman_per_row(values):
    """Spearman rank correlation between K_VALUES (increasing) and each row of values [N, M]."""
    x = np.asarray(values, dtype=np.float64)
    n, m = x.shape
    k_ranks = np.arange(1, m + 1, dtype=np.float64)
    k_centered = k_ranks - k_ranks.mean()
    k_norm = np.sqrt(np.sum(k_centered ** 2))
    corrs = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        row = x[i]
        if np.all(row == row[0]):
            continue
        order = np.argsort(row, kind='mergesort')
        sorted_row = row[order]
        ranks = np.empty(m, dtype=np.float64)
        start = 0
        while start < m:
            end = start + 1
            while end < m and sorted_row[end] == sorted_row[start]:
                end += 1
            ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
            start = end
        r_centered = ranks - ranks.mean()
        denom = np.sqrt(np.sum(r_centered ** 2)) * k_norm
        if denom > 0:
            corrs[i] = float(np.sum(r_centered * k_centered) / denom)
    return corrs


def monotonicity_analysis(delta, *, eps=0.0):
    """Experiment 1: monotonicity of degradation curves and negative delta-NLL rate."""
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 2 or delta.shape[1] != len(K_VALUES):
        raise ValueError(f'Expected delta shape [N, {len(K_VALUES)}], got {delta.shape}')
    d = degradation_np(delta)
    diffs = d[:, 1:] - d[:, :-1]  # positive means degradation increased when K increased (violation)
    violated = diffs > eps
    mags = np.where(violated, diffs, 0.0)
    per_sample_violations = violated.sum(axis=1)
    spearman = _spearman_per_row(d)
    valid_sp = np.isfinite(spearman)
    neg_delta = delta < 0.0

    transitions = []
    for j in range(len(K_VALUES) - 1):
        v_j = violated[:, j]
        transitions.append(dict(
            transition=f'{K_VALUES[j]}->{K_VALUES[j + 1]}',
            k_from=int(K_VALUES[j]),
            k_to=int(K_VALUES[j + 1]),
            violation_rate=float(v_j.mean()),
            violation_count=int(v_j.sum()),
            violation_mag_conditional=float(diffs[v_j, j].mean()) if v_j.any() else 0.0,
            violation_mag_all=float(mags[:, j].mean()),
        ))

    per_k = []
    for j, k in enumerate(K_VALUES):
        per_k.append(dict(
            k=int(k),
            mean_degradation=float(d[:, j].mean()),
            mean_delta_nll=float(delta[:, j].mean()),
            negative_delta_nll_rate=float(neg_delta[:, j].mean()),
        ))

    summary = dict(
        count=int(len(delta)),
        monotonic_violation_rate=float(violated.mean()),
        non_monotonic_sample_rate=float((per_sample_violations > 0).mean()),
        mean_violations_per_sample=float(per_sample_violations.mean()),
        violation_magnitude_conditional=float(diffs[violated].mean()) if violated.any() else 0.0,
        violation_magnitude_all=float(mags.mean()),
        spearman_mean=float(spearman[valid_sp].mean()) if valid_sp.any() else float('nan'),
        spearman_median=float(np.median(spearman[valid_sp])) if valid_sp.any() else float('nan'),
        spearman_constant_curve_rate=float((~valid_sp).mean()),
        negative_delta_nll_rate=float(neg_delta.mean()),
        negative_delta_nll_sample_rate=float(neg_delta.any(axis=1).mean()),
    )
    return dict(summary=summary, transitions=transitions, per_k=per_k, spearman=spearman)


def variance_decomposition(values, group_ids):
    """Experiment 2: exact Law of Total Variance decomposition per budget K.

    Var(Y) = Var_t(E[Y | t]) + E_t[Var(Y | t)] using population variance (ddof=0) so the identity is exact.
    """
    y = np.asarray(values, dtype=np.float64)
    g = np.asarray(group_ids)
    if y.ndim != 2 or y.shape[1] != len(K_VALUES) or len(g) != len(y):
        raise ValueError('Shape mismatch between values and group_ids')
    n = len(y)
    _, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    num_groups = len(counts)
    global_mean = y.mean(axis=0)
    total_var = np.mean((y - global_mean) ** 2, axis=0)

    group_means = np.zeros((num_groups, y.shape[1]), dtype=np.float64)
    for j in range(y.shape[1]):
        group_means[:, j] = np.bincount(inv, weights=y[:, j], minlength=num_groups) / counts

    weights = counts / float(n)
    between_var = np.sum(weights[:, None] * (group_means - global_mean[None, :]) ** 2, axis=0)
    residuals = y - group_means[inv]
    within_var = np.mean(residuals ** 2, axis=0)

    per_k = []
    for j, k in enumerate(K_VALUES):
        tot = float(total_var[j])
        btw = float(between_var[j])
        wth = float(within_var[j])
        per_k.append(dict(
            k=int(k),
            total_var=tot,
            between_var=btw,
            within_var=wth,
            between_share=float(btw / tot) if tot > 0 else float('nan'),
            within_share=float(wth / tot) if tot > 0 else float('nan'),
            total_std=float(np.sqrt(tot)),
            within_std=float(np.sqrt(wth)),
        ))

    singleton_groups = int((counts == 1).sum())
    singleton_rows = int(counts[counts == 1].sum())
    multi_mask = counts[inv] >= 2
    multi_within_var = np.mean(residuals[multi_mask] ** 2, axis=0) if multi_mask.any() else np.full(y.shape[1], np.nan)

    summary = dict(
        count=int(n),
        unique_groups=int(num_groups),
        singleton_groups=singleton_groups,
        singleton_row_rate=float(singleton_rows / n),
        mean_between_share=float(np.nanmean([row['between_share'] for row in per_k])),
        mean_within_share=float(np.nanmean([row['within_share'] for row in per_k])),
        mean_total_var=float(total_var.mean()),
        mean_between_var=float(between_var.mean()),
        mean_within_var=float(within_var.mean()),
        multi_group_within_var={str(k): float(multi_within_var[j]) for j, k in enumerate(K_VALUES)},
    )
    return dict(summary=summary, per_k=per_k, group_means=group_means)


def fit_mean_baselines(train_d, train_tasks, train_templates):
    """Experiment 3: compute Global Mean, Task Mean, and Template Mean degradation curves on train split only."""
    d = np.asarray(train_d, dtype=np.float64)
    tasks = list(train_tasks)
    templates = list(train_templates)
    if len(d) != len(tasks) or len(d) != len(templates):
        raise ValueError('Mismatched train baseline input lengths')

    global_mean = d.mean(axis=0)
    task_buckets = {}
    for i, task in enumerate(tasks):
        task_buckets.setdefault(task, []).append(i)
    task_means = {task: d[idxs].mean(axis=0) for task, idxs in task_buckets.items()}

    tpl_buckets = {}
    for i, tpl in enumerate(templates):
        tpl_buckets.setdefault(tpl, []).append(i)
    template_means = {tpl: d[idxs].mean(axis=0) for tpl, idxs in tpl_buckets.items()}

    return dict(
        global_mean=global_mean,
        task_means=task_means,
        template_means=template_means,
        train_count=len(d),
        num_tasks=len(task_means),
        num_templates=len(template_means),
    )


def predict_mean_baselines(baselines, tasks, templates):
    """Predict [N, 7] degradation curves for Global Mean, Task Mean, and Template Mean with clean fallback."""
    tasks = list(tasks)
    templates = list(templates)
    n = len(tasks)
    g_mean = baselines['global_mean']
    t_means = baselines['task_means']
    tpl_means = baselines['template_means']

    pred_global = np.broadcast_to(g_mean[None, :], (n, len(K_VALUES))).copy()
    pred_task = np.empty((n, len(K_VALUES)), dtype=np.float64)
    pred_template = np.empty((n, len(K_VALUES)), dtype=np.float64)
    unseen_tasks = 0
    unseen_templates = 0

    for i, (task, tpl) in enumerate(zip(tasks, templates, strict=True)):
        if task in t_means:
            task_curve = t_means[task]
        else:
            task_curve = g_mean
            unseen_tasks += 1
        pred_task[i] = task_curve
        if tpl in tpl_means:
            pred_template[i] = tpl_means[tpl]
        else:
            pred_template[i] = task_curve
            unseen_templates += 1

    return dict(
        global_mean=pred_global,
        task_mean=pred_task,
        template_mean=pred_template,
        unseen_tasks=int(unseen_tasks),
        unseen_templates=int(unseen_templates),
        unseen_template_rate=float(unseen_templates / max(n, 1)),
    )


def evaluate_curve_predictions(name, pred_d, delta, prompt_length, q_length, *,
                               router_flops_val=0.0, target_mean_k=BUDGET, sweep=True):
    """Evaluate any [N, 7] degradation prediction with the exact pinned budget allocation & Pareto sweep."""
    from internvl_router_reg.metrics import curve_metrics, lambda_sweep, oracle_sweep, gain_vs_fixed
    pred = np.clip(np.asarray(pred_d, dtype=np.float64), 0.0, 1.0)
    delta = np.asarray(delta, dtype=np.float64)
    truth = degradation_np(delta)
    prompt = np.asarray(prompt_length, dtype=np.int64)
    qlen = np.asarray(q_length, dtype=np.int64)

    result = curve_metrics(pred, delta, prompt, qlen, cells=16, target_mean_k=target_mean_k)

    def _patch_flops(flops):
        flops['router'] = float(router_flops_val)
        flops['total'] = float(router_flops_val + flops['llm'])
        flops['ratio_to_base'] = flops['total'] / flops['base_llm']

    _patch_flops(result['router']['flops'])
    result['gain_vs_fixed_pct'] = gain_vs_fixed(result['router'], result['fixed_k'])
    variance = np.square(truth - truth.mean()).sum()
    result.update(
        name=name,
        global_r2=float(1.0 - np.square(pred - truth).sum() / variance) if variance > 0 else float('nan'),
        mae=float(np.abs(pred - truth).mean()),
        r2=float(np.mean(result['r2_per_k'])),
    )
    if sweep:
        result['sweep'] = lambda_sweep(pred, delta, prompt, qlen, cells=16)
        for point in result['sweep']:
            _patch_flops(point['flops'])
        result['oracle_sweep'] = oracle_sweep(delta, prompt, qlen, cells=16)
    return result
