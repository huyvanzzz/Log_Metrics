"""CPU-only signal check: do image-only budgets track the measured per-sample degradation within a question?

Pure NumPy. Correlations are computed *within* groups of rows that share the exact same question, so a feature
cannot score by identifying the question; only image-dependent variation is measured.
"""
from __future__ import annotations

import numpy as np

from .calibrate import calibrate_e_adaprune_tau
from .config import K_MAX, K_MIN, SIGNAL_SCHEMA, TARGET_MEAN_K
from .methods import (e_adaprune_k, frame_prunesid_nms_count, frame_prunesid_sim_mean, frame_svd_energy)

TAUS = (0.90, 0.95, 0.99)
K_GRID = (8, 16, 32, 64, 128, 256, 512)


def _rankdata(x) -> np.ndarray:
    """1-based ranks with ties replaced by their average rank."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind='mergesort')
    ranks = np.empty(len(x), dtype=np.float64)
    sorted_x = x[order]
    start = 0
    while start < len(x):
        stop = start
        while stop + 1 < len(x) and sorted_x[stop + 1] == sorted_x[start]:
            stop += 1
        ranks[order[start:stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return ranks


def _pooled_corr(a: np.ndarray, b: np.ndarray) -> float:
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float('nan')


def within_question_correlations(feature, target, question_keys, *, min_group: int = 2) -> dict:
    """Pooled Pearson/Spearman after centring feature and target inside each exact-question group.

    Groups smaller than `min_group` are dropped. Spearman ranks inside each group before centring.
    `pearson` is pooled (groups with larger feature variance weigh more); `pearson_group_mean` is the row-weighted
    mean of per-group Pearson, which ignores per-group scale.
    Returns NaN when the pooled centred feature or target has no variance.
    """
    feature = np.asarray(feature, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    keys = np.asarray(list(question_keys), dtype=object)
    if not (len(feature) == len(target) == len(keys)):
        raise ValueError('feature, target and question_keys must have the same length')
    groups: dict = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    fp, tp, fs, ts = [], [], [], []
    group_corr, group_rows = [], []
    used = 0
    for idx in groups.values():
        if len(idx) < min_group:
            continue
        idx = np.asarray(idx)
        f, t = feature[idx], target[idx]
        fp.append(f - f.mean())
        tp.append(t - t.mean())
        c = _pooled_corr(fp[-1], tp[-1])
        if np.isfinite(c):
            group_corr.append(c)
            group_rows.append(len(idx))
        rf, rt = _rankdata(f), _rankdata(t)
        fs.append(rf - rf.mean())
        ts.append(rt - rt.mean())
        used += 1
    if not used:
        return dict(groups=0, rows=0, pearson=float('nan'), pearson_group_mean=float('nan'), spearman=float('nan'))
    fp, tp, fs, ts = (np.concatenate(v) for v in (fp, tp, fs, ts))
    mean = float(np.average(group_corr, weights=group_rows)) if group_corr else float('nan')
    return dict(groups=used, rows=int(len(fp)), pearson=_pooled_corr(fp, tp), pearson_group_mean=mean,
                spearman=_pooled_corr(fs, ts))


def evaluate_frame_signals(frame_features: dict, row_frame, question_keys, delta, *, min_group: int = 2,
                           row_mask=None) -> dict:
    """Within-question correlation of every per-frame feature with each degradation target.

    frame_features: name -> float array [n_frames] (NaN = not computed; those rows are dropped).
    row_frame: [n_rows] frame index of each row. delta: [n_rows, 7] NLL(K) - NLL(ref) for K in K_GRID.
    Targets: d_K (K in K_GRID), mean_d (mean over K), k_star_tau95 (smallest K whose confidence ratio >= 0.95).
    """
    from internvl_router.labels import degradation, first_pass_labels, k_of
    row_frame = np.asarray(row_frame, dtype=np.int64)
    delta = np.asarray(delta, dtype=np.float64)
    deg = degradation(delta)
    targets = {f'd_{k}': deg[:, j] for j, k in enumerate(K_GRID)}
    targets['mean_d'] = deg.mean(axis=1)
    targets['k_star_tau95'] = k_of(first_pass_labels(delta, 0.95)).astype(np.float64)
    keys = np.asarray(list(question_keys), dtype=object)
    base = np.ones(len(row_frame), dtype=bool) if row_mask is None else np.asarray(row_mask, dtype=bool)
    out = {}
    for name, values in frame_features.items():
        per_row = np.asarray(values, dtype=np.float64)[row_frame]
        keep = base & np.isfinite(per_row)
        out[name] = {tname: within_question_correlations(per_row[keep], t[keep], keys[keep], min_group=min_group)
                     for tname, t in targets.items()}
    return out


def frame_feature_table(get_frame, n_frames: int, frame_weights, *, target_mean_k: float = TARGET_MEAN_K,
                        k_min: int = K_MIN, k_max: int = K_MAX, nms_frames=(), nms_groups: int = 16,
                        progress=lambda done, total: None) -> dict:
    """Per-frame image-only features. `get_frame(i)` returns the [V, D] visual embedding of frame i.

    nms_frames: frame indices on which the (slow) PSCA+NMS count is computed; NaN elsewhere.
    The tau-calibrated E-AdaPrune budget uses the same label-free bisection as the benchmark.
    """
    energies, entropy, sims = [], np.zeros(n_frames), np.zeros(n_frames)
    for i in range(n_frames):
        z = np.asarray(get_frame(i), dtype=np.float32)
        if z.ndim != 2:
            z = z.reshape(-1, z.shape[-1])
        cum, entropy[i] = frame_svd_energy(z)
        energies.append(cum)
        sims[i] = frame_prunesid_sim_mean(z)
        progress(i + 1, n_frames)
    nms = np.full(n_frames, np.nan)
    for i in nms_frames:
        z = np.asarray(get_frame(int(i)), dtype=np.float32)
        nms[int(i)] = frame_prunesid_nms_count(z.reshape(-1, z.shape[-1]), num_groups=nms_groups)
    cal = calibrate_e_adaprune_tau(energies, frame_weights, target_mean_k=target_mean_k, k_min=k_min, k_max=k_max)
    features = {f'e_adaprune_k_tau{int(round(t * 100))}': np.array(
        [e_adaprune_k(e, t, k_min=k_min, k_max=k_max) for e in energies], dtype=np.float64) for t in TAUS}
    features['e_adaprune_k_cal64'] = cal['ks_per_frame'].astype(np.float64)
    features['svd_entropy'] = entropy
    features['prunesid_diversity'] = 1.0 - sims
    features['prunesid_nms_count'] = nms
    return dict(features=features, calibration=dict(e_adaprune={k: v for k, v in cal.items() if k != 'ks_per_frame'}),
                sim_means=sims)


def _flat_table(scope: str, correlations: dict) -> list:
    return [dict(scope=scope, feature=feature, target=target, **stats)
            for feature, by_target in correlations.items() for target, stats in by_target.items()]


def build_signal_report(records, frame_index, get_frame, *, nms_frame_count: int = 300, seed: int = 0, nms_groups: int = 16,
                        target_mean_k: float = TARGET_MEAN_K, k_min: int = K_MIN, k_max: int = K_MAX,
                        progress=lambda done, total: None) -> dict:
    """Within-question correlation of image-only budget features with the measured degradation of router_nll rows.

    records: rows of `internvl_router.labels.read_table` (question, frame_key, nll[7], ref).
    frame_index: frame_key -> cache row; get_frame(cache_row) -> [V, D] visual embedding.
    Cheap features are scored on every row; the slow PSCA+NMS count only on `nms_frame_count` sampled frames, so a second
    scope scores every feature on exactly those frames for a like-for-like comparison. `random_control` is a per-frame
    random number: it shows the noise floor of the statistic."""
    from .calibrate import calibrate_prunesid_scale
    keys = list(dict.fromkeys(r['frame_key'] for r in records))
    local = {k: i for i, k in enumerate(keys)}
    row_frame = np.array([local[r['frame_key']] for r in records], dtype=np.int64)
    weights = np.bincount(row_frame, minlength=len(keys)).astype(np.float64)
    questions = [r['question'] for r in records]
    delta = np.stack([np.asarray(r['nll'], dtype=np.float64) - float(r['ref']) for r in records])
    rng = np.random.default_rng(seed)
    nms_ids = np.sort(rng.choice(len(keys), size=min(int(nms_frame_count), len(keys)), replace=False)) if nms_frame_count else np.zeros(0, int)
    table = frame_feature_table(lambda i: get_frame(frame_index[keys[i]]), len(keys), weights, target_mean_k=target_mean_k,
                                k_min=k_min, k_max=k_max, nms_frames=nms_ids.tolist(), nms_groups=nms_groups, progress=progress)
    features = dict(table['features'])
    features['random_control'] = np.random.default_rng(seed + 1).standard_normal(len(keys))
    all_frames = evaluate_frame_signals(features, row_frame, questions, delta)
    in_subset = np.isin(row_frame, nms_ids)
    subset = evaluate_frame_signals(features, row_frame, questions, delta, row_mask=in_subset) if nms_ids.size else {}
    counts: dict = {}
    for q in questions:
        counts[q] = counts.get(q, 0) + 1
    sim_cal = calibrate_prunesid_scale(table['sim_means'], weights, target_mean_k=target_mean_k, k_min=k_min, k_max=k_max)
    calibration = dict(e_adaprune=table['calibration']['e_adaprune'],
                       prunesid_sim={k: v for k, v in sim_cal.items() if k != 'ks_per_frame'})
    return dict(schema=SIGNAL_SCHEMA, rows=len(records), frames=len(keys), unique_questions=len(counts),
                question_groups=sum(1 for v in counts.values() if v >= 2),
                rows_in_question_groups=sum(v for v in counts.values() if v >= 2),
                targets=dict(degradation='d_K = 1 - min(exp(-dNLL_K), 1)', k_grid=list(K_GRID),
                             k_star_tau95='smallest K with confidence ratio >= 0.95 (512 if none)'),
                question_key='exact question text', seed=int(seed),
                all_frames=all_frames, nms_subset=dict(frames=int(nms_ids.size), rows=int(in_subset.sum()), features=subset),
                calibration=calibration, table=_flat_table('all_frames', all_frames) + _flat_table('nms_subset', subset))


def _finite(value):
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_signal_report(folder, report: dict) -> dict:
    """signal_report.json (NaN as null) and signal_report.csv."""
    import csv
    from pathlib import Path
    from internvl_benchmark.store import atomic_json
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    clean = _finite(report)
    atomic_json(folder / 'signal_report.json', clean)
    columns = ['scope', 'feature', 'target', 'groups', 'rows', 'pearson', 'pearson_group_mean', 'spearman']
    with (folder / 'signal_report.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows([{c: row.get(c) for c in columns} for row in clean['table']])
    return dict(json=folder / 'signal_report.json', csv=folder / 'signal_report.csv')
