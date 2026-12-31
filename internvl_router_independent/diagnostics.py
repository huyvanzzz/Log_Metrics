"""Paired visual interventions with the original validation-calibrated policy."""
from collections import defaultdict
from pathlib import Path
import numpy as np

from internvl_benchmark.store import atomic_json
from internvl_router.training import predict_logits, precision
from .config import config_for
from .data import Inputs
from .metrics import evaluate
from .training import load_best, load_calibration


def matched_donors(groups, frames, seed):
    """Match within template, removing unmatched rows; donors always differ by frame."""
    buckets = defaultdict(lambda: defaultdict(list))
    for i, (group, frame) in enumerate(zip(groups, frames, strict=True)):
        buckets[group][frame].append(i)
    rng = np.random.default_rng(seed)
    selected, donors = [], []
    for sources in buckets.values():
        if len(sources) < 2:
            continue
        total = sum(map(len, sources.values()))
        blocks = [rng.permutation(x)[:total-len(x)] for x in sources.values()]
        rng.shuffle(blocks)
        idx = np.concatenate(blocks)
        width = max(map(len, blocks))
        donor = np.roll(idx, width)
        selected.extend(idx.tolist())
        donors.extend(donor.tolist())
    ix, donor = np.asarray(selected, dtype=np.int64), np.asarray(donors, dtype=np.int64)
    if len(ix) and (np.any(np.asarray(frames)[ix] == np.asarray(frames)[donor]) or
                    np.any(np.asarray(groups)[ix] != np.asarray(groups)[donor])):
        raise ValueError('Invalid matched visual donors')
    return ix, donor


def compact(metric):
    return {**{k: metric[k] for k in ('mse', 'mae', 'r2', 'soft_bce', 'lam')},
            **{k: metric['router'][k] for k in ('mean_k', 'deg_pct', 'cvar95_pct')}}


def analyze(cache, trained, variants, target=64, seeds=range(5), device='cuda:0'):
    cache, trained = Path(cache), Path(trained)
    precision()
    if 'E0' not in variants:
        raise ValueError('Include independently trained E0 for modality comparisons')
    data0 = Inputs(cache/'train', 'E0', device)
    a = data0.a
    rows = np.flatnonzero(a['split'] == 2)
    with np.load(trained/'E0/offline_test.npz', allow_pickle=False) as pack:
        np.testing.assert_array_equal(pack['rows'], rows)
        z0 = pack['logits'].copy()
    _, p0 = load_calibration(trained, 'E0', target)
    output = []
    coverage = []
    plans = []
    for mode, groups in [('template', a['template_id'][rows]), ('random', np.zeros(len(rows), dtype=int))]:
        for seed in seeds:
            ix, donor = matched_donors(groups, a['frame_row'][rows], seed)
            coverage.append(dict(mode=mode, seed=int(seed), matched=len(ix), total=len(rows)))
            if len(ix):
                plans.append((mode, seed, ix, donor))
    for name in variants:
        if name == 'E0':
            continue
        config = config_for(name)
        data = Inputs(cache/'train', config, device)
        model = load_best(trained, name, device)
        _, point = load_calibration(trained, name, target)
        with np.load(trained/name/'offline_test.npz', allow_pickle=False) as pack:
            np.testing.assert_array_equal(pack['rows'], rows)
            original = pack['logits'].copy()
        output.append(dict(variant=name, setting='original', count=len(rows),
                           **compact(evaluate(config, original, a, rows, point['lam']))))
        zero = predict_logits(model, lambda ix: data.batch(ix, zero_visual=True), rows)
        output.append(dict(variant=name, setting='zero_visual', count=len(rows),
                           **compact(evaluate(config, zero, a, rows, point['lam']))))
        for mode, seed, ix, donor in plans:
            target_rows, donor_rows = rows[ix], rows[donor]
            shuffled = predict_logits(model, lambda local: data.batch(target_rows[local], visual_rows=donor_rows[local]),
                                       np.arange(len(ix)))
            for setting, logits, cfg, lam in [('original_matched', original[ix], config, point['lam']),
                                               ('shuffled_visual', shuffled, config, point['lam']),
                                               ('E0_matched', z0[ix], config_for('E0'), p0['lam'])]:
                output.append(dict(variant=name, setting=setting, shuffle=mode, seed=int(seed), count=len(ix),
                                   **compact(evaluate(cfg, logits, a, target_rows, lam))))
        del model, data
    result = dict(calibration='fixed original validation lambda per variant; never refit interventions',
                  coverage=coverage, measurements=output)
    atomic_json(trained/'modality_dependency.json', result)
    from .report import write_table
    write_table(trained/'modality_dependency.csv', output)
    write_table(trained/'shuffle_coverage.csv', coverage)
    return result

