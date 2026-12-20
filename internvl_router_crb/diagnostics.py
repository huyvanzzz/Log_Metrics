"""Paired held-out interventions. The same permutations are used for every router."""
from collections import defaultdict
import numpy as np
import pandas as pd
from internvl_router.config import K_VALUES
from internvl_router.labels import degradation
from internvl_router.training import predict_logits, precision
from internvl_router_reg.losses import predict_numpy
from .metrics import evaluate
from .training import Inputs, load_best
from . import VARIANTS, RESIDUAL


def permutation(groups, source, seed):
    """Maximal within-group permutation with distinct source IDs and fixed coverage."""
    buckets = defaultdict(lambda: defaultdict(list))
    for i, (g, s) in enumerate(zip(groups, source, strict=True)):
        buckets[g][s].append(i)
    rng = np.random.default_rng(seed)
    keep = np.random.default_rng(123)
    donor = np.full(len(groups), -1)
    for parts in buckets.values():
        if len(parts) < 2:
            continue
        blocks = list(parts.values())
        total = sum(map(len, blocks))
        # No source can occupy more than half the matched subset.
        blocks = [keep.permutation(x)[:total-len(x)] for x in blocks]
        rng.shuffle(blocks)
        idx = np.concatenate([rng.permutation(x) for x in blocks])
        width = max(map(len, blocks))
        donor[idx] = np.roll(idx, rng.integers(width, len(idx)-width+1))
    ix = np.flatnonzero(donor >= 0)
    return ix, donor[ix]


def metrics(name, z, a, rows):
    m = evaluate(name, z, a, rows)
    r = m['router']
    return dict(soft_bce=m['soft_bce'], mae=m['mae'], mean_r2=m['r2'], global_r2=m['global_r2'],
                mean_k=r['mean_k'], reached=m['reached'], deg_pct=r['deg_pct'], cvar95_pct=r['cvar95_pct'],
                **{f'r2_{k}': v for k, v in zip(K_VALUES, m['r2_per_k'])})


def corrections(name, truth, prior, full):
    error = truth - prior
    shift = full - prior
    for j, k in enumerate(K_VALUES):
        x, y = error[:, j], shift[:, j]
        pearson = spearman = np.nan
        if np.ptp(x) and np.ptp(y):
            pearson = np.corrcoef(x, y)[0, 1]
            spearman = np.corrcoef(pd.Series(x).rank(), pd.Series(y).rank())[0, 1]
        yield dict(variant=name, k=k, pearson=pearson, spearman=spearman,
                   prior_mae=np.abs(x).mean(), full_mae=np.abs(x-y).mean(),
                   delta_mae=np.abs(x).mean()-np.abs(x-y).mean(),
                   directional_accuracy=(x*y > 0).mean(), error_reduction_rate=(np.abs(x-y) < np.abs(x)).mean())


def analyze(work, output, seeds=range(5), device='cuda:0'):
    precision()
    data = Inputs(work, 'E1', device)
    model = load_best(output, 'E1', device)
    a = data.a
    rows = np.flatnonzero(a['split'] == 2)
    truth = degradation(a['delta'][rows])
    results, corr, controls, coverage = [], [], [], []
    saved = {}
    for name in VARIANTS:
        with np.load(output/name/'offline_test.npz') as f:
            saved[name] = dict(f)
        pack = saved[name]
        np.testing.assert_array_equal(pack['rows'], rows)
        results.append(dict(variant=name, mode='full', **metrics(name, pack['logits'], a, rows)))
        if name in RESIDUAL:
            results.append(dict(variant=name, mode='disabled', **metrics('E0', pack['prior'], a, rows)))
            corr.extend(corrections(name, truth, predict_numpy(pack['prior']), pack['d_hat']))
    for mode, group, source in [('random', np.zeros(len(rows)), 'frame_row'),
                                ('question', a['question_id'][rows], 'log_id'),
                                ('template', a['template_id'][rows], 'log_id')]:
        for seed in seeds:
            ix, donor = permutation(group, a[source][rows], seed)
            target = rows[ix]
            if seed == seeds[0]:
                coverage.append(dict(shuffle=mode, matched=len(ix), total=len(rows), fraction=len(ix)/len(rows)))
            if not len(ix):
                continue
            # Only E1 needs a fresh joint forward. Swap all six cameras together.
            def shuffled(local):
                _, q, mask = data.batch(target[local])
                v, _, _ = data.batch(rows[donor[local]])
                return v, q, mask

            base = metrics('E0', saved['E0']['logits'][ix], a, target)
            for name in ('E1', *RESIDUAL):
                pack = saved[name]
                full = metrics(name, pack['logits'][ix], a, target)
                if name == 'E1':
                    z = predict_logits(model, shuffled, np.arange(len(ix)))
                else:
                    z = pack['prior'][ix] + pack['residual'][donor]
                shuffled_metrics = metrics(name, z, a, target)
                controls.append(dict(variant=name, shuffle=mode, seed=seed, count=len(ix),
                                     g_comp=base['soft_bce']-full['soft_bce'],
                                     s_visual=shuffled_metrics['soft_bce']-full['soft_bce'],
                                     **{'text_'+k:v for k,v in base.items()},
                                     **{'full_'+k:v for k,v in full.items()},
                                     **{'shuffle_'+k:v for k,v in shuffled_metrics.items()}))
    main = pd.DataFrame(results)
    full = main[main['mode']=='full'].set_index('variant').soft_bce
    disabled = main[main['mode']=='disabled'].set_index('variant').soft_bce
    main['g_comp'] = full['E0'] - main.soft_bce
    main['g_branch'] = main.variant.map(disabled) - main.soft_bce
    raw = pd.DataFrame(controls)
    summary = raw.groupby(['variant','shuffle']).agg(
        matched=('count','first'), g_comp=('g_comp','mean'), sensitivity=('s_visual','mean'),
        sensitivity_std=('s_visual','std'), shuffle_bce=('shuffle_soft_bce','mean'),
        shuffle_bce_std=('shuffle_soft_bce','std'), mean_k=('shuffle_mean_k','mean'),
        deg_pct=('shuffle_deg_pct','mean'), cvar95_pct=('shuffle_cvar95_pct','mean')).reset_index()
    tables = dict(interventions=main, correction=pd.DataFrame(corr), shuffle_runs=raw,
                  shuffle_summary=summary, coverage=pd.DataFrame(coverage))
    for key, frame in tables.items():
        frame.to_csv(output/(key+'.csv'), index=False)
    from .plots import diagnostics
    diagnostics(output, tables, saved, truth)
    return tables
