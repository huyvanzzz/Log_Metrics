"""Comparison tables and curves; all selected policies originate on validation."""
import csv
from pathlib import Path
import numpy as np

from internvl_benchmark.store import read_json


def write_table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(cache, output, variants):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from internvl_router.data import load_dataset
    from internvl_router_reg.config import SWEEP_LAMBDAS
    from internvl_router_reg.policy import choose, cost_matrix
    from internvl_router_reg.losses import predict_numpy
    from internvl_router.labels import degradation
    from .config import config_for
    from .metrics import summary
    cache, output = Path(cache), Path(output)
    a = load_dataset(cache/'train')['arrays']
    reports = {name: read_json(output/name/'offline.json') for name in variants}
    rows = []
    for name, report in reports.items():
        for split in ('val', 'test'):
            m = report[split]
            rows.append(dict(variant=name, split=split, **report['meta']['parameters'],
                             best_epoch=report['meta']['best']['epoch'], mse=m['mse'], mae=m['mae'],
                             mean_r2=m['r2'], soft_bce=m['soft_bce'], lam=m['lam'],
                             **{k: m['router'][k] for k in ('mean_k', 'deg_pct', 'cvar95_pct')},
                             router_ms=report['profile']['router_ms']))
    write_table(output/'offline_summary.csv', rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for name, report in reports.items():
        for ax, key in zip(axes, ('train_loss', 'val_mse')):
            ax.plot([r['epoch'] for r in report['history']], [r[key] for r in report['history']], label=name)
    for ax, title in zip(axes, ('Training Soft BCE', 'Validation MSE')):
        ax.set(title=title, xlabel='Epoch'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(output/'learning_curves.png', dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    points = []
    for ax, (split, code) in zip(axes, (('val', 1), ('test', 2))):
        indices = np.flatnonzero(a['split'] == code)
        cost = cost_matrix(a['prompt_length'][indices])
        for name, report in reports.items():
            config = config_for(name)
            with np.load(output/name/f'offline_{split}.npz', allow_pickle=False) as pack:
                np.testing.assert_array_equal(indices, pack['rows'])
                pred = predict_numpy(pack['logits'])
            curve = []
            # Predeclared common lambda grid is descriptive; no test operating point selection.
            for lam in SWEEP_LAMBDAS:
                m = summary(config, choose(pred, cost, lam), a, indices)
                curve.append(dict(variant=name, split=split, lam=float(lam), mean_k=m['mean_k'],
                                  deg_pct=m['deg_pct'], cvar95_pct=m['cvar95_pct'], total_tflops=m['flops']['total']/1e12,
                                  operating_point=False))
            curve.sort(key=lambda r: r['mean_k'])
            line, = ax.plot([r['mean_k'] for r in curve], [r['deg_pct'] for r in curve], label=name)
            points.extend(curve)
            for point in report[split]['operating_points']:
                m = point['router']
                ax.scatter(m['mean_k'], m['deg_pct'], color=line.get_color(), s=32)
                points.append(dict(variant=name, split=split, lam=point['lam'], mean_k=m['mean_k'],
                                   deg_pct=m['deg_pct'], total_tflops=m['flops']['total']/1e12,
                                   target=point['target_mean_k'], operating_point=True))
        fixed = next(iter(reports.values()))[split]['fixed_k']
        ax.plot([fixed[str(k)]['mean_k'] for k in (8,16,32,64,128,256,512)],
                [fixed[str(k)]['deg_pct'] for k in (8,16,32,64,128,256,512)], 'k--', label='Fixed K')
        truth = degradation(a['delta'][indices])
        oracle = []
        for lam in SWEEP_LAMBDAS:
            m = summary(config_for('E0'), choose(truth, cost, lam), a, indices, with_router=False)
            oracle.append(dict(variant='Oracle (label-aware)', split=split, lam=float(lam),
                               mean_k=m['mean_k'], deg_pct=m['deg_pct'], cvar95_pct=m['cvar95_pct'],
                               total_tflops=m['flops']['total']/1e12, operating_point=False))
        oracle.sort(key=lambda p: p['mean_k'])
        ax.plot([p['mean_k'] for p in oracle], [p['deg_pct'] for p in oracle], '--', label='Oracle (label-aware)')
        points.extend(oracle)
        ax.set(title=split, xlabel='Actual mean VLM visual token budget', ylabel='Degradation (%)', xscale='log')
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle('Dots: validation-calibrated policies, fixed on internal test')
    fig.savefig(output/'pareto.png', dpi=150)
    plt.close(fig)
    write_table(output/'pareto_points.csv', points)
    return rows

