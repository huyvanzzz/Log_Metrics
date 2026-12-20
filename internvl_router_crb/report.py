import csv
import numpy as np
from internvl_benchmark.store import read_json


def table(path, rows):
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(output, variants):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    reports = {v: read_json(output/v/'offline.json') for v in variants}
    summary = []
    colors = dict(zip(('E0','E1','E2','E3'), ('#2964ae','#7955b8','#018974','#aa3666')))
    for name, report in reports.items():
        for split in ('val','test'):
            m = report[split]
            r = m['router']
            summary.append(dict(variant=name, split=split, best_epoch=report['meta']['best']['epoch'],
                                trainable=report['meta']['trainable'], global_r2=m['global_r2'],
                                parameters=report['meta']['parameters'], soft_bce=m['soft_bce'], mae=m['mae'],
                                mse=m['mse'], mean_r2=m['r2'], mean_k=r['mean_k'], deg_pct=r['deg_pct'],
                                cvar95_pct=r['cvar95_pct'], gain_vs_fixed_pct=m['gain_vs_fixed_pct'],
                                total_tflops=r['flops']['total']/1e12, reached=m['reached']))
    table(output/'offline_summary.csv', summary)
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, [('train_loss','Train Soft BCE'), ('val_loss','Validation Soft BCE'),
            ('val_mse','Validation MSE'), ('mae','Validation MAE'), ('r2','Mean R²'),
            ('val_gain_pct','Gain over fixed K (%)'), ('val_deg_pct','Degradation (%)'), ('cvar95_pct','CVaR95 (%)')]):
        for name, report in reports.items():
            hist = report['history']
            ax.plot([r['epoch'] for r in hist], [r.get(key, np.nan) for r in hist],
                    marker='.', color=colors[name], label=name)
        ax.set(title=title, xlabel='Epoch')
        ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.savefig(output/'curves.png', dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), constrained_layout=True)
    points = []
    for ax, split in zip(axes, ('val','test')):
        ref = next(iter(reports.values()))[split]

        def line(label, seq, style, color):
            seq = sorted(seq, key=lambda x: x['flops']['total'])
            ax.plot([x['flops']['total']/1e12 for x in seq], [x['deg_pct'] for x in seq],
                    style, color=color, markersize=4, label=label)
            for x in seq:
                points.append(dict(split=split, variant=label, lam=x.get('lam'), mean_k=x['mean_k'],
                                   tflops=x['flops']['total']/1e12, deg_pct=x['deg_pct'], cvar95_pct=x['cvar95_pct']))
        line('Fixed K', ref['fixed_k'].values(), '--o', '#343941')
        line('Oracle', ref['oracle_sweep'], '-', '#d7a000')
        for name, report in reports.items():
            line(name, report[split]['sweep'], '.-', colors[name])
            r = report[split]['router']
            ax.scatter(r['flops']['total']/1e12, r['deg_pct'], s=80, color=colors[name],
                       edgecolors='white', zorder=6)
        ax.set(title=f'Internal {split} · large dots at mean K ≈ 64',
               xlabel='Mean TFLOPs (router + LLM prefill)', ylabel='Mean degradation (%)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(output/'pareto.png', dpi=150)
    plt.close(fig)
    table(output/'pareto.csv', points)
    return summary
