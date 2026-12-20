"""Additional internal-test plots, alongside curves.png and pareto.png."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from internvl_benchmark.store import read_json
from internvl_router.config import K_VALUES
from internvl_router_reg.losses import predict_numpy
from . import VARIANTS, RESIDUAL

COLORS = ['#2964ae', '#7955b8', '#018974', '#aa3666']


def diagnostics(output, tables, saved, truth):
    def save(fig, name):
        fig.savefig(output/(name+'.png'), dpi=145)
        plt.close(fig)

    main = tables['interventions'].query("mode == 'full'").set_index('variant')
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for ax, (key, label) in zip(axes.flat, [('soft_bce','Soft BCE ↓'), ('mae','MAE ↓'),
            ('global_r2','Global R² ↑'), ('mean_k','Actual mean K'), ('deg_pct','Degradation (%) ↓'),
            ('cvar95_pct','CVaR95 (%) ↓')]):
        bars = ax.bar(main.index, main[key], color=COLORS)
        ax.bar_label(bars, fmt='%.4f', fontsize=9)
        ax.margins(y=.18)
        ax.set_title(label)
    save(fig, 'comparison')

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    for name, color in zip(VARIANTS, COLORS):
        report = read_json(output/name/'offline.json')['test']
        axes[0].plot(list(map(str, K_VALUES)), report['r2_per_k'], '.-', color=color, label=name)
        points = sorted(report['sweep'], key=lambda p:p['mean_k'])
        for ax, key in zip(axes[1:], ('deg_pct','cvar95_pct')):
            ax.plot([p['mean_k'] for p in points], [p[key] for p in points], '.-', color=color)
            ax.scatter(report['router']['mean_k'], report['router'][key], color=color, edgecolors='white', s=60)
    for ax, title in zip(axes, ['R² per budget', 'Degradation (%)', 'CVaR95 (%)']):
        ax.set(title=title, xlabel='K' if ax is axes[0] else 'Mean K')
        ax.grid(alpha=.2)
    axes[0].legend()
    save(fig, 'budgets')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    axes[0].bar(main.index[1:], main.g_comp.iloc[1:], color=COLORS[1:])
    axes[0].set_title('Complementary gain vs E0 · all internal test rows')
    summary = tables['shuffle_summary']
    for i, (mode, group) in enumerate(summary.groupby('shuffle')):
        axes[1].bar(np.arange(len(group))+.24*(i-1), group.sensitivity, .23,
                    yerr=group.sensitivity_std.fillna(0), label=mode, capsize=3)
    axes[1].set_xticks(range(3), VARIANTS[1:])
    axes[1].set_title('Visual sensitivity · matched rows, mean ± SD')
    axes[1].legend()
    for ax in axes:
        ax.axhline(0, color='black', lw=.7)
        ax.set_ylabel('Soft BCE difference')
    save(fig, 'contributions')

    fig, axes = plt.subplots(2, 7, figsize=(18, 6), constrained_layout=True)
    hist, panels = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for i, name in enumerate(RESIDUAL):
        pack = saved[name]
        prior = predict_numpy(pack['prior'])
        cor = tables['correction']
        coef = cor[cor.variant == name].pearson.to_numpy()
        for j, k in enumerate(K_VALUES):
            ax = axes[i,j]
            ax.scatter(truth[:,j]-prior[:,j], pack['d_hat'][:,j]-prior[:,j],
                       alpha=.18, s=5, color=COLORS[i+2])
            ax.axhline(0, lw=.6, color='grey')
            ax.axvline(0, lw=.6, color='grey')
            ax.set_title(f'K={k} · r={coef[j]:.2f}', fontsize=10)
            if j == 0:
                ax.set_ylabel(name+' · correction')
            panels[i].hist(pack['residual'][:,j], bins=45, histtype='step', label=str(k))
        panels[i].set(title=name, xlabel='Residual logit', ylabel='Count')
        panels[i].legend(title='K', fontsize=8)
    fig.supxlabel('Error of the corresponding text branch (truth − prior)')
    save(fig, 'errors')
    save(hist, 'residuals')
