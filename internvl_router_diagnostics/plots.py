"""Matplotlib visualisations for Experiments 1-5."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import K_VALUES


def plot_exp1_monotonicity(exp1, path):
    """Plot transition violation rates, negative delta-NLL rates, and Spearman distribution."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    transitions = exp1['transitions']
    labels = [t['transition'] for t in transitions]
    rates = [100.0 * t['violation_rate'] for t in transitions]
    axes[0].bar(labels, rates, color='#d95f02')
    axes[0].set_title('Monotonic Violation Rate by Transition')
    axes[0].set_ylabel('Violation rate (%)')
    axes[0].tick_params(axis='x', rotation=30)
    axes[0].grid(axis='y', alpha=0.3)

    per_k = exp1['per_k']
    ks = [str(r['k']) for r in per_k]
    neg_rates = [100.0 * r['negative_delta_nll_rate'] for r in per_k]
    axes[1].bar(ks, neg_rates, color='#7570b3')
    axes[1].set_title('Negative ΔNLL Rate by Budget K')
    axes[1].set_xlabel('Visual tokens K')
    axes[1].set_ylabel('ΔNLL < 0 rate (%)')
    axes[1].grid(axis='y', alpha=0.3)

    sp = np.asarray(exp1['spearman'], dtype=np.float64)
    sp = sp[np.isfinite(sp)]
    axes[2].hist(sp, bins=25, color='#1b9e77', edgecolor='white', alpha=0.85)
    axes[2].axvline(np.mean(sp), color='black', linestyle='--', label=f'Mean = {np.mean(sp):.3f}')
    axes[2].set_title('Per-QA Spearman(K, d_k)')
    axes[2].set_xlabel('Spearman ρ (expected < 0)')
    axes[2].set_ylabel('Count')
    axes[2].legend()
    axes[2].grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(Path(path), dpi=160)
    plt.close(fig)


def plot_exp2_variance(exp2, path):
    """Stacked bar chart of Between-template vs Within-template variance across K."""
    per_k = exp2['per_k']
    ks = [str(r['k']) for r in per_k]
    btw = np.array([r['between_var'] for r in per_k])
    wth = np.array([r['within_var'] for r in per_k])
    shares = [100.0 * r['between_share'] for r in per_k]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    axes[0].bar(ks, btw, label='Between-template Var', color='#2b8cbe')
    axes[0].bar(ks, wth, bottom=btw, label='Within-template Var', color='#f03b20', alpha=0.85)
    axes[0].set_title('Variance Decomposition of Degradation d_k')
    axes[0].set_xlabel('Visual tokens K')
    axes[0].set_ylabel('Variance')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)

    axes[1].bar(ks, shares, color='#2b8cbe')
    axes[1].set_ylim(0, 100)
    axes[1].set_title('Variance Explained by Template (%)')
    axes[1].set_xlabel('Visual tokens K')
    axes[1].set_ylabel('Between / Total (%)')
    for i, s in enumerate(shares):
        axes[1].text(i, s + 1.5, f'{s:.1f}%', ha='center', fontsize=9)
    axes[1].grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(Path(path), dpi=160)
    plt.close(fig)


def plot_pareto_comparison(results_by_split, methods, path, *, title='Pareto Comparison'):
    """Side-by-side Validation and Internal Test Pareto curves (Mean K vs Mean Degradation %)."""
    palette = {
        'Global Mean': ('#999999', ':'),
        'Task Mean': ('#a6761d', '-.'),
        'Template Mean': ('#e6ab02', '--'),
        'E0': ('#377eb8', '-'),
        'E1': ('#e41a1c', '-'),
        'R0': ('#4daf4a', '--'),
        'R1': ('#984ea3', '--'),
        'R2': ('#ff7f00', '-'),
        'Oracle': ('#000000', ':'),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), sharey=True)
    for ax, split_name, heading in zip(axes, ('val', 'test'), ('Validation', 'Internal Test')):
        split_res = results_by_split[split_name]
        oracle_drawn = False
        for name in methods:
            if name == 'Oracle':
                continue
            if name not in split_res:
                continue
            item = split_res[name]
            color, style = palette.get(name, ('#333333', '-'))
            sweep = item.get('sweep', [])
            if sweep:
                xs = [p['mean_k'] for p in sweep]
                ys = [p['deg_pct'] for p in sweep]
                ax.plot(xs, ys, linestyle=style, color=color, linewidth=1.8, label=name)
            op = item['router']
            ax.scatter([op['mean_k']], [op['deg_pct']], color=color, s=55, zorder=5, edgecolor='white')
            if not oracle_drawn and 'oracle_sweep' in item:
                ox = [p['mean_k'] for p in item['oracle_sweep']]
                oy = [p['deg_pct'] for p in item['oracle_sweep']]
                ax.plot(ox, oy, linestyle=':', color='black', linewidth=1.6, label='Oracle')
                oracle_drawn = True
        ax.set_title(f'{title} · {heading}')
        ax.set_xlabel('Mean visual tokens K')
        ax.set_ylabel('Mean Degradation (%)')
        ax.set_xlim(0, 260)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(Path(path), dpi=160)
    plt.close(fig)


def plot_exp4_stability(exp4, path):
    """Compare token-selection variance sigma^2_{i,k} against within-template variance across K."""
    per_k = exp4['per_k']
    ks = [str(r['k']) for r in per_k]
    x = np.arange(len(ks))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(x - width / 2, [r['sel_var_dnll'] for r in per_k], width, label='Selection Var σ² (V0–V3)', color='#d95f02')
    axes[0].bar(x + width / 2, [r['within_tpl_var_dnll_full'] for r in per_k], width, label='Within-template Var (full)', color='#1f78b4')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ks)
    axes[0].set_title('ΔNLL Selection Variance vs Within-Template Variance')
    axes[0].set_xlabel('Visual tokens K')
    axes[0].set_ylabel('Variance')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)

    for vname, color in (('V1', '#66c2a5'), ('V2', '#fc8d62'), ('V3', '#8da0cb')):
        axes[1].plot(ks, [r[f'{vname}_mae_dnll'] for r in per_k], marker='o', label=f'{vname} vs V0', color=color)
    axes[1].set_title('Mean |ΔNLL(V_m) − ΔNLL(V0)| by Perturbation')
    axes[1].set_xlabel('Visual tokens K')
    axes[1].set_ylabel('MAE (ΔNLL)')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(Path(path), dpi=160)
    plt.close(fig)


def plot_exp5_residual_r2(reports, path):
    """Plot per-K residual R2 for R0, R1, R2 on validation and internal test."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    ks = [str(k) for k in K_VALUES]
    colors = {'R0': '#4daf4a', 'R1': '#984ea3', 'R2': '#ff7f00'}
    for ax, split_name, heading in zip(axes, ('val', 'test'), ('Validation', 'Internal Test')):
        for name, rep in reports.items():
            r2s = rep[split_name]['res_r2_per_k']
            ax.plot(ks, r2s, marker='o', linewidth=1.8, color=colors.get(name, '#333333'),
                    label=f"{name} (mean={rep[split_name]['res_r2_mean']:.4f})")
        ax.axhline(0.0, color='black', linestyle='--', linewidth=1.0)
        ax.set_title(f'Experiment 5 · Residual R² ({heading})')
        ax.set_xlabel('Visual tokens K')
        ax.set_ylabel('Residual R²')
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(path), dpi=160)
    plt.close(fig)
