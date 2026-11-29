"""Render rank agreement, positional patterns, and token-level examples."""

from collections import defaultdict
import random

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def render(directory, rows, measured, references, summary, *, examples, seed):
    mechanisms = list(dict.fromkeys(row['reference'] for row in summary))
    if not mechanisms:
        return
    chosen = {}
    for mechanism in mechanisms:
        table = [row for row in summary if row['reference'] == mechanism and row['spearman'] is not None]
        methods = defaultdict(list)
        for row in table:
            methods[row['method']].append(row)
        layered = {name: sorted(data, key=lambda row: row['layer']) for name, data in methods.items()
                   if data[0]['layer'] is not None}
        if layered:
            fig, ax = plt.subplots(figsize=(8, 4))
            for name, data in layered.items():
                ax.plot([row['layer'] for row in data], [row['spearman'] for row in data], marker='.', label=name)
            ax.set(xlabel='Decoder layer (one-based)', ylabel='Mean per-question Spearman', title=mechanism)
            ax.legend()
            save(fig, directory / f'layer_correlation_{mechanism}.png')

        best = [max(data, key=lambda row: row['spearman']) for data in methods.values()]
        best.sort(key=lambda row: row['spearman'])
        if not best:
            continue
        if mechanism == ('key_mask' if 'key_mask' in mechanisms else mechanisms[0]):
            chosen = {row['method']: row['layer'] for row in best}
        fig, ax = plt.subplots(figsize=(8, max(3, len(best) * .38)))
        for i, row in enumerate(best):
            mean = row['spearman']
            low, high = row['spearman_ci_low'], row['spearman_ci_high']
            ax.scatter(mean, i, color='tab:blue')
            if low is not None:
                ax.hlines(i, low, high, color='tab:blue')
        ax.set_yticks(range(len(best)), [label(row) for row in best])
        ax.axvline(0, color='0.75', linewidth=1)
        ax.set(xlabel='Mean per-question Spearman', title=f'{mechanism} (best observed layer for layered methods)')
        save(fig, directory / f'method_correlation_{mechanism}.png')

    positional = defaultdict(lambda: defaultdict(list))
    for data in measured:
        for curve in data['curves']:
            if curve['method'] not in chosen or chosen[curve['method']] != curve['layer']:
                continue
            values = percent_ranks(curve)
            buckets = defaultdict(list)
            for i, value in enumerate(values):
                if np.isfinite(value):
                    bins = min(9, (10 * i) // max(1, len(values)-1))
                    buckets[bins].append(value)
            for bucket, sample in buckets.items():
                positional[label(curve)][bucket].append(float(np.mean(sample)))
    if positional:
        fig, ax = plt.subplots(figsize=(9, 5))
        for name, bins in positional.items():
            x = sorted(bins)
            ax.plot(x, [np.mean(bins[i]) for i in x], marker='.', label=name)
        ax.set(xlabel='Relative question position (0 = start, 9 = end)', ylabel='Mean within-question importance rank')
        ax.legend()
        save(fig, directory / 'position_importance.png')

    for index in sorted(random.Random(seed).sample(range(len(rows)), min(examples, len(rows)))):
        row, data = rows[index], measured[index]
        labels, arrays = [], []
        for mechanism, result in references[row['eval_id']]['ablations'].items():
            labels.append(f'Reference {mechanism}')
            arrays.append(minmax(result['scores']))
        for curve in data['curves']:
            if curve['method'] in chosen and chosen[curve['method']] == curve['layer']:
                labels.append(label(curve))
                arrays.append(minmax(curve['scores']))
        tokens = [token['text'].replace('\n', '↵') for token in data['tokens']]
        fig, ax = plt.subplots(figsize=(max(9, 0.30 * len(tokens)), 2 + .34 * len(labels)))
        chart = ax.imshow(arrays, cmap='viridis', vmin=0, vmax=1, aspect='auto')
        ax.set_xticks(range(len(tokens)), tokens, rotation=90)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_title(f"DriveLM {row['eval_id']} · {row['question_type']}")
        fig.colorbar(chart, ax=ax, label='Within-row min–max importance')
        save(fig, directory / f"question_{row['eval_id']:05d}.png")


def label(curve):
    layer = curve['layer']
    return curve['method'] if layer is None else f"{curve['method']} · L{layer}"


def minmax(values):
    array = np.asarray(values, dtype=float)
    finite = np.isfinite(array)
    if finite.any():
        array[finite] -= array[finite].min()
        scale = array[finite].max()
        if scale:
            array[finite] /= scale
    return array


def percent_ranks(curve):
    ranks = np.asarray(curve['ranks'], dtype=float)
    return 1 - (ranks - 1) / max(1, np.isfinite(ranks).sum()-1)
