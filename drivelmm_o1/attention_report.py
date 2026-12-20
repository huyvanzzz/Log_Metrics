"""Per-layer attention statistics and figures for one saved attention export (attn_last.npy or attn_mean.npy), CPU only (numpy + matplotlib).

  python -m drivelmm_o1.attention_report --attn D:/.../attn_last.npy [--out results/attention]

The input is [samples, layers, image_tokens] float32: for every sample and layer the attention (mean over heads) of the stored query on the
image tokens (6 cameras x 256, camera-major, each camera a 16 x 16 row-major grid). Nothing here loads a model.

Measured for every layer (all samples weighted equally):
  mean attention per image token : mean over the samples and over all image tokens (all six cameras together), with the std across samples
  normalised entropy             : p = v / sum(v) over the image tokens, H = -sum p ln p / ln(image_tokens), in [0, 1]; mean over samples, std across samples
Plus the sample-mean map [layers, image_tokens] that the three atlas figures are drawn from.

The entropy formula is our choice: MVPruner (Fig. 2b) says "entropy of text-to-vision attention at each layer" without giving a formula.
For attn_mean the stored vector is already the mean over many queries, so its entropy is that of the averaged map (never lower than the
mean of the per-query entropies); attn_last is a single query. The figures say so."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

import numpy as np

VERSION = 1
IMAGE_TOKENS = 1536
TOKENS_PER_CAMERA = 256
GRID = 16
CAMERAS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT')   # order of the six images (data.CAMERAS)
MASS_TOLERANCE = 1e-3          # a float32 row of image attention can never add up to more than 1
HISTOGRAM_BINS = 100
DEFAULT_OUT = Path(__file__).resolve().parent.parent / 'results' / 'attention'
NOTES = {
    'attn_last': 'single query (last prompt token): the entropy is that of one attention row',
    'attn_mean': 'mean over the queries after </img>: the entropy is that of the averaged map, not the mean of per-query entropies',
}
DEFAULT_NOTE = 'entropy of the stored vector (one distribution over the image tokens per sample and layer)'


class AttentionError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------------------------- loading / checks

def load_attention(path):
    """Memory-mapped array, shape and dtype checked. The values are checked chunk by chunk in `summarize`."""
    path = Path(path)
    if not path.is_file():
        raise AttentionError(f'{path} does not exist')
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if array.ndim != 3 or array.shape[2] != IMAGE_TOKENS or min(array.shape[:2]) < 1:
        raise AttentionError(f'{path.name}: expected [samples, layers, {IMAGE_TOKENS}], got {list(array.shape)}')
    if array.dtype.kind != 'f':
        raise AttentionError(f'{path.name}: expected a float array, got {array.dtype}')
    return array


def check_chunk(chunk, start, name='attention'):
    """Raises with a count (and the first position) when the chunk holds anything that is not a usable attention row."""
    bad = ~np.isfinite(chunk)
    if bad.any():
        sample, layer = np.argwhere(bad.any(-1))[0]
        raise AttentionError(f'{name}: {int(bad.any(-1).sum())} (sample, layer) rows hold NaN/inf, first at sample {start + sample}, layer {layer}')
    if (chunk < 0).any():
        sample, layer = np.argwhere((chunk < 0).any(-1))[0]
        raise AttentionError(f'{name}: negative attention at sample {start + sample}, layer {layer}')
    mass = chunk.sum(-1, dtype=np.float64)
    empty = mass <= 0
    if empty.any():
        sample, layer = np.argwhere(empty)[0]
        raise AttentionError(f'{name}: {int(empty.sum())} (sample, layer) rows in this block have no attention at all (an unfinished run leaves '
                             f'rows of zeros), first at sample {start + sample}, layer {layer}; nothing was computed')
    if (mass > 1 + MASS_TOLERANCE).any():
        sample, layer = np.argwhere(mass > 1 + MASS_TOLERANCE)[0]
        raise AttentionError(f'{name}: image attention adds up to {mass[sample, layer]:.4f} > 1 at sample {start + sample}, layer {layer}')
    return mass


def normalized_entropy(values):
    """[..., V] non-negative with a positive sum -> [...] entropy of values / sum, divided by ln V (so the uniform vector gives 1)."""
    values = np.asarray(values, dtype=np.float64)
    p = values / values.sum(-1, keepdims=True)
    safe = np.where(p > 0, p, 1.0)
    return -(p * np.log(safe)).sum(-1) / math.log(values.shape[-1])


def file_sha256(path, block=1 << 24):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        while True:
            data = handle.read(block)
            if not data:
                return digest.hexdigest()
            digest.update(data)


# ---------------------------------------------------------------------------------------------------------------- statistics

def summarize(array, chunk=256, progress=None):
    """One pass over the file. Returns a dict of float64 arrays:
    mean_map [L, V]; attention_mean [L] and attention_std [L] (per-token mean of each sample, then mean / std over samples);
    entropy_mean [L] and entropy_std [L]; samples, layers."""
    samples, layers, tokens = array.shape
    total = np.zeros((layers, tokens), dtype=np.float64)
    per_sample_attention = np.empty((samples, layers), dtype=np.float64)
    per_sample_entropy = np.empty((samples, layers), dtype=np.float64)
    for start in range(0, samples, chunk):
        block = np.asarray(array[start:start + chunk])
        mass = check_chunk(block, start)
        block64 = block.astype(np.float64)
        total += block64.sum(0)
        per_sample_attention[start:start + len(block)] = mass / tokens
        per_sample_entropy[start:start + len(block)] = normalized_entropy(block64)
        if progress:
            progress(min(start + chunk, samples), samples)
    entropy = per_sample_entropy
    if not (np.isfinite(entropy).all() and entropy.min() >= -1e-9 and entropy.max() <= 1 + 1e-9):
        raise AttentionError('entropy left [0, 1]: the input is not a set of attention rows')
    return dict(mean_map=total / samples, attention_mean=per_sample_attention.mean(0), attention_std=per_sample_attention.std(0),
                entropy_mean=entropy.mean(0), entropy_std=entropy.std(0), samples=samples, layers=layers)


def histogram_counts(mean_map, bins=HISTOGRAM_BINS):
    """Common linear bins over all layers: counts [L, bins] of the V sample-mean values, and the bin edges."""
    edges = np.linspace(0.0, float(mean_map.max()), bins + 1)
    counts = np.stack([np.histogram(row, edges)[0] for row in mean_map])
    if not (counts.sum(1) == mean_map.shape[1]).all():
        raise AttentionError('histogram bins do not hold every token')
    return counts, edges


def shared_scales(mean_map):
    positive = mean_map[mean_map > 0]
    vmax = float(mean_map.max())
    vmin = max(np.finfo(float).tiny, 10.0 ** math.floor(math.log10(float(positive.min())))) if positive.size else vmax * 1e-6
    if vmin >= vmax:
        vmin = vmax / 10
    return dict(vmin=vmin, vmax=vmax)


# ---------------------------------------------------------------------------------------------------------------- figures

def _pyplot():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    return plt


_STYLE = {'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
          'figure.facecolor': 'white'}


def _export(fig, plt, directory, name, dpi):
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f'{name}.{ext}' for ext in ('png', 'pdf')]
    try:
        for path in paths:
            fig.savefig(path, dpi=dpi, facecolor='white')
    finally:
        plt.close(fig)
    return paths


def plot_curves(stats, label, note, directory, dpi=200):
    plt = _pyplot()
    layers = np.arange(stats['layers'])
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained')
        for ax, key, ylabel, title in ((axes[0], 'attention', 'Mean attention per image token', 'Attention on the image tokens (all 6 cameras)'),
                                       (axes[1], 'entropy', 'Normalised entropy  H / ln(1536)', 'Entropy of the attention over the image tokens')):
            mean, std = stats[f'{key}_mean'], stats[f'{key}_std']
            ax.fill_between(layers, mean - std, mean + std, alpha=0.2, linewidth=0, label='±1 std across samples')
            ax.plot(layers, mean, marker='o', markersize=3.5, linewidth=1.6, label='mean over samples')
            ax.set(xlabel='Layer', ylabel=ylabel, title=title, xlim=(-0.5, stats['layers'] - 0.5))
            ax.set_xticks(layers[::2] if stats['layers'] > 16 else layers)
            ax.grid(alpha=0.25)
        axes[0].set_ylim(bottom=0)
        axes[1].set_ylim(0, 1)
        axes[0].legend(frameon=False)
        fig.suptitle(f'{label}: {stats["samples"]} samples, {stats["layers"]} layers', fontsize=11)
        fig.text(0.5, -0.02, note, ha='center', fontsize=8, color='0.35')
        return _export(fig, plt, directory, 'curves', dpi)


def _grid(layers):
    columns = 4
    return math.ceil(layers / columns), columns


def plot_token_atlas(mean_map, label, directory, scales=None, dpi=150):
    plt = _pyplot()
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm
    layers, tokens = mean_map.shape
    scales = scales or shared_scales(mean_map)
    norm = LogNorm(scales['vmin'], scales['vmax'])
    rows, columns = _grid(layers)
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(rows, columns, figsize=(24, 3.9 * rows), layout='constrained', squeeze=False)
        for layer, ax in enumerate(axes.flat):
            if layer >= layers:
                ax.set_visible(False)
                continue
            row = mean_map[layer]
            ax.bar(np.arange(tokens), row, width=1, linewidth=0, color=plt.colormaps['viridis'](norm(np.ma.masked_equal(row, 0))))
            for boundary in range(TOKENS_PER_CAMERA, tokens, TOKENS_PER_CAMERA):
                ax.axvline(boundary - 0.5, color='0.7', lw=0.5)
            ax.set(yscale='log', ylim=(scales['vmin'], scales['vmax']), xlim=(-0.5, tokens - 0.5), xlabel='Image-token index',
                   ylabel='Mean attention (log)')
            ax.set_xticks([0, 256, 512, 768, 1024, 1280, 1535])
            top = ax.secondary_xaxis('top')
            top.set_xticks(np.arange(len(CAMERAS)) * TOKENS_PER_CAMERA + TOKENS_PER_CAMERA / 2 - 0.5, [c.replace('CAM_', '') for c in CAMERAS], rotation=25, fontsize=6)
            top.tick_params(length=0)
            ax.set_title(f'Layer {layer}', pad=35)
        fig.suptitle(f'{label}: sample-mean attention per image token')
        fig.colorbar(ScalarMappable(norm=norm, cmap='viridis'), ax=axes, label='Mean attention (log)', shrink=0.5)
        return _export(fig, plt, directory, 'token_atlas', dpi)


def plot_spatial_atlas(mean_map, label, directory, scales=None, dpi=150):
    plt = _pyplot()
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm
    layers = mean_map.shape[0]
    scales = scales or shared_scales(mean_map)
    norm = LogNorm(scales['vmin'], scales['vmax'])
    cmap = plt.colormaps['viridis'].with_extremes(bad='lightgray')
    rows, columns = _grid(layers)
    with plt.rc_context(_STYLE):
        fig = plt.figure(figsize=(28, 2.9 * rows), layout='constrained')
        grid = fig.add_gridspec(rows, columns + 1, width_ratios=[1] * columns + [0.035])
        for layer in range(layers):
            sub = fig.add_subfigure(grid[layer // columns, layer % columns])
            sub.suptitle(f'Layer {layer}')
            for camera, ax in enumerate(sub.subplots(1, len(CAMERAS), gridspec_kw={'wspace': 0.05})):
                cells = mean_map[layer, camera * TOKENS_PER_CAMERA:(camera + 1) * TOKENS_PER_CAMERA].reshape(GRID, GRID)
                ax.imshow(np.ma.masked_equal(cells, 0), norm=norm, cmap=cmap, origin='upper', interpolation='none')
                ax.set_title(CAMERAS[camera].replace('CAM_', ''), rotation=30, fontsize=6)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_subplot(grid[:, columns]), label='Mean attention (log; zero = gray)')
        fig.suptitle(f'{label}: sample-mean attention, 16 x 16 grid of each camera')
        return _export(fig, plt, directory, 'spatial_atlas', dpi)


def plot_layer_histogram(mean_map, label, directory, dpi=200):
    plt = _pyplot()
    from matplotlib.colors import LogNorm
    counts, edges = histogram_counts(mean_map)
    layers = mean_map.shape[0]
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(12, 7), layout='constrained')
        image = ax.imshow(np.ma.masked_equal(counts.T, 0), origin='lower', aspect='auto', interpolation='none',
                          extent=(-0.5, layers - 0.5, edges[0], edges[-1]), cmap='magma', norm=LogNorm(1, max(2, int(counts.max()))))
        ax.set(title=f'{label}: distribution of the sample-mean attention over the {mean_map.shape[1]} image tokens', xlabel='Layer',
               ylabel='Mean attention of a token')
        ax.set_xticks(range(0, layers, 2) if layers > 16 else range(layers))
        fig.colorbar(image, ax=ax, label='Number of image tokens (log)')
        return _export(fig, plt, directory, 'layer_histogram', dpi)


# ---------------------------------------------------------------------------------------------------------------- run

def label_and_note(path):
    stem = Path(path).stem
    return stem, NOTES.get(stem, DEFAULT_NOTE)


def make_zip(folder, zip_path):
    folder, zip_path = Path(folder), Path(zip_path)
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_STORED) as archive:
        for path in sorted(folder.rglob('*')):
            if path.is_file():
                archive.write(path, Path(folder.name) / path.relative_to(folder))
    return zip_path


def run(attn_path, out_root=None, chunk=256, log=print, with_hash=True):
    """Everything for one file -> out_root/attention_<stem>/ (+ out_root/attention_<stem>.zip). Returns (folder, zip, summary dict)."""
    attn_path = Path(attn_path)
    label, note = label_and_note(attn_path)
    array = load_attention(attn_path)
    log(f'{attn_path.name}: {array.shape[0]} samples x {array.shape[1]} layers x {array.shape[2]} image tokens, {array.dtype}')
    folder = Path(out_root or DEFAULT_OUT) / f'attention_{attn_path.stem}'
    folder.mkdir(parents=True, exist_ok=True)
    stats = summarize(array, chunk=chunk, progress=lambda done, total: log(f'  checked and summed {done}/{total}') if done == total or done % (chunk * 8) == 0 else None)
    np.savez(folder / 'summary.npz', mean_map=stats['mean_map'].astype(np.float32), attention_mean=stats['attention_mean'], attention_std=stats['attention_std'],
             entropy_mean=stats['entropy_mean'], entropy_std=stats['entropy_std'], samples=stats['samples'])
    figures = folder / 'figures'
    scales = shared_scales(stats['mean_map'])
    for name, make in (('curves', lambda: plot_curves(stats, label, note, figures)),
                       ('token atlas', lambda: plot_token_atlas(stats['mean_map'], label, figures, scales)),
                       ('spatial atlas', lambda: plot_spatial_atlas(stats['mean_map'], label, figures, scales)),
                       ('layer histogram', lambda: plot_layer_histogram(stats['mean_map'], label, figures))):
        make()
        log(f'  figure: {name}')
    summary = dict(
        version=VERSION, file=attn_path.name, sha256=file_sha256(attn_path) if with_hash else None, samples=stats['samples'], layers=stats['layers'],
        image_tokens=IMAGE_TOKENS, cameras=list(CAMERAS), entropy='p = v / sum(v) over the image tokens; H = -sum p ln p / ln(image_tokens); mean over samples',
        note=note, attention_mean=stats['attention_mean'].tolist(), attention_std=stats['attention_std'].tolist(),
        entropy_mean=stats['entropy_mean'].tolist(), entropy_std=stats['entropy_std'].tolist())
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    zip_path = make_zip(folder, folder.parent / f'{folder.name}.zip')
    log(f'  files: {folder}\n  zip:   {zip_path}')
    return folder, zip_path, summary


def format_table(summary):
    lines = ['layer  attention/token   entropy (mean +/- std)']
    for layer, (a, e, s) in enumerate(zip(summary['attention_mean'], summary['entropy_mean'], summary['entropy_std'])):
        lines.append(f'{layer:5d}  {a:15.4e}   {e:.4f} +/- {s:.4f}')
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--attn', required=True, help='attn_last.npy or attn_mean.npy ([samples, layers, 1536] float32)')
    parser.add_argument('--out', default=str(DEFAULT_OUT), help='folder for attention_<name>/ and its zip (default: results/attention in this repo)')
    parser.add_argument('--chunk', type=int, default=256, help='samples per block while reading')
    parser.add_argument('--no-hash', action='store_true', help='skip the sha256 of the input in summary.json')
    args = parser.parse_args(argv)
    try:
        _, _, summary = run(args.attn, args.out, chunk=args.chunk, with_hash=not args.no_hash)
    except AttentionError as error:
        print(f'\n{error}', file=sys.stderr)
        return 2
    print(summary['note'])
    print(format_table(summary))
    return 0


if __name__ == '__main__':
    sys.exit(main())
