"""CPU-only 24-layer summary figures (Token Atlas, Spatial Atlas, Layer Histogram) for Q, P, and S_pos."""
from __future__ import annotations

import json
from pathlib import Path
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm

CAMERAS = ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')
_STYLE = {
    'font.family': 'DejaVu Sans',
    'font.size': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'figure.facecolor': 'white',
}

METRIC_SPECS = (
    ('prior_q', 'Q_mean', 'Prior (Q: \\n) — mean over all 16,817 test samples'),
    ('posterior_p', 'P_mean', 'Posterior (P: Question) — mean over all 16,817 test samples'),
    ('priortr_s_pos', 'S_pos_mean', 'Prior-Corrected (S > 0) — mean over all 16,817 test samples'),
)


def _validate_mean(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (24, 1536) or not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError(f'Expected finite nonnegative [24, 1536] mean array, got {arr.shape}')
    return arr


def shared_scales(values: np.ndarray) -> dict:
    arr = _validate_mean(values)
    maximum = float(arr.max()) or 1.0
    positive = arr[arr > 0]
    minimum = float(positive.min()) if positive.size else maximum * 1e-6
    minimum = max(np.finfo(float).tiny, 10.0 ** np.floor(np.log10(minimum)))
    if minimum >= maximum:
        minimum = maximum / 10.0
    return dict(vmax=maximum, log_vmin=minimum, histogram_edges=np.linspace(0.0, maximum, 101))


def _export(fig, out_dir: Path, name: str, dpi: int = 240) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f'{name}.png', out_dir / f'{name}.pdf']
    try:
        for path in paths:
            fig.savefig(path, dpi=dpi, facecolor='white')
    finally:
        plt.close(fig)
    return paths


def plot_token_atlas(values: np.ndarray, out_dir: Path, name: str, title: str, *, scales: dict | None = None, dpi: int = 240):
    arr = _validate_mean(values)
    scales = shared_scales(arr) if scales is None else scales
    norm = LogNorm(scales['log_vmin'], scales['vmax'])
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(6, 4, figsize=(24, 23), layout='constrained')
        for layer, ax in enumerate(axes.flat):
            row = arr[layer]
            colors = plt.colormaps['viridis'](norm(np.ma.masked_equal(row, 0)))
            ax.bar(np.arange(1536), row, width=1, linewidth=0, color=colors)
            for boundary in range(256, 1536, 256):
                ax.axvline(boundary - 0.5, color='.7', lw=0.5)
            ax.set(
                yscale='log',
                ylim=(scales['log_vmin'], scales['vmax']),
                xlim=(-0.5, 1535.5),
                xlabel='Visual-token index',
                ylabel='Mean value (log)',
            )
            ax.set_xticks([0, 256, 512, 768, 1024, 1280, 1535])
            top = ax.secondary_xaxis('top')
            top.set_xticks(np.arange(6) * 256 + 127.5, CAMERAS, rotation=25, fontsize=6)
            top.tick_params(length=0)
            ax.set_title(f'Layer {layer}', pad=35)
        fig.suptitle(title)
        fig.colorbar(ScalarMappable(norm=norm, cmap='viridis'), ax=axes, label='Mean value (log)', shrink=0.6)
        return _export(fig, out_dir, name, dpi=dpi)


def plot_spatial_atlas(values: np.ndarray, out_dir: Path, name: str, title: str, *, scales: dict | None = None, dpi: int = 240):
    arr = _validate_mean(values)
    scales = shared_scales(arr) if scales is None else scales
    norm = LogNorm(scales['log_vmin'], scales['vmax'])
    cmap = plt.colormaps['viridis'].with_extremes(bad='lightgray')
    with plt.rc_context(_STYLE):
        fig = plt.figure(figsize=(28, 17), layout='constrained')
        grid = fig.add_gridspec(6, 5, width_ratios=[1, 1, 1, 1, 0.035])
        for layer in range(24):
            sub = fig.add_subfigure(grid[layer // 4, layer % 4])
            sub.suptitle(f'Layer {layer}')
            axes = sub.subplots(1, 6, gridspec_kw={'wspace': 0.05})
            for cam_idx, (cam_name, ax) in enumerate(zip(CAMERAS, axes)):
                patch = arr[layer, cam_idx * 256:(cam_idx + 1) * 256].reshape(16, 16)
                ax.imshow(np.ma.masked_equal(patch, 0), norm=norm, cmap=cmap, origin='upper', interpolation='none')
                ax.set_title(cam_name, rotation=30, fontsize=6)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_subplot(grid[:, 4]), label='Mean value (log; zero = gray)')
        fig.suptitle(title)
        return _export(fig, out_dir, name, dpi=dpi)


def plot_layer_histogram(values: np.ndarray, out_dir: Path, name: str, title: str, *, scales: dict | None = None, dpi: int = 240):
    arr = _validate_mean(values)
    scales = shared_scales(arr) if scales is None else scales
    edges = scales['histogram_edges']
    counts = np.stack([np.histogram(row, edges)[0] for row in arr])
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(11, 7), layout='constrained')
        im = ax.imshow(
            np.ma.masked_equal(counts.T, 0),
            origin='lower',
            aspect='auto',
            interpolation='none',
            extent=(-0.5, 23.5, edges[0], edges[-1]),
            cmap='magma',
            norm=LogNorm(1, max(2, int(counts.max()))),
        )
        ax.set(title=title, xlabel='Layer', ylabel='Mean visual-token value')
        ax.set_xticks(range(24))
        fig.colorbar(im, ax=ax, label='Visual-position count (log)')
        return _export(fig, out_dir, name, dpi=dpi)


def plot_all_summaries(run_output, *, dpi: int = 240) -> dict:
    """Generate Token Atlas, Spatial Atlas, and Layer Histogram for all 3 metrics (Q, P, S_pos)."""
    root = Path(run_output)
    summary_npz = root / 'summary.npz'
    if not summary_npz.is_file():
        raise FileNotFoundError(f'Missing {summary_npz}; run finalize_results first.')
    fig_dir = root / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated = {}
    with np.load(summary_npz, allow_pickle=False) as data:
        for prefix, key, label in METRIC_SPECS:
            mean = data[key]
            scales = shared_scales(mean)
            paths = []
            paths += plot_token_atlas(mean, fig_dir, f'{prefix}_token_atlas', f'Token Atlas — {label}', scales=scales, dpi=dpi)
            paths += plot_spatial_atlas(mean, fig_dir, f'{prefix}_spatial_atlas', f'Spatial Atlas — {label}', scales=scales, dpi=dpi)
            paths += plot_layer_histogram(mean, fig_dir, f'{prefix}_layer_histogram', f'Layer Histogram — {label}', scales=scales, dpi=dpi)
            generated[prefix] = [str(p) for p in paths]
    return generated


def bundle_figures(run_output, zip_name: str = 'priortr_figures.zip') -> Path:
    root = Path(run_output)
    fig_dir = root / 'figures'
    zip_path = root / zip_name
    files = sorted(p for p in fig_dir.iterdir() if p.is_file() and p.suffix in ('.png', '.pdf'))
    if not files:
        raise FileNotFoundError(f'No figures found in {fig_dir}; call plot_all_summaries first.')
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED) as archive:
        for p in files:
            archive.write(p, p.name)
        summary_json = root / 'summary.json'
        if summary_json.is_file():
            archive.write(summary_json, 'summary.json')
    return zip_path


def bundle_exports(run_output, zip_name: str = 'priortr_exports.zip', *, cleanup_shards: bool = True) -> Path:
    """Package the 3 finalized float16 score arrays (Q, P, S) + manifest + summary into one ZIP.

    Optionally removes the temporary `shards/` directory first (only after verifying
    `complete.json` and all export files exist) to stay comfortably within Kaggle's 20 GB disk limit.
    """
    import shutil

    root = Path(run_output)
    complete_path = root / 'complete.json'
    if not complete_path.is_file():
        raise FileNotFoundError(f'Missing {complete_path}; run finalize_results first.')

    required = [
        root / 'export' / 'prior_q.npy',
        root / 'export' / 'posterior_p.npy',
        root / 'export' / 'priortr_s.npy',
        root / 'export' / 'manifest.json',
        root / 'summary.npz',
        root / 'summary.json',
        complete_path,
    ]
    for path in required:
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f'Missing or empty finalized artifact: {path}')

    if cleanup_shards:
        shards_dir = root / 'shards'
        if shards_dir.is_dir():
            shutil.rmtree(shards_dir)

    zip_path = root / zip_name
    tmp_zip = root / (zip_name + '.tmp')
    try:
        with zipfile.ZipFile(tmp_zip, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for path in required:
                archive.write(path, path.relative_to(root).as_posix())
        tmp_zip.replace(zip_path)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()
    return zip_path
