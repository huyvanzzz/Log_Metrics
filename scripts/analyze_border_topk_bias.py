"""CPU-only 2D border (60 tokens/cam, 360 total) Top-64 positional-bias check for Layers 16, 17, 18.

Reads the existing last-prompt attention export `(N, 24, 1536)` directly on CPU — no model or GPU needed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CAMERAS = ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')
GRID = 16
TOKENS_PER_CAM = GRID * GRID  # 256
VISUAL = 6 * TOKENS_PER_CAM   # 1536
LAYERS = (16, 17, 18)


def find_attention_file(path: str = '') -> Path:
    if path:
        p = Path(path)
        if p.is_file():
            return p.resolve()
        if (p / 'attention.npy').is_file():
            return (p / 'attention.npy').resolve()
        matches = list(p.rglob('attention.npy'))
        if len(matches) == 1:
            return matches[0].resolve()
        raise FileNotFoundError(f'Expected 1 attention.npy under {p}, found {len(matches)}')

    candidates = []
    for root in (Path('/kaggle/input'), Path('/kaggle/working')):
        if root.exists():
            for f in root.rglob('attention.npy'):
                try:
                    arr = np.load(f, mmap_mode='r')
                    if arr.ndim == 3 and arr.shape[1:] == (24, VISUAL):
                        candidates.append(f.resolve())
                except Exception:
                    continue
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f'Found {len(candidates)} (N,24,1536) attention.npy files: {candidates}. Pass --export explicitly.'
        )
    return candidates[0]


def build_border_masks() -> dict[str, np.ndarray]:
    """Boolean masks of shape (1536,) strictly for the 60-token 2D outer border of each 16x16 camera."""
    border_2d = np.zeros((GRID, GRID), dtype=bool)
    border_2d[0, :] = True
    border_2d[-1, :] = True
    border_2d[:, 0] = True
    border_2d[:, -1] = True

    top_row = np.zeros((GRID, GRID), dtype=bool)
    top_row[0, :] = True
    bot_row = np.zeros((GRID, GRID), dtype=bool)
    bot_row[-1, :] = True
    left_col = np.zeros((GRID, GRID), dtype=bool)
    left_col[:, 0] = True
    right_col = np.zeros((GRID, GRID), dtype=bool)
    right_col[:, -1] = True

    corners = np.zeros((GRID, GRID), dtype=bool)
    corners[0, 0] = corners[0, -1] = corners[-1, 0] = corners[-1, -1] = True

    def tile6(m2d: np.ndarray) -> np.ndarray:
        return np.tile(m2d.reshape(-1), 6)

    return {
        'border_2d': tile6(border_2d),   # 60 * 6 = 360 / 1536 = 23.4375%
        'top_row': tile6(top_row),       # 16 * 6 = 96  / 1536 = 6.25%
        'bottom_row': tile6(bot_row),    # 16 * 6 = 96  / 1536 = 6.25%
        'left_col': tile6(left_col),     # 16 * 6 = 96  / 1536 = 6.25%
        'right_col': tile6(right_col),   # 16 * 6 = 96  / 1536 = 6.25%
        'corners_4': tile6(corners),     # 4  * 6 = 24  / 1536 = 1.5625%
    }


def analyze_border_layers(attn_path: Path, *, layers=LAYERS, top_k: int = 64, chunk: int = 512) -> dict:
    arr = np.load(attn_path, mmap_mode='r')
    if arr.ndim != 3 or arr.shape[2] != VISUAL:
        raise ValueError(f'Unexpected attention shape: {arr.shape}')
    n_samples = int(arr.shape[0])
    masks = build_border_masks()
    border_mask = masks['border_2d']
    border_indices = np.flatnonzero(border_mask)

    results = {}
    for layer in layers:
        freq_counts = np.zeros(VISUAL, dtype=np.int64)
        region_topk_counts = {name: 0 for name in masks}
        region_mass_sum = {name: 0.0 for name in masks}
        total_vis_mass_sum = 0.0
        cam_border_topk = np.zeros(6, dtype=np.int64)
        samples_with_any_border = 0

        for start in range(0, n_samples, chunk):
            end = min(start + chunk, n_samples)
            block = np.asarray(arr[start:end, layer, :], dtype=np.float32)  # [B, 1536]
            topk_idx = np.argsort(-block, axis=1, kind='stable')[:, :top_k]  # [B, K]
            np.add.at(freq_counts, topk_idx.ravel(), 1)

            total_vis_mass_sum += float(block.sum(dtype=np.float64))
            for name, m in masks.items():
                region_topk_counts[name] += int(m[topk_idx].sum())
                region_mass_sum[name] += float(block[:, m].sum(dtype=np.float64))

            in_border = border_mask[topk_idx]  # [B, K]
            samples_with_any_border += int(in_border.any(axis=1).sum())
            cams = topk_idx // TOKENS_PER_CAM
            for c in range(6):
                cam_border_topk[c] += int((in_border & (cams == c)).sum())

        freq_pct = (freq_counts / n_samples) * 100.0  # [1536] % of samples where token is in Top-K
        total_slots = n_samples * top_k

        order = border_indices[np.argsort(-freq_pct[border_indices], kind='stable')]
        top_border_positions = []
        for idx in order[:15]:
            c = int(idx // TOKENS_PER_CAM)
            r, col = divmod(int(idx % TOKENS_PER_CAM), GRID)
            top_border_positions.append({
                'idx': int(idx),
                'camera': CAMERAS[c],
                'row': int(r),
                'col': int(col),
                'topk_sample_pct': round(float(freq_pct[idx]), 2),
            })

        results[int(layer)] = {
            'n_samples': n_samples,
            'top_k': top_k,
            'freq_pct': freq_pct,
            'samples_with_any_border_pct': round((samples_with_any_border / n_samples) * 100.0, 2),
            'topk_share_pct': {name: round((cnt / total_slots) * 100.0, 3) for name, cnt in region_topk_counts.items()},
            'topk_mean_tokens': {name: round(cnt / n_samples, 3) for name, cnt in region_topk_counts.items()},
            'mass_share_pct': {
                name: round((val / max(total_vis_mass_sum, 1e-12)) * 100.0, 3)
                for name, val in region_mass_sum.items()
            },
            'per_camera_border_mean_tokens': {
                CAMERAS[c]: round(float(cam_border_topk[c]) / n_samples, 3) for c in range(6)
            },
            'per_camera_border_share_pct': {
                CAMERAS[c]: round((float(cam_border_topk[c]) / total_slots) * 100.0, 3) for c in range(6)
            },
            'top_border_positions': top_border_positions,
        }
    return results


def plot_border_only(results: dict, out_dir: Path, *, show: bool = False) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = sorted(results.keys())
    top_k = results[layers[0]]['top_k']
    n_samples = results[layers[0]]['n_samples']
    border_mask = build_border_masks()['border_2d']

    # Mask interior 14x14 so ONLY the 60-pixel outer border of each 16x16 camera is plotted
    interior_mask = np.ones((GRID, GRID), dtype=bool)
    interior_mask[0, :] = interior_mask[-1, :] = interior_mask[:, 0] = interior_mask[:, -1] = False

    # Figure 1: Border-only 2D heatmaps (3 layers x 6 cameras)
    fig, axes = plt.subplots(len(layers), 6, figsize=(18, 3.2 * len(layers)), constrained_layout=True)
    if len(layers) == 1:
        axes = axes[None, :]
    vmax = max(float(results[l]['freq_pct'][border_mask].max()) for l in layers)
    vmax = max(vmax, 10.0)

    cmap = plt.cm.inferno.copy()
    cmap.set_bad(color='#f0f0f0')

    im = None
    for row_i, layer in enumerate(layers):
        freq_6 = results[layer]['freq_pct'].reshape(6, GRID, GRID)
        for cam_i, cam_name in enumerate(CAMERAS):
            ax = axes[row_i, cam_i]
            grid = np.ma.array(freq_6[cam_i], mask=interior_mask)
            im = ax.imshow(grid, cmap=cmap, vmin=0.0, vmax=vmax, interpolation='nearest')
            if row_i == 0:
                ax.set_title(cam_name, fontsize=11, fontweight='bold')
            if cam_i == 0:
                b_pct = results[layer]['topk_share_pct']['border_2d']
                b_tok = results[layer]['topk_mean_tokens']['border_2d']
                ax.set_ylabel(f'Layer {layer}\nBorder: {b_pct:.1f}% ({b_tok:.1f}/{top_k})', fontsize=10, fontweight='bold')
            ax.set_xticks([0, 15])
            ax.set_yticks([0, 15])
            for (r, c) in ((0, 0), (0, 15), (15, 0), (15, 15)):
                val = freq_6[cam_i, r, c]
                if val >= 5.0:
                    txt_color = 'black' if val > 0.65 * vmax else 'white'
                    ax.text(c, r, f'{val:.0f}', ha='center', va='center', fontsize=7.5, color=txt_color, fontweight='bold')

    cbar = fig.colorbar(im, ax=axes, shrink=0.88, pad=0.01)
    cbar.set_label(f'% of {n_samples:,} samples appearing in Top-{top_k} (60 Border Tokens / Cam)', fontsize=11)
    fig.suptitle(
        f'2D Border-Only Top-{top_k} Selection Rate Across 6 Cameras — Layers {layers} (N={n_samples:,})',
        fontsize=13, fontweight='bold',
    )
    fig1_path = out_dir / 'border_only_top64_heatmap_L16_L17_L18.png'
    fig.savefig(fig1_path, dpi=180, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)

    # Figure 2: Border-only summary charts (4 sides + corners | per-camera border share)
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.2), constrained_layout=True)

    region_keys = ['border_2d', 'top_row', 'bottom_row', 'left_col', 'right_col', 'corners_4']
    region_labels = [
        'All 2D Border\n(360 tok, rand 23.4%)',
        'Top Row\n(rand 6.25%)',
        'Bottom Row\n(rand 6.25%)',
        'Left Col\n(rand 6.25%)',
        'Right Col\n(rand 6.25%)',
        '4 Corners\n(rand 1.56%)',
    ]
    random_baselines = [23.44, 6.25, 6.25, 6.25, 6.25, 1.56]

    x = np.arange(len(region_keys))
    w = 0.25
    colors = ['#2b83ba', '#d7191c', '#fdae61']
    for i, layer in enumerate(layers):
        vals = [results[layer]['topk_share_pct'][k] for k in region_keys]
        bars = ax1.bar(x + (i - 1) * w, vals, width=w, label=f'Layer {layer}', color=colors[i % len(colors)])
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.35, f'{v:.1f}%', ha='center', va='bottom', fontsize=8)
    ax1.plot(x, random_baselines, 'k--o', markersize=4, linewidth=1.2, label='Uniform random baseline')
    ax1.set_xticks(x)
    ax1.set_xticklabels(region_labels, fontsize=8.5)
    ax1.set_ylabel(f'% of Top-{top_k} tokens falling on 2D border')
    ax1.set_title(f'2D Border Share Inside Top-{top_k} (L16 vs L17 vs L18)')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    cx = np.arange(6)
    for i, layer in enumerate(layers):
        vals = [results[layer]['per_camera_border_share_pct'][cam] for cam in CAMERAS]
        bars = ax2.bar(cx + (i - 1) * w, vals, width=w, label=f'Layer {layer}', color=colors[i % len(colors)])
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.15, f'{v:.1f}%', ha='center', va='bottom', fontsize=8)
    ax2.axhline(23.44 / 6.0, color='black', linestyle='--', linewidth=1.1, label='Uniform random (3.91%/cam)')
    ax2.set_xticks(cx)
    ax2.set_xticklabels(CAMERAS, fontsize=9)
    ax2.set_ylabel(f'% of Top-{top_k} tokens on that camera\'s border')
    ax2.set_title(f'Per-Camera 2D Border Share Inside Top-{top_k}')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    fig2_path = out_dir / 'border_only_top64_summary_L16_L17_L18.png'
    fig2.savefig(fig2_path, dpi=180, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig2)

    return fig1_path, fig2_path


def print_border_summary(results: dict):
    layers = sorted(results.keys())
    top_k = results[layers[0]]['top_k']
    print('=' * 102)
    print(
        f"{'Layer':>5} | {'Border %TopK':>12} | {'Border tok/64':>13} | {'Top%':>6} | {'Bot%':>6} | {'Left%':>6} | {'Right%':>6} | {'4Corn%':>6} | {'Mass%':>7}"
    )
    print('=' * 102)
    for l in layers:
        r = results[l]
        s = r['topk_share_pct']
        print(
            f"L{l:02d}   | {s['border_2d']:11.2f}% | {r['topk_mean_tokens']['border_2d']:13.2f} | "
            f"{s['top_row']:5.2f}% | {s['bottom_row']:5.2f}% | {s['left_col']:5.2f}% | {s['right_col']:5.2f}% | "
            f"{s['corners_4']:5.2f}% | {r['mass_share_pct']['border_2d']:6.2f}%"
        )
    print('=' * 102)
    for l in layers:
        print(f"\nTop-15 border positions appearing in Top-{top_k} for Layer {l}:")
        for item in results[l]['top_border_positions']:
            print(
                f"  idx={item['idx']:4d} | {item['camera']:11s} (r={item['row']:2d}, c={item['col']:2d}) -> {item['topk_sample_pct']:6.2f}% samples"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', default='', help='Path to prompt attention export directory or attention.npy')
    parser.add_argument('--out', default='border_bias_out', help='Output directory for PNGs & JSON')
    parser.add_argument('--top-k', type=int, default=64)
    args = parser.parse_args()

    attn_path = find_attention_file(args.export)
    print(f'Using attention file: {attn_path}')
    results = analyze_border_layers(attn_path, layers=LAYERS, top_k=args.top_k)
    print_border_summary(results)

    out_dir = Path(args.out)
    fig1, fig2 = plot_border_only(results, out_dir, show=False)

    json_ready = {
        str(l): {k: v for k, v in d.items() if k != 'freq_pct'}
        for l, d in results.items()
    }
    json_path = out_dir / 'border_bias_L16_L17_L18.json'
    json_path.write_text(json.dumps(json_ready, indent=2), encoding='utf-8')
    print(f'\nSaved:\n  {fig1}\n  {fig2}\n  {json_path}')


if __name__ == '__main__':
    main()
