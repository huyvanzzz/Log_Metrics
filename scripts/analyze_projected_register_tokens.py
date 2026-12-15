"""CPU-only verification of ViT/projector register/global-summary tokens on projected.npy (before LLM).

Measures on all test frames (189 frames x 6 cameras = 1,134 images):
  1. L2 Norm Map ||x_i||_2 (16x16 pooled & per-camera)
  2. Leave-one-out Cosine Similarity cos(x_i, mean(X_{-i}))
  3. Held-out Global Reconstruction R^2 via dual Ridge regression (x_i -> mean(X_{-i})), split by frame (80/20).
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


def find_projected_file(path: str = '') -> Path:
    if path:
        p = Path(path)
        if p.is_file():
            return p.resolve()
        if (p / 'projected.npy').is_file():
            return (p / 'projected.npy').resolve()
        matches = list(p.rglob('projected.npy'))
        if len(matches) == 1:
            return matches[0].resolve()
        raise FileNotFoundError(f'Expected 1 projected.npy under {p}, found {len(matches)}')

    candidates = []
    for root in (Path('/kaggle/input'), Path('/kaggle/working')):
        if root.exists():
            for f in root.rglob('projected.npy'):
                try:
                    arr = np.load(f, mmap_mode='r')
                    if arr.ndim == 4 and arr.shape[1:] == (6, TOKENS_PER_CAM, 2048):
                        candidates.append(f.resolve())
                except Exception:
                    continue
    candidates = sorted(set(candidates))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f'Found {len(candidates)} projected.npy files: {candidates}. Pass --cache explicitly.'
        )
    return candidates[0]


def _border_and_corner_masks() -> tuple[np.ndarray, np.ndarray]:
    border = np.zeros((GRID, GRID), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    corners = np.zeros((GRID, GRID), dtype=bool)
    corners[0, 0] = corners[0, -1] = corners[-1, 0] = corners[-1, -1] = True
    return border.reshape(-1), corners.reshape(-1)


def analyze_projected_cache(proj_path: Path, *, max_frames: int | None = None, seed: int = 42, ridge_rel: float = 0.1) -> dict:
    arr = np.load(proj_path, mmap_mode='r')
    if arr.ndim != 4 or arr.shape[1:] != (6, TOKENS_PER_CAM, 2048):
        raise ValueError(f'Unexpected projected.npy shape: {arr.shape}')

    n_frames = int(arr.shape[0]) if max_frames is None else min(int(arr.shape[0]), int(max_frames))
    # Load into float32 (189 * 6 * 256 * 2048 * 4 bytes ~ 2.38 GB; safe on Kaggle 13-30 GB RAM)
    # To stay super memory-friendly even on larger caches, compute norms & cosine in chunks first.
    norm_sum = np.zeros((6, TOKENS_PER_CAM), dtype=np.float64)
    cos_sum = np.zeros((6, TOKENS_PER_CAM), dtype=np.float64)

    for fi in range(n_frames):
        frame = np.asarray(arr[fi], dtype=np.float32)  # [6, 256, 2048]
        norms = np.linalg.norm(frame, axis=-1)  # [6, 256]
        norm_sum += norms

        # Leave-one-out global image mean: mean(X_{-i}) = (sum(X) - X_i) / 255
        img_sum = frame.sum(axis=1, keepdims=True)  # [6, 1, 2048]
        loo_mean = (img_sum - frame) / float(TOKENS_PER_CAM - 1)  # [6, 256, 2048]
        loo_norms = np.linalg.norm(loo_mean, axis=-1)  # [6, 256]
        dots = np.einsum('ctd,ctd->ct', frame, loo_mean)
        cos = dots / np.maximum(norms * loo_norms, 1e-12)
        cos_sum += cos

    mean_norm_per_cam = (norm_sum / n_frames).reshape(6, GRID, GRID)
    mean_cos_per_cam = (cos_sum / n_frames).reshape(6, GRID, GRID)
    mean_norm_16 = mean_norm_per_cam.mean(axis=0)  # [16, 16]
    mean_cos_16 = mean_cos_per_cam.mean(axis=0)    # [16, 16]

    # Method 2b: Held-out Global Reconstruction R^2 via dual Ridge regression (split by frame 80/20)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_frames)
    n_train = max(1, int(round(0.8 * n_frames)))
    if n_train >= n_frames:
        n_train = n_frames - 1
    tr_frames = np.sort(perm[:n_train])
    te_frames = np.sort(perm[n_train:])

    # Precompute global image sum for train & test images: [N_img, 2048]
    def _load_img_sums(frame_ids):
        sums = np.empty((len(frame_ids) * 6, 2048), dtype=np.float32)
        for idx, fi in enumerate(frame_ids):
            f32 = np.asarray(arr[fi], dtype=np.float32)
            sums[idx * 6:(idx + 1) * 6] = f32.sum(axis=1)
        return sums

    tr_img_sums = _load_img_sums(tr_frames)  # [N_tr, 2048]
    te_img_sums = _load_img_sums(te_frames)  # [N_te, 2048]
    n_tr_imgs = tr_img_sums.shape[0]
    eye_tr = np.eye(n_tr_imgs, dtype=np.float32)

    r2_flat = np.zeros(TOKENS_PER_CAM, dtype=np.float64)
    # Process positions in batches of 16 to keep peak RAM tiny
    for p_start in range(0, TOKENS_PER_CAM, 16):
        p_end = min(p_start + 16, TOKENS_PER_CAM)
        block_len = p_end - p_start
        x_tr_block = np.empty((n_tr_imgs, block_len, 2048), dtype=np.float32)
        for idx, fi in enumerate(tr_frames):
            x_tr_block[idx * 6:(idx + 1) * 6] = np.asarray(arr[fi, :, p_start:p_end, :], dtype=np.float32)

        x_te_block = np.empty((te_img_sums.shape[0], block_len, 2048), dtype=np.float32)
        for idx, fi in enumerate(te_frames):
            x_te_block[idx * 6:(idx + 1) * 6] = np.asarray(arr[fi, :, p_start:p_end, :], dtype=np.float32)

        for offset in range(block_len):
            p = p_start + offset
            X_tr = x_tr_block[:, offset, :]  # [N_tr, 2048]
            X_te = x_te_block[:, offset, :]  # [N_te, 2048]
            Y_tr = (tr_img_sums - X_tr) / float(TOKENS_PER_CAM - 1)
            Y_te = (te_img_sums - X_te) / float(TOKENS_PER_CAM - 1)

            x_mu = X_tr.mean(axis=0, keepdims=True)
            y_mu = Y_tr.mean(axis=0, keepdims=True)
            Xc_tr = X_tr - x_mu
            Yc_tr = Y_tr - y_mu
            Xc_te = X_te - x_mu
            Yc_te = Y_te - y_mu

            # Dual Ridge: K = Xc_tr @ Xc_tr.T; alpha = ridge_rel * mean(diag(K))
            K_tr = Xc_tr @ Xc_tr.T  # [N_tr, N_tr]
            alpha = float(ridge_rel * np.trace(K_tr) / max(n_tr_imgs, 1))
            alpha = max(alpha, 1e-6)
            dual_coef = np.linalg.solve(K_tr + alpha * eye_tr, Yc_tr)  # [N_tr, 2048]
            Y_pred = (Xc_te @ Xc_tr.T) @ dual_coef  # [N_te, 2048]

            ss_res = float(np.sum((Yc_te - Y_pred) ** 2, dtype=np.float64))
            ss_tot = float(np.sum(Yc_te ** 2, dtype=np.float64))
            r2_flat[p] = 1.0 - (ss_res / max(ss_tot, 1e-12))

    r2_16 = r2_flat.reshape(GRID, GRID)
    border_m, corner_m = _border_and_corner_masks()
    interior_m = ~border_m

    def _group_stats(grid_16: np.ndarray) -> dict:
        flat = grid_16.reshape(-1)
        return {
            'all_mean': round(float(flat.mean()), 4),
            'interior_mean': round(float(flat[interior_m].mean()), 4),
            'interior_median': round(float(np.median(flat[interior_m])), 4),
            'border_mean': round(float(flat[border_m].mean()), 4),
            'corners_4_mean': round(float(flat[corner_m].mean()), 4),
            'pos_0_0': round(float(grid_16[0, 0]), 4),
            'pos_0_15': round(float(grid_16[0, 15]), 4),
            'pos_15_0': round(float(grid_16[15, 0]), 4),
            'pos_15_1': round(float(grid_16[15, 1]), 4),
            'pos_15_15': round(float(grid_16[15, 15]), 4),
        }

    def _top_positions(grid_16: np.ndarray, k: int = 12) -> list[dict]:
        flat = grid_16.reshape(-1)
        order = np.argsort(-flat, kind='stable')[:k]
        out = []
        for idx in order:
            r, c = divmod(int(idx), GRID)
            out.append({
                'idx': int(idx),
                'row': int(r),
                'col': int(c),
                'is_border': bool(border_m[idx]),
                'value': round(float(flat[idx]), 4),
            })
        return out

    return {
        'n_frames': n_frames,
        'n_images': n_frames * 6,
        'train_frames': int(len(tr_frames)),
        'test_frames': int(len(te_frames)),
        'ridge_rel': ridge_rel,
        'mean_norm_16': mean_norm_16,
        'mean_cos_16': mean_cos_16,
        'r2_16': r2_16,
        'mean_norm_per_cam': mean_norm_per_cam,
        'mean_cos_per_cam': mean_cos_per_cam,
        'summary': {
            'l2_norm': _group_stats(mean_norm_16),
            'loo_cosine': _group_stats(mean_cos_16),
            'global_r2': _group_stats(r2_16),
        },
        'top_l2_norm': _top_positions(mean_norm_16),
        'top_loo_cosine': _top_positions(mean_cos_16),
        'top_global_r2': _top_positions(r2_16),
    }


def plot_register_results(res: dict, out_dir: Path, *, show: bool = False) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_imgs = res['n_images']
    n_fr = res['n_frames']

    # Figure 1: 3 side-by-side 16x16 maps (L2 Norm, Leave-One-Out Cosine, Global Reconstruction R^2)
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), constrained_layout=True)
    panels = [
        (res['mean_norm_16'], '1. Mean L2 Norm ||x_i||_2\n(Before LLM — ViT + Projector)', 'magma', '{:.1f}'),
        (res['mean_cos_16'], '2. Leave-One-Out Cosine cos(x_i, mean(X_{-i}))\n(Alignment with Global Image Mean)', 'viridis', '{:.2f}'),
        (res['r2_16'], f"3. Global Reconstruction R^2 (x_i -> mean(X_{{-i}}))\n(Held-out {res['test_frames']} frames = {res['test_frames']*6} imgs)", 'plasma', '{:.2f}'),
    ]
    highlight_pts = ((0, 0), (0, 15), (15, 0), (15, 1), (15, 15))
    for ax, (grid, title, cmap_name, fmt) in zip(axes, panels):
        im = ax.imshow(grid, cmap=cmap_name, interpolation='nearest')
        ax.set_title(title, fontsize=10.5, fontweight='bold')
        ax.set_xticks([0, 5, 10, 15])
        ax.set_yticks([0, 5, 10, 15])
        ax.set_xlabel('Col (0..15)')
        ax.set_ylabel('Row (0..15)')
        mid = 0.5 * (float(grid.min()) + float(grid.max()))
        for (r, c) in highlight_pts:
            v = float(grid[r, c])
            txt_c = 'black' if v > mid else 'white'
            ax.text(c, r, fmt.format(v), ha='center', va='center', fontsize=7.5, color=txt_c, fontweight='bold')
        fig.colorbar(im, ax=ax, shrink=0.82)

    fig.suptitle(f'Pre-LLM Visual Token Analysis on Test Cache ({n_fr} frames = {n_imgs} images, 16x16 Grid)', fontsize=13, fontweight='bold')
    fig1_path = out_dir / 'projected_register_maps_16x16.png'
    fig.savefig(fig1_path, dpi=180, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)

    # Figure 2: Per-camera 16x16 L2 Norm (row 0) & LOO Cosine (row 1)
    fig2, axes2 = plt.subplots(2, 6, figsize=(18, 6.2), constrained_layout=True)
    n_min, n_max = float(res['mean_norm_per_cam'].min()), float(res['mean_norm_per_cam'].max())
    c_min, c_max = float(res['mean_cos_per_cam'].min()), float(res['mean_cos_per_cam'].max())
    im0 = im1 = None
    for ci, cname in enumerate(CAMERAS):
        im0 = axes2[0, ci].imshow(res['mean_norm_per_cam'][ci], cmap='magma', vmin=n_min, vmax=n_max, interpolation='nearest')
        axes2[0, ci].set_title(cname, fontsize=10.5, fontweight='bold')
        axes2[0, ci].set_xticks([0, 15])
        axes2[0, ci].set_yticks([0, 15])
        if ci == 0:
            axes2[0, ci].set_ylabel('Mean L2 Norm', fontsize=10, fontweight='bold')

        im1 = axes2[1, ci].imshow(res['mean_cos_per_cam'][ci], cmap='viridis', vmin=c_min, vmax=c_max, interpolation='nearest')
        axes2[1, ci].set_xticks([0, 15])
        axes2[1, ci].set_yticks([0, 15])
        if ci == 0:
            axes2[1, ci].set_ylabel('LOO Cosine Sim', fontsize=10, fontweight='bold')

    fig2.colorbar(im0, ax=axes2[0, :], shrink=0.85, pad=0.01)
    fig2.colorbar(im1, ax=axes2[1, :], shrink=0.85, pad=0.01)
    fig2.suptitle(f'Per-Camera Pre-LLM L2 Norm & Global Mean Cosine ({n_fr} test frames)', fontsize=13, fontweight='bold')
    fig2_path = out_dir / 'projected_register_per_camera.png'
    fig2.savefig(fig2_path, dpi=180, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig2)

    return fig1_path, fig2_path


def print_register_summary(res: dict):
    print('=' * 106)
    print(f"PRE-LLM REGISTER / GLOBAL-SUMMARY CHECK ({res['n_frames']} frames = {res['n_images']} imgs | Ridge split {res['train_frames']}/{res['test_frames']} frames)")
    print('=' * 106)
    print(f"{'Metric':>12} | {'Interior':>8} | {'Border':>8} | {'4Corners':>8} | {'(0,0)':>7} | {'(0,15)':>7} | {'(15,0)':>7} | {'(15,1)':>7} | {'(15,15)':>7}")
    print('-' * 106)
    for key, label in (('l2_norm', 'L2 Norm'), ('loo_cosine', 'LOO Cos'), ('global_r2', 'Global R2')):
        s = res['summary'][key]
        print(
            f"{label:>12} | {s['interior_mean']:8.4f} | {s['border_mean']:8.4f} | {s['corners_4_mean']:8.4f} | "
            f"{s['pos_0_0']:7.4f} | {s['pos_0_15']:7.4f} | {s['pos_15_0']:7.4f} | {s['pos_15_1']:7.4f} | {s['pos_15_15']:7.4f}"
        )
    print('=' * 106)
    for title, key in (('Top-10 L2 Norm positions', 'top_l2_norm'), ('Top-10 LOO Cosine positions', 'top_loo_cosine'), ('Top-10 Global R^2 positions', 'top_global_r2')):
        print(f"\n{title}:")
        for item in res[key][:10]:
            tag = 'BORDER' if item['is_border'] else 'inside'
            print(f"  (r={item['row']:2d}, c={item['col']:2d}) [{tag}] -> {item['value']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', default='', help='Path to projected cache directory or projected.npy')
    parser.add_argument('--out', default='projected_register_out', help='Output directory for PNGs & JSON')
    parser.add_argument('--max-frames', type=int, default=None)
    args = parser.parse_args()

    proj_path = find_projected_file(args.cache)
    print(f'Using projected cache: {proj_path}')
    res = analyze_projected_cache(proj_path, max_frames=args.max_frames)
    print_register_summary(res)

    out_dir = Path(args.out)
    fig1, fig2 = plot_register_results(res, out_dir, show=False)

    json_ready = {
        k: v for k, v in res.items()
        if k not in ('mean_norm_16', 'mean_cos_16', 'r2_16', 'mean_norm_per_cam', 'mean_cos_per_cam')
    }
    json_path = out_dir / 'projected_register_summary.json'
    json_path.write_text(json.dumps(json_ready, indent=2), encoding='utf-8')
    print(f'\nSaved:\n  {fig1}\n  {fig2}\n  {json_path}')


if __name__ == '__main__':
    main()
