"""Figure 1-style 2x3 camera grid visualization for 24-layer PriorTR attention maps."""
from __future__ import annotations

from pathlib import Path
import textwrap
from typing import Dict, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .priortr import CAMERA_KEYS, TOKENS_PER_CAMERA, VISUAL_TOKENS

# Surround-view 2x3 layout:
# Top row:    Front-Left (cam 1) | Front (cam 0) | Front-Right (cam 2)
# Bottom row: Back-Left  (cam 4) | Back  (cam 3) | Back-Right  (cam 5)
GRID_2X3_LAYOUT = (
    (('Front-Left', 1, 'FL'), ('Front', 0, 'F'), ('Front-Right', 2, 'FR')),
    (('Back-Left', 4, 'BL'), ('Back', 3, 'B'), ('Back-Right', 5, 'BR')),
)


def build_2x3_composite(
    images: Dict[str, Image.Image],
    scores_1536: Optional[np.ndarray] = None,
    *,
    tile_size: int = 200,
    border: int = 2,
    cmap_name: str = 'jet',
    alpha: float = 0.55,
    percentile_clip: float = 99.5,
) -> np.ndarray:
    """Stitch the 6 camera views into a 2x3 composite RGB uint8 image with optional 16x16 heatmap overlay."""
    for cam in CAMERA_KEYS:
        if cam not in images:
            raise KeyError(f'Missing camera image: {cam}')

    cmap = plt.colormaps[cmap_name]
    vmax = None
    if scores_1536 is not None:
        arr = np.asarray(scores_1536, dtype=np.float32)
        if arr.shape != (VISUAL_TOKENS,):
            raise ValueError(f'Expected scores shape ({VISUAL_TOKENS},), got {arr.shape}')
        vmax = float(np.percentile(arr, percentile_clip)) if percentile_clip < 100.0 else float(arr.max())
        if vmax <= 0.0:
            vmax = 1e-12

    height = 2 * tile_size + border
    width = 3 * tile_size + 2 * border
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    for row_idx, row_specs in enumerate(GRID_2X3_LAYOUT):
        for col_idx, (cam_name, cam_idx, _short) in enumerate(row_specs):
            tile = images[cam_name].resize((tile_size, tile_size), Image.BICUBIC)
            rgb = np.asarray(tile, dtype=np.float32) / 255.0

            if scores_1536 is not None:
                patch = arr[cam_idx * TOKENS_PER_CAMERA:(cam_idx + 1) * TOKENS_PER_CAMERA].reshape(16, 16)
                normed = np.clip(patch / vmax, 0.0, 1.0)
                heat_u8 = (normed * 255.0).astype(np.uint8)
                heat_up = np.asarray(
                    Image.fromarray(heat_u8).resize((tile_size, tile_size), Image.BICUBIC),
                    dtype=np.float32,
                ) / 255.0
                heat_rgb = cmap(heat_up)[..., :3]
                rgb = (1.0 - alpha) * rgb + alpha * heat_rgb

            y0 = row_idx * (tile_size + border)
            x0 = col_idx * (tile_size + border)
            canvas[y0:y0 + tile_size, x0:x0 + tile_size] = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)

    return canvas


def plot_raw_sample(result: Dict[str, object], *, tile_size: int = 280, border: int = 2, show: bool = True):
    """Display the original 2x3 camera grid with question metadata and optional GT target bboxes."""
    from matplotlib.patches import Rectangle

    raw_grid = build_2x3_composite(result['images'], scores_1536=None, tile_size=tile_size, border=border)
    fig, ax = plt.subplots(figsize=(11, 7.2))
    ax.imshow(raw_grid)

    cam_to_rc = {
        cam_name: (r, c)
        for r, row_specs in enumerate(GRID_2X3_LAYOUT)
        for c, (cam_name, _cam_idx, _short) in enumerate(row_specs)
    }
    for target in (result.get('targets') or ()):
        cam = target.get('camera')
        bbox = target.get('bbox')
        if cam not in cam_to_rc or not bbox or len(bbox) != 4:
            continue
        r, c = cam_to_rc[cam]
        orig_size = target.get('image_size') or result['images'][cam].size
        orig_w, orig_h = float(orig_size[0]), float(orig_size[1])
        x0 = c * (tile_size + border)
        y0 = r * (tile_size + border)
        x1, y1, x2, y2 = [float(v) for v in bbox]
        rx = x0 + (x1 / orig_w) * tile_size
        ry = y0 + (y1 / orig_h) * tile_size
        rw = ((x2 - x1) / orig_w) * tile_size
        rh = ((y2 - y1) / orig_h) * tile_size
        ax.add_patch(Rectangle((rx, ry), rw, rh, fill=False, edgecolor='#00FF66', linewidth=2.2))
        label = str(target.get('description') or target.get('object_tag') or '').strip()
        if label:
            ax.text(
                rx,
                max(y0 + 10, ry - 4),
                label[:40],
                color='#00FF66',
                fontsize=7.5,
                fontweight='bold',
                bbox=dict(facecolor='black', alpha=0.55, edgecolor='none', pad=1.2),
            )

    ax.axis('off')
    ax.set_title(
        f"Sample #{result['sample_index']} ({result['sample_id']}) — 2x3 Cameras (FL | F | FR  /  BL | B | BR)\n"
        + textwrap.fill(f"Q: {result['question']}", width=105),
        fontsize=10,
        pad=8,
    )
    plt.tight_layout()
    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig


def plot_layers_block(
    result: Dict[str, object],
    layers: Iterable[int],
    *,
    cmap_name: str = 'jet',
    alpha: float = 0.55,
    percentile_clip: float = 99.5,
    tile_size: int = 180,
    save_path: Optional[Path] = None,
    show: bool = True,
):
    """Plot a vertical 8-row x 3-col block (Prior | Posterior | Prior-Corrected) like PriorTR Figure 1."""
    layer_list = [int(i) for i in layers]
    if not layer_list:
        raise ValueError('layers must be non-empty')

    columns = (
        ('Prior (Q: \\n)', 'Q'),
        ('Posterior (P: Question)', 'P'),
        ('Prior-Corrected (S > 0)', 'S_pos'),
    )

    nrows = len(layer_list)
    fig, axes = plt.subplots(nrows, 3, figsize=(15.5, 3.65 * nrows), squeeze=False)
    for row_idx, layer_idx in enumerate(layer_list):
        for col_idx, (col_title, key) in enumerate(columns):
            ax = axes[row_idx, col_idx]
            composite = build_2x3_composite(
                result['images'],
                scores_1536=result[key][layer_idx],
                tile_size=tile_size,
                cmap_name=cmap_name,
                alpha=alpha,
                percentile_clip=percentile_clip,
            )
            ax.imshow(composite)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row_idx == 0:
                ax.set_title(col_title, fontsize=12, fontweight='bold', pad=8)
            if col_idx == 0:
                ax.set_ylabel(f'Layer {layer_idx}', fontsize=11, fontweight='bold', rotation=90, labelpad=8)

    q_short = textwrap.shorten(str(result['question']), width=120, placeholder='...')
    fig.suptitle(
        f"Sample #{result['sample_index']} | Layers {layer_list[0]}–{layer_list[-1]} | 2x3 Grid (FL/F/FR over BL/B/BR)\n"
        f'Q: {q_short}',
        fontsize=12,
        y=1.003,
    )
    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches='tight', facecolor='white')
    if show:
        plt.show()
        plt.close(fig)
        return None
    return fig
