"""Summary (Layer x 16 Head) heatmaps, taxonomy & consistency plots, and interactive per-head visualizers."""
from __future__ import annotations

import math
from pathlib import Path
import textwrap
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from internvl_priortr_vis.plotting import build_2x3_composite, plot_raw_sample

from .config import EPS, NUM_HEADS, VISUAL_TOKENS
from .metrics import build_bbox_masks, compute_spatial_entropy


def _draw_head_heatmap(
    ax,
    matrix: np.ndarray,
    layer_ids: Sequence[int],
    title: str,
    *,
    cmap: str = 'viridis',
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    fmt: str = '.2f',
    annotate: bool = True,
):
    """Draw a (L x 16) Layer-by-Head heatmap with GQA KV-pair dividers every 2 heads."""
    mat = np.asarray(matrix, dtype=np.float32)
    im = ax.imshow(mat, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, origin='upper')
    ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel('Attention Head (GQA KV pairs: 0-1, 2-3, ..., 14-15)', fontsize=9)
    ax.set_ylabel('LLM Layer', fontsize=9)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([f'H{h}' for h in range(mat.shape[1])], fontsize=7.5)
    ax.set_yticks(range(len(layer_ids)))
    ax.set_yticklabels([f'L{l:02d}' for l in layer_ids], fontsize=7.5)

    for boundary in range(2, mat.shape[1], 2):
        ax.axvline(boundary - 0.5, color='white', linestyle='--', linewidth=0.7, alpha=0.65)

    if annotate and mat.shape[0] <= 24:
        finite = mat[np.isfinite(mat)]
        mid = float(np.median(finite)) if finite.size else 0.5
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                if not math.isfinite(float(val)):
                    continue
                color = 'white' if val < mid else 'black'
                ax.text(c, r, format(float(val), fmt), ha='center', va='center', fontsize=5.8, color=color)
    plt.colorbar(im, ax=ax, fraction=0.032, pad=0.02)


def _save_fig(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return float('nan')
    x, y = x[valid], y[valid]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def generate_all_summary_figures(
    *,
    splits_summary: Dict[str, Dict[str, object]],
    ranking: Dict[str, Dict[str, object]],
    layer_ids: Sequence[int],
    output_dir: Path,
) -> List[Path]:
    """Generate all 9 summary PNG figures (Way 1: side-by-side P_last | P_mean + Q where relevant)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    wc = splits_summary['with_coords']
    wo = splits_summary['without_coords']
    rnd = splits_summary['random_test']
    row_h = max(4.5, 0.34 * len(layer_ids))
    saved: List[Path] = []

    # 1. Visual Mass (Q | P_last | P_mean)
    fig, axes = plt.subplots(1, 3, figsize=(21, row_h), squeeze=False)
    for idx, q in enumerate(('Q', 'P_last', 'P_mean')):
        _draw_head_heatmap(
            axes[0, idx],
            wc[q]['visual_mass_mean'],
            layer_ids,
            f'Visual Mass — {q} (with_coords)',
            cmap='magma',
            vmin=0.0,
            vmax=1.0,
        )
    fig.suptitle('Group 1: Visual Attention Mass S^(l,h) = sum(A_vis)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '01_visual_mass.png'))

    # 2. Token Entropy (Q | P_last | P_mean)
    fig, axes = plt.subplots(1, 3, figsize=(21, row_h), squeeze=False)
    for idx, q in enumerate(('Q', 'P_last', 'P_mean')):
        _draw_head_heatmap(
            axes[0, idx],
            wc[q]['token_entropy_mean'],
            layer_ids,
            f'Token Entropy (norm) — {q}',
            cmap='viridis',
            vmin=0.0,
            vmax=1.0,
        )
    fig.suptitle('Group 2a: Normalized Token Entropy H(a) / ln(1536) (Lower = Sharper)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '02_token_entropy.png'))

    # 3. Cross-Sample Positional Bias (Q | P_last | P_mean) on random_test
    fig, axes = plt.subplots(1, 3, figsize=(21, row_h), squeeze=False)
    for idx, q in enumerate(('Q', 'P_last', 'P_mean')):
        _draw_head_heatmap(
            axes[0, idx],
            rnd[q]['positional_bias'],
            layer_ids,
            f'Positional Bias — {q} (random_test)',
            cmap='inferno',
            vmin=0.0,
            vmax=1.0,
        )
    fig.suptitle('Group 3a: Cross-Sample Positional Bias = 1 - H(mean_map)/ln(1536) (Higher = Fixed Sink)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '03_positional_bias.png'))

    # 4. KL(P || Q) — 2x2 grid (with_coords & random_test) x (P_last | P_mean)
    fig, axes = plt.subplots(2, 2, figsize=(16, 1.85 * row_h), squeeze=False)
    kl_max = max(
        float(np.nanpercentile(wc['P_last']['kl_from_q_mean'], 99)),
        float(np.nanpercentile(wc['P_mean']['kl_from_q_mean'], 99)),
        1e-3,
    )
    for r_i, (sname, sdata) in enumerate((('with_coords', wc), ('random_test', rnd))):
        for c_i, q in enumerate(('P_last', 'P_mean')):
            _draw_head_heatmap(
                axes[r_i, c_i],
                sdata[q]['kl_from_q_mean'],
                layer_ids,
                f'KL({q} || Q) — {sname}',
                cmap='plasma',
                vmin=0.0,
                vmax=kl_max,
                fmt='.1f',
            )
    fig.suptitle('Group 3b: Question-Driven Shift KL(P || Q) (Higher = More Question-Adaptive)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '04_kl_divergence.png'))

    # 5. Localization (with_coords)
    fig, axes = plt.subplots(3, 2, figsize=(16, 2.7 * row_h), squeeze=False)
    lift_max = max(
        float(np.nanpercentile(wc['P_last']['bbox_lift'], 99)),
        float(np.nanpercentile(wc['P_mean']['bbox_lift'], 99)),
        2.0,
    )
    specs = (
        ('peak_acc_reachable', 'PeakAcc (reachable)', 'YlGn', 0.0, 1.0, '.2f'),
        ('in_bbox_energy_norm', 'In-BBox Energy (visual-norm)', 'YlGnBu', 0.0, None, '.2f'),
        ('bbox_lift', 'BBox Lift (vs random=1.0)', 'RdYlGn', 0.0, lift_max, '.1f'),
    )
    for r_i, (mkey, mlabel, cmap, vmin, vmax, fmt) in enumerate(specs):
        for c_i, q in enumerate(('P_last', 'P_mean')):
            _draw_head_heatmap(axes[r_i, c_i], wc[q][mkey], layer_ids, f'{mlabel} — {q}', cmap=cmap, vmin=vmin, vmax=vmax, fmt=fmt)
    fig.suptitle(
        f"Group 4a: Per-Head Localization on with_coords (n={wc['count']}, reachable={wc['reachable_count']})",
        fontsize=13,
        fontweight='bold',
        y=1.005,
    )
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '05_localization_with_coords.png'))

    # 6. Localization (without_coords, multi-target union)
    fig, axes = plt.subplots(3, 2, figsize=(16, 2.7 * row_h), squeeze=False)
    wo_lift_max = max(
        float(np.nanpercentile(wo['P_last']['bbox_lift'], 99)),
        float(np.nanpercentile(wo['P_mean']['bbox_lift'], 99)),
        2.0,
    )
    wo_specs = (
        ('peak_acc_all', 'PeakAcc (multi-target union)', 'YlGn', 0.0, 1.0, '.2f'),
        ('in_bbox_energy_norm', 'In-BBox Energy (union, norm)', 'YlGnBu', 0.0, None, '.2f'),
        ('bbox_lift', 'BBox Lift (union, random=1.0)', 'RdYlGn', 0.0, wo_lift_max, '.1f'),
    )
    for r_i, (mkey, mlabel, cmap, vmin, vmax, fmt) in enumerate(wo_specs):
        for c_i, q in enumerate(('P_last', 'P_mean')):
            _draw_head_heatmap(axes[r_i, c_i], wo[q][mkey], layer_ids, f'{mlabel} — {q}', cmap=cmap, vmin=vmin, vmax=vmax, fmt=fmt)
    fig.suptitle(
        f"Group 4b: Per-Head Localization on without_coords (n={wo['count']}, multi-target union)",
        fontsize=13,
        fontweight='bold',
        y=1.005,
    )
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '06_localization_without_coords.png'))

    # 7. Spatial Entropy (CVPR 2025)
    fig, axes = plt.subplots(1, 2, figsize=(16, row_h), squeeze=False)
    for idx, q in enumerate(('P_last', 'P_mean')):
        _draw_head_heatmap(
            axes[0, idx],
            wc[q]['spatial_entropy_mean'],
            layer_ids,
            f'Spatial Entropy (CVPR 2025) — {q}',
            cmap='viridis_r',
            vmin=0.0,
            vmax=None,
            fmt='.2f',
        )
    fig.suptitle(
        f"Group 2b: Spatial Entropy on {wc['spatial_sample_count']} Single-Object Samples (Lower = Tighter Cluster)",
        fontsize=13,
        fontweight='bold',
        y=1.01,
    )
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '07_spatial_entropy.png'))

    # 8. Head Taxonomy Scatter
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), squeeze=False)
    for idx, q in enumerate(('P_last', 'P_mean')):
        ax = axes[0, idx]
        x = rnd[q]['positional_bias'].reshape(-1)
        y = wc[q]['bbox_lift'].reshape(-1)
        mass = wc[q]['visual_mass_mean'].reshape(-1)
        layers_flat = np.repeat(np.asarray(layer_ids, dtype=np.float32), NUM_HEADS)
        sc = ax.scatter(
            x,
            y,
            s=30 + 260 * np.clip(mass, 0.0, 1.0),
            c=layers_flat,
            cmap='coolwarm',
            alpha=0.82,
            edgecolors='black',
            linewidths=0.4,
        )
        ax.axhline(1.0, color='gray', linestyle=':', linewidth=1.0)
        ax.set_xlabel('Cross-Sample Positional Bias (random_test)', fontsize=10)
        ax.set_ylabel('BBox Lift (with_coords)', fontsize=10)
        ax.set_title(f'Head Taxonomy — {q}', fontsize=11, fontweight='bold')
        ax.grid(alpha=0.25)

        for entry in ranking[q]['localization_heads'][:5]:
            ax.annotate(
                f"L{entry['layer']}H{entry['head']}",
                (entry['positional_bias'], entry['bbox_lift']),
                fontsize=7.5,
                fontweight='bold',
                color='#0B6E4F',
                xytext=(4, 4),
                textcoords='offset points',
            )
        for entry in ranking[q]['bias_sink_heads'][:5]:
            ax.annotate(
                f"L{entry['layer']}H{entry['head']}",
                (entry['positional_bias'], entry['bbox_lift']),
                fontsize=7.5,
                fontweight='bold',
                color='#B22222',
                xytext=(-28, 4),
                textcoords='offset points',
            )
        plt.colorbar(sc, ax=ax, label='LLM Layer')
    fig.suptitle('Head Taxonomy: Localization Heads (Top-Left) vs Positional-Bias / Sink Heads (Bottom-Right)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '08_head_taxonomy_scatter.png'))

    # 9. Cross-Split Consistency (with_coords vs random_test & without_coords for P_last)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), squeeze=False)
    for idx, (mkey, mlabel) in enumerate(
        (
            ('visual_mass_mean', 'Visual Mass'),
            ('token_entropy_mean', 'Token Entropy'),
            ('positional_bias', 'Positional Bias'),
        )
    ):
        ax = axes[0, idx]
        a = wc['P_last'][mkey].reshape(-1)
        b = rnd['P_last'][mkey].reshape(-1)
        c = wo['P_last'][mkey].reshape(-1)
        r_rnd = _pearson_r(a, b)
        r_wo = _pearson_r(a, c)
        ax.scatter(a, b, s=18, alpha=0.65, label=f'random_test (r={r_rnd:.3f})', color='#1f77b4')
        ax.scatter(a, c, s=18, alpha=0.55, label=f'without_coords (r={r_wo:.3f})', color='#ff7f0e', marker='^')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=0.9, alpha=0.5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(f'{mlabel} (with_coords)')
        ax.set_ylabel(f'{mlabel} (other splits)')
        ax.set_title(f'{mlabel} Consistency (P_last)', fontweight='bold')
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)
    fig.suptitle('Cross-Split Head Consistency (with_coords vs without_coords & random_test)', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '09_cross_split_consistency.png'))

    return saved


def _per_head_badges(raw_1536: np.ndarray, targets: Sequence[dict]) -> str:
    arr = np.asarray(raw_1536, dtype=np.float64)
    mass = float(arr.sum())
    norm = arr / (mass + EPS) if mass > 1e-12 else np.full(VISUAL_TOKENS, 1.0 / VISUAL_TOKENS, dtype=np.float64)
    sp_h = compute_spatial_entropy(norm)
    sp_str = f'{sp_h:.2f}' if math.isfinite(sp_h) else 'flat'
    if not targets:
        return f'M={mass:.2f} | SpH={sp_str}'
    peak_mask, cell_mask, _reach, cell_count = build_bbox_masks(targets)
    hit = bool(mass > 1e-12 and peak_mask[int(np.argmax(norm))])
    in_norm = float(norm[cell_mask].sum())
    lift = in_norm / (float(cell_count) / float(VISUAL_TOKENS))
    mark = 'OK' if hit else 'MISS'
    return f'M={mass:.2f} | {mark} | {lift:.1f}x | SpH={sp_str}'


def plot_layer_16_heads_grid(
    sample_result: Dict[str, object],
    *,
    layer_id: int,
    query: str = 'P_last',
    tile_size: int = 120,
    cmap_name: str = 'jet',
    alpha: float = 0.55,
    save_path: Optional[Path] = None,
    show: bool = True,
):
    """Render a 4x4 grid of all 16 heads for one chosen layer on one sample."""
    layer_ids = [int(i) for i in sample_result['layer_ids']]
    if int(layer_id) not in layer_ids:
        raise ValueError(f'layer_id={layer_id} not in measured layers {layer_ids}')
    axis = layer_ids.index(int(layer_id))
    maps = sample_result[query][axis]
    targets = sample_result.get('targets') or ()

    fig, axes = plt.subplots(4, 4, figsize=(18, 12.5), squeeze=False)
    for h in range(NUM_HEADS):
        r, c = divmod(h, 4)
        ax = axes[r, c]
        comp = build_2x3_composite(
            sample_result['images'],
            scores_1536=maps[h],
            tile_size=tile_size,
            cmap_name=cmap_name,
            alpha=alpha,
        )
        ax.imshow(comp)
        ax.set_xticks([])
        ax.set_yticks([])
        badge = _per_head_badges(maps[h], targets)
        is_hit = '| OK |' in badge
        for spine in ax.spines.values():
            spine.set_edgecolor('#00AA44' if is_hit else '#CCCCCC')
            spine.set_linewidth(2.5 if is_hit else 0.8)
        ax.set_title(f'H{h:02d} (KV{h // 2}) | {badge}', fontsize=8.2, fontweight='bold' if is_hit else 'normal', pad=4)

    q_short = textwrap.shorten(str(sample_result['question']), width=115, placeholder='...')
    fig.suptitle(
        f"Sample #{sample_result['sample_index']} ({sample_result['sample_id']}) | Layer {layer_id} — All 16 Heads ({query})\nQ: {q_short}",
        fontsize=12,
        fontweight='bold',
        y=1.005,
    )
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches='tight', facecolor='white')
    if show:
        plt.show()
    plt.close(fig)
    return None


def plot_top_vs_bias_heads(
    sample_result: Dict[str, object],
    ranking_for_query: Dict[str, object],
    *,
    query: str = 'P_last',
    top_k: int = 4,
    tile_size: int = 160,
    cmap_name: str = 'jet',
    alpha: float = 0.55,
    save_path: Optional[Path] = None,
    show: bool = True,
):
    """Render an enlarged 2xK comparison: Top-K Localization Heads (top row) vs Top-K Bias/Sink Heads (bottom row)."""
    layer_ids = [int(i) for i in sample_result['layer_ids']]
    targets = sample_result.get('targets') or ()
    loc_all = ranking_for_query['localization_heads']
    sink_all = ranking_for_query['bias_sink_heads']
    k = max(1, min(int(top_k), len(loc_all), len(sink_all)))

    fig, axes = plt.subplots(2, k, figsize=(4.6 * k, 7.6), squeeze=False)
    for row_idx, (group_name, head_list, border_color) in enumerate(
        (
            ('Top Localization Heads', loc_all[:k], '#0B6E4F'),
            ('Top Positional-Bias / Sink Heads', sink_all[:k], '#B22222'),
        )
    ):
        for col_idx, entry in enumerate(head_list):
            ax = axes[row_idx, col_idx]
            axis = layer_ids.index(int(entry['layer']))
            h = int(entry['head'])
            raw_map = sample_result[query][axis, h]
            comp = build_2x3_composite(
                sample_result['images'],
                scores_1536=raw_map,
                tile_size=tile_size,
                cmap_name=cmap_name,
                alpha=alpha,
            )
            ax.imshow(comp)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2.2)
            badge = _per_head_badges(raw_map, targets)
            ax.set_title(
                f"L{entry['layer']:02d}H{h:02d} (KV{h // 2})\n{badge}",
                fontsize=8.8,
                fontweight='bold',
                color=border_color,
                pad=5,
            )
            if col_idx == 0:
                ax.set_ylabel(group_name, fontsize=10, fontweight='bold', color=border_color, labelpad=8)

    q_short = textwrap.shorten(str(sample_result['question']), width=115, placeholder='...')
    fig.suptitle(
        f"Sample #{sample_result['sample_index']} ({sample_result['sample_id']}) | Top-{k} Localization vs Bias/Sink Heads ({query})\nQ: {q_short}",
        fontsize=12,
        fontweight='bold',
        y=1.01,
    )
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches='tight', facecolor='white')
    if show:
        plt.show()
    plt.close(fig)
    return None


def plot_sample_overview(
    sample_result: Dict[str, object],
    *,
    tile_size: int = 240,
    save_path: Optional[Path] = None,
    show: bool = True,
):
    """Display and/or save the 2x3 raw camera grid with GT target bbox."""
    fig = plot_raw_sample(sample_result, tile_size=tile_size, show=False)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches='tight', facecolor='white')
    if show:
        plt.show()
    plt.close(fig)
    return None


def export_sample_visuals(
    sample_result: Dict[str, object],
    ranking_for_query: Dict[str, object],
    output_dir: Path,
    *,
    inspect_layers: Sequence[int] = (15, 16, 17),
    query: str = 'P_last',
    top_k: int = 4,
    tile_size: int = 120,
) -> Path:
    """Save 5 PNGs (raw_bbox + L15/L16/L17 16-head grids + top4_vs_bias4) and metadata for one sample."""
    import json

    sample_idx = int(sample_result['sample_index'])
    sample_dir = Path(output_dir) / f'sample_{sample_idx:05d}'
    sample_dir.mkdir(parents=True, exist_ok=True)

    plot_sample_overview(sample_result, tile_size=240, save_path=sample_dir / 'raw_bbox.png', show=False)
    for layer_id in inspect_layers:
        plot_layer_16_heads_grid(
            sample_result,
            layer_id=int(layer_id),
            query=query,
            tile_size=tile_size,
            save_path=sample_dir / f'L{int(layer_id):02d}_16heads.png',
            show=False,
        )
    plot_top_vs_bias_heads(
        sample_result,
        ranking_for_query,
        query=query,
        top_k=top_k,
        tile_size=160,
        save_path=sample_dir / f'top{int(top_k)}_vs_bias{int(top_k)}.png',
        show=False,
    )
    meta = {
        'sample_index': sample_idx,
        'sample_id': str(sample_result.get('sample_id', sample_idx)),
        'question': str(sample_result.get('question', '')),
        'answer': str(sample_result.get('answer', '')),
        'query': query,
        'inspect_layers': [int(l) for l in inspect_layers],
        'targets': sample_result.get('targets') or [],
    }
    (sample_dir / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')
    return sample_dir
