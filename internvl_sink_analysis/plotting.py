"""CPU-only publication figures for Visual Attention Sink (arXiv:2503.03321 Fig. 3)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogFormatterMathtext, LogLocator
from .config import CAMERAS, GRID_SIZE, TOKENS_PER_CAMERA

_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
}


def plot_fig3a_scatter(
    sink_scores,
    attn_weights,
    *,
    tau=20.0,
    output_dir,
    name="fig3a_scatter",
    max_points=50000,
    y_lim=(1e-5, 1e-2),
):
    """Fig 3(a): Scatter of sink dimension values vs. visual token attention weights (log y-axis)."""
    scores = np.asarray(sink_scores, dtype=np.float64).reshape(-1)
    weights = np.asarray(attn_weights, dtype=np.float64).reshape(-1)
    if scores.shape != weights.shape or scores.size == 0:
        raise ValueError("sink_scores and attn_weights must have matching non-empty shape")

    if scores.size > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(scores.size, size=max_points, replace=False)
        scores, weights = scores[idx], weights[idx]

    weights_plot = np.clip(weights, 1e-6, None)
    is_sink = scores >= tau
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(5.2, 4.0), dpi=200)
        if (~is_sink).any():
            ax.scatter(scores[~is_sink], weights_plot[~is_sink], s=6, alpha=0.35, color="#4C78A8", label="Non-sink tokens", rasterized=True)
        if is_sink.any():
            ax.scatter(scores[is_sink], weights_plot[is_sink], s=10, alpha=0.65, color="#E45756", label=f"Sink tokens (≥ τ={tau:g})", rasterized=True)
        ax.axvline(tau, color="#333333", linestyle="--", linewidth=1.1, label=f"τ = {tau:g}")
        ax.set_yscale("log")
        if y_lim is not None:
            ax.set_ylim(y_lim[0], y_lim[1])
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
        ax.set_xlabel("Sink dimension value (max |h[D_sink]|)")
        ax.set_ylabel("Attention weight (last prompt token)")
        ax.set_title("(a) Sink Dimension Value vs. Attention Weight")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.png", dpi=200)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)


def plot_fig3b_performance(metrics_by_condition, *, output_dir, name="fig3b_performance", metric_keys=("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "CIDEr")):
    """Fig 3(b): Performance comparison (Mask Sink vs. Mask Random vs. Baseline)."""
    for cond in ("baseline", "mask_sink", "mask_random"):
        if cond not in metrics_by_condition:
            raise ValueError(f"Missing condition in metrics_by_condition: {cond}")

    keys = [k for k in metric_keys if k in metrics_by_condition["baseline"]]
    if not keys:
        raise ValueError("No matching metric keys found")

    x = np.arange(len(keys))
    width = 0.34
    base_vals = [float(metrics_by_condition["baseline"][k]) for k in keys]
    sink_vals = [float(metrics_by_condition["mask_sink"][k]) for k in keys]
    rand_vals = [float(metrics_by_condition["mask_random"][k]) for k in keys]

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=200)
        ax.bar(x - width / 2, sink_vals, width, color="#4C78A8", label="Mask Sink Tokens")
        ax.bar(x + width / 2, rand_vals, width, color="#F58518", label="Mask Random Tokens (matched K)")
        for xi, b in zip(x, base_vals):
            ax.plot([xi - width * 1.1, xi + width * 1.1], [b, b], color="#222222", linestyle="--", linewidth=1.3, label="Baseline (unmasked)" if xi == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels(keys)
        ax.set_ylabel("Score")
        ax.set_title("(b) DriveLM Generation Performance (Mask Sink vs. Random)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.png", dpi=200)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)


def plot_fig3c_contribution(sink_contrib_mean, sink_contrib_std, rand_contrib_mean, rand_contrib_std, *, layer_ids=None, output_dir, name="fig3c_contribution"):
    """Fig 3(c): Average attention contribution of visual sink tokens vs. random tokens."""
    s_mean = np.asarray(sink_contrib_mean, dtype=np.float64)
    r_mean = np.asarray(rand_contrib_mean, dtype=np.float64)
    s_std = np.asarray(sink_contrib_std, dtype=np.float64)
    r_std = np.asarray(rand_contrib_std, dtype=np.float64)
    if layer_ids is None:
        layer_ids = list(range(len(s_mean)))

    x = np.arange(len(layer_ids))
    width = 0.36
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(max(5.5, len(layer_ids) * 0.45), 4.0), dpi=200)
        ax.bar(x - width / 2, s_mean, width, yerr=s_std, capsize=2, color="#E45756", label="Visual Sink Tokens")
        ax.bar(x + width / 2, r_mean, width, yerr=r_std, capsize=2, color="#4C78A8", label="Random Visual Tokens")
        ax.set_xticks(x)
        ax.set_xticklabels([str(l) for l in layer_ids])
        ax.set_xlabel("Decoder Layer")
        ax.set_ylabel("Avg. Attention Contribution ||α · V · W_O||₂")
        ax.set_title("(c) Attention Contribution: Sink vs. Random Tokens")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.png", dpi=200)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)


def plot_fig3d_attention_maps(attn_1536, sink_indices, *, camera_images=None, output_dir, name="fig3d_attention_maps"):
    """Fig 3(d): Visual attention maps with sink tokens (red boxes) and without sink tokens."""
    attn = np.asarray(attn_1536, dtype=np.float64).reshape(-1)
    if attn.size != len(CAMERAS) * TOKENS_PER_CAMERA:
        raise ValueError("Expected 1536 visual attention values")

    sink_set = set(int(i) for i in sink_indices)
    masked = attn.copy()
    if sink_set:
        masked[list(sink_set)] = 0.0
    total_rem = float(masked.sum())
    if total_rem > 0:
        masked = masked / total_rem

    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(2, len(CAMERAS), figsize=(14.0, 4.8), dpi=200)
        for row_idx, (title_prefix, vec) in enumerate((("With Sink", attn), ("Without Sink", masked))):
            vmax = float(vec.max()) or 1.0
            for cam_idx, cam_name in enumerate(CAMERAS):
                ax = axes[row_idx, cam_idx]
                start = cam_idx * TOKENS_PER_CAMERA
                grid = vec[start : start + TOKENS_PER_CAMERA].reshape(GRID_SIZE, GRID_SIZE)
                if camera_images is not None and cam_name in camera_images and camera_images[cam_name] is not None:
                    img = camera_images[cam_name]
                    ax.imshow(img)
                    ax.imshow(grid, cmap="jet", alpha=0.55, vmin=0.0, vmax=vmax, extent=(0, img.shape[1], img.shape[0], 0))
                    cell_w = img.shape[1] / GRID_SIZE
                    cell_h = img.shape[0] / GRID_SIZE
                else:
                    ax.imshow(grid, cmap="viridis", vmin=0.0, vmax=vmax)
                    cell_w, cell_h = 1.0, 1.0

                if row_idx == 0:
                    for tok in sink_set:
                        if start <= tok < start + TOKENS_PER_CAMERA:
                            r, c = divmod(tok - start, GRID_SIZE)
                            x0 = c * cell_w - (0.5 if cell_w == 1.0 else 0.0)
                            y0 = r * cell_h - (0.5 if cell_h == 1.0 else 0.0)
                            ax.add_patch(Rectangle((x0, y0), cell_w, cell_h, linewidth=1.2, edgecolor="red", facecolor="none"))
                    ax.set_title(cam_name.replace("CAM_", ""), fontsize=8)
                if cam_idx == 0:
                    ax.set_ylabel(title_prefix, fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])

        fig.suptitle("(d) Visual Attention Maps With vs. Without Sink Tokens (Red = Sink)", fontsize=10)
        fig.tight_layout()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.png", dpi=200)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
