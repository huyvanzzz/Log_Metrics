"""GPU shard worker and aggregation for Visual Attention Sink Fig. 3 experiments."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch
from tqdm.auto import tqdm
from internvl_benchmark.adapter import build_adapter, fuse_and_compact, load_llm
from internvl_benchmark.cache import CacheReader
from internvl_benchmark.scoring import score_rows
from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl
from .config import DEFAULT_REP_LAYERS, GENERATION, LAYERS, SEED, VISUAL_TOKENS
from .masking import PerLayerSinkMasker
from .observer import CalibrationObserver, SinkMetricsObserver
from .plotting import (
    plot_fig3a_scatter,
    plot_fig3b_performance,
    plot_fig3c_contribution,
    plot_fig3d_attention_maps,
)
from .sink_detection import sample_matched_random, select_sink_tokens


def _padded_image_positions(batch_rows, width):
    return [[p + (width - int(r["prompt_length"])) for p in r["image_positions"]] for r in batch_rows]


def _padded_queries(batch_rows, width):
    return [[int(r["query_position"]) + (width - int(r["prompt_length"]))] for r in batch_rows]


def run_calibration(model, rows, projected, *, batch_size=4):
    """Phase 1: Detect per-layer sink dimensions D_sink over calibration rows."""
    model.eval()
    observer = None
    with torch.inference_mode():
        for start in tqdm(range(0, len(rows), batch_size), desc="Calibration", unit="batch"):
            batch_rows = rows[start : start + batch_size]
            features = [projected[int(r["feature_index"])] for r in batch_rows]
            fused = fuse_and_compact(model, batch_rows, features, topk=False)
            width = fused["input_ids"].shape[1]
            img_pos = _padded_image_positions(batch_rows, width)
            with CalibrationObserver(model, fused, img_pos) as obs:
                model(
                    inputs_embeds=fused["inputs_embeds"],
                    attention_mask=fused["attention_mask"],
                    position_ids=fused["prompt_positions"],
                    use_cache=False,
                )
                if observer is None:
                    observer = obs
                else:
                    for idx in obs.layers:
                        np.maximum(observer.max_abs[idx], obs.max_abs[idx], out=observer.max_abs[idx])
                        observer.samples[idx].extend(obs.samples[idx])
    return observer.finalize_sink_dims()


def run_metrics_pass(
    model,
    rows,
    projected,
    sink_dims,
    *,
    tau=20.0,
    fallback_min_k=4,
    max_sink_ratio=0.15,
    batch_size=4,
    rep_layers=DEFAULT_REP_LAYERS,
    scatter_cap_per_layer=20000,
):
    """Phase 2: Collect Fig 3(a) scatter, Fig 3(c) contributions, and Fig 3(d) sample maps."""
    model.eval()
    n_layers = len(model.model.layers)
    scatter = {l: {"scores": [], "weights": []} for l in rep_layers}
    sink_contribs = {l: [] for l in range(n_layers)}
    rand_contribs = {l: [] for l in range(n_layers)}
    mode_counts = Counter()
    sink_k_counts = []
    qualitative = []

    with torch.inference_mode():
        for start in tqdm(range(0, len(rows), batch_size), desc="Metrics (3a/3c/3d)", unit="batch"):
            batch_rows = rows[start : start + batch_size]
            features = [projected[int(r["feature_index"])] for r in batch_rows]
            fused = fuse_and_compact(model, batch_rows, features, topk=False)
            width = fused["input_ids"].shape[1]
            queries = _padded_queries(batch_rows, width)
            img_pos = _padded_image_positions(batch_rows, width)
            with SinkMetricsObserver(model, fused, queries, img_pos, sink_dims) as obs:
                model(
                    inputs_embeds=fused["inputs_embeds"],
                    attention_mask=fused["attention_mask"],
                    position_ids=fused["prompt_positions"],
                    use_cache=False,
                )

            scores_np = obs.sink_scores.numpy()
            weights_np = obs.attn_weights.numpy()
            contribs_np = obs.attn_contributions.numpy()

            for b_i, row in enumerate(batch_rows):
                for l_idx in range(n_layers):
                    s_vec = scores_np[b_i, l_idx]
                    w_vec = weights_np[b_i, l_idx]
                    c_vec = contribs_np[b_i, l_idx]
                    sink_idx, sel_mode = select_sink_tokens(
                        s_vec, tau=tau, fallback_min_k=fallback_min_k, max_ratio=max_sink_ratio
                    )
                    mode_counts[sel_mode] += 1
                    sink_k_counts.append(len(sink_idx))
                    rand_idx = sample_matched_random(len(s_vec), sink_idx, row["sample_id"], l_idx, repeat=0)
                    sink_contribs[l_idx].append(float(c_vec[sink_idx].mean()))
                    rand_contribs[l_idx].append(float(c_vec[rand_idx].mean()))

                    if l_idx in scatter and sum(len(x) for x in scatter[l_idx]["scores"]) < scatter_cap_per_layer:
                        scatter[l_idx]["scores"].append(s_vec.astype(np.float32))
                        scatter[l_idx]["weights"].append(w_vec.astype(np.float32))

                if len(qualitative) < 4:
                    mid_layer = rep_layers[len(rep_layers) // 2] if rep_layers else n_layers // 2
                    q_sink, q_mode = select_sink_tokens(
                        scores_np[b_i, mid_layer], tau=tau, fallback_min_k=fallback_min_k, max_ratio=max_sink_ratio
                    )
                    qualitative.append(
                        dict(
                            sample_id=row["sample_id"],
                            question=row["question"],
                            camera_paths=row["camera_paths"],
                            layer=int(mid_layer),
                            selection_mode=q_mode,
                            sink_indices=q_sink,
                            attn_weights=weights_np[b_i, mid_layer].tolist(),
                        )
                    )

    return dict(
        scatter={l: {"scores": np.concatenate(v["scores"]) if v["scores"] else np.array([]),
                     "weights": np.concatenate(v["weights"]) if v["weights"] else np.array([])}
                 for l, v in scatter.items()},
        sink_contribs=sink_contribs,
        rand_contribs=rand_contribs,
        mode_counts=dict(mode_counts),
        sink_k_counts=sink_k_counts,
        qualitative=qualitative,
    )


def run_generation_condition(
    model,
    tokenizer,
    rows,
    projected,
    sink_dims,
    *,
    mode="baseline",
    tau=20.0,
    fallback_min_k=4,
    max_sink_ratio=0.15,
    batch_size=4,
    repeat=0,
):
    """Phase 3: Run greedy generation under baseline / mask_sink / mask_random."""
    from transformers import GenerationConfig

    model.eval()
    gen_cfg = GenerationConfig(**GENERATION, bos_token_id=getattr(model.config, "bos_token_id", 1))
    predictions = []
    mode_counts = Counter()

    with torch.inference_mode():
        for start in tqdm(range(0, len(rows), batch_size), desc=f"Gen ({mode})", unit="batch"):
            batch_rows = rows[start : start + batch_size]
            features = [projected[int(r["feature_index"])] for r in batch_rows]
            fused = fuse_and_compact(model, batch_rows, features, topk=False)
            width = fused["input_ids"].shape[1]
            img_pos = _padded_image_positions(batch_rows, width)
            with PerLayerSinkMasker(
                model,
                batch_rows,
                img_pos,
                sink_dims,
                mode=mode,
                tau=tau,
                fallback_min_k=fallback_min_k,
                max_sink_ratio=max_sink_ratio,
                seed=SEED,
                repeat=repeat,
            ) as masker:
                out_ids = model.generate(**fused, generation_config=gen_cfg)[:, width:].cpu().tolist()
                mode_counts.update(masker.mode_counts)

            for row, ids in zip(batch_rows, out_ids):
                if GENERATION["eos_token_id"] in ids:
                    ids = ids[: ids.index(GENERATION["eos_token_id"]) + 1]
                predictions.append(
                    dict(
                        sample_id=row["sample_id"],
                        eval_id=int(row["eval_id"]),
                        question=row["question"],
                        reference=row["answer"],
                        prediction=tokenizer.decode(ids, skip_special_tokens=True),
                    )
                )
    return predictions, dict(mode_counts)


def score_predictions(predictions):
    """Compute DriveLM BLEU-1..4 and CIDEr scores."""
    return score_rows(predictions, expected_count=len(predictions))["metrics"]


def finalize_and_plot(output_dir, *, tau=20.0, rep_layers=DEFAULT_REP_LAYERS):
    """Aggregate shard results, compute BLEU/CIDEr, and render Figure 3(a)-(d)."""
    root = Path(output_dir)
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load shard metric & prediction files
    shard_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("shard_"))
    if not shard_dirs:
        raise FileNotFoundError(f"No shard_* directories found in {root}")

    all_scores, all_weights = [], []
    sink_by_layer = {l: [] for l in range(LAYERS)}
    rand_by_layer = {l: [] for l in range(LAYERS)}
    qualitative = []
    preds = {"baseline": [], "mask_sink": [], "mask_random": []}

    for sdir in shard_dirs:
        npz = np.load(sdir / "metrics.npz")
        for l in rep_layers:
            if f"scatter_scores_{l}" in npz:
                all_scores.append(npz[f"scatter_scores_{l}"])
                all_weights.append(npz[f"scatter_weights_{l}"])
        for l in range(LAYERS):
            if f"sink_contrib_{l}" in npz:
                sink_by_layer[l].extend(npz[f"sink_contrib_{l}"].tolist())
                rand_by_layer[l].extend(npz[f"rand_contrib_{l}"].tolist())
        q_file = sdir / "qualitative.json"
        if q_file.exists() and len(qualitative) < 4:
            qualitative.extend(read_json(q_file))
        for cond in preds:
            p_file = sdir / f"predictions_{cond}.jsonl"
            if p_file.exists():
                preds[cond].extend(read_jsonl(p_file))

    if all_scores:
        plot_fig3a_scatter(
            np.concatenate(all_scores),
            np.concatenate(all_weights),
            tau=tau,
            output_dir=fig_dir,
        )

    metrics_by_cond = {cond: score_predictions(rows) for cond, rows in preds.items() if rows}
    if len(metrics_by_cond) == 3:
        plot_fig3b_performance(metrics_by_cond, output_dir=fig_dir)

    valid_layers = [l for l in range(LAYERS) if sink_by_layer[l]]
    if valid_layers:
        plot_fig3c_contribution(
            [np.mean(sink_by_layer[l]) for l in valid_layers],
            [np.std(sink_by_layer[l]) for l in valid_layers],
            [np.mean(rand_by_layer[l]) for l in valid_layers],
            [np.std(rand_by_layer[l]) for l in valid_layers],
            layer_ids=valid_layers,
            output_dir=fig_dir,
        )

    for idx, q in enumerate(qualitative[:2]):
        plot_fig3d_attention_maps(
            q["attn_weights"],
            q["sink_indices"],
            output_dir=fig_dir,
            name=f"fig3d_attention_maps_{idx}",
        )

    summary = dict(tau=tau, metrics=metrics_by_cond, layers_measured=valid_layers, qualitative_samples=[q["sample_id"] for q in qualitative[:2]])
    atomic_json(root / "summary.json", summary)
    return summary


def run_shard(request):
    """Execute one GPU shard: optional calibration -> metrics (3a/3c/3d) -> 3x generation (3b)."""
    from transformers import AutoTokenizer

    shard = int(request["shard"])
    n_shards = int(request["shards"])
    device = f"cuda:{shard}" if torch.cuda.is_available() else "cpu"
    root = Path(request["output"])
    sdir = root / f"shard_{shard}"
    sdir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(request["inputs_file"])
    shard_rows = rows[shard::n_shards]
    cal_rows = read_jsonl(request["calibration_file"]) if request.get("calibration_file") else []

    model = build_adapter(load_llm(request["model_dir"], device))
    tokenizer = AutoTokenizer.from_pretrained(request["model_dir"], trust_remote_code=True, use_fast=False, local_files_only=True)
    projected = CacheReader(request["cache_receipt"])

    cal_path = root / "calibration.json"
    if shard == 0 and not cal_path.exists():
        sink_dims_raw, cal_stats = run_calibration(model, cal_rows, projected, batch_size=request["batch_size"])
        atomic_json(cal_path, {"sink_dims": {str(k): v for k, v in sink_dims_raw.items()}, "stats": {str(k): v for k, v in cal_stats.items()}})
    else:
        while not cal_path.exists():
            time.sleep(2.0)

    cal_data = read_json(cal_path)
    sink_dims = {int(k): v for k, v in cal_data["sink_dims"].items()}
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    metrics_file = sdir / "metrics.npz"
    qual_file = sdir / "qualitative.json"
    sel_file = sdir / "selection_stats.json"
    if not (metrics_file.is_file() and qual_file.is_file() and sel_file.is_file()):
        metrics_res = run_metrics_pass(
            model,
            shard_rows,
            projected,
            sink_dims,
            tau=request["tau"],
            fallback_min_k=request["fallback_min_k"],
            max_sink_ratio=request["max_sink_ratio"],
            batch_size=request["batch_size"],
        )
        npz_payload = {}
        for l, d in metrics_res["scatter"].items():
            npz_payload[f"scatter_scores_{l}"] = d["scores"]
            npz_payload[f"scatter_weights_{l}"] = d["weights"]
        for l in range(LAYERS):
            if metrics_res["sink_contribs"][l]:
                npz_payload[f"sink_contrib_{l}"] = np.asarray(metrics_res["sink_contribs"][l], dtype=np.float32)
                npz_payload[f"rand_contrib_{l}"] = np.asarray(metrics_res["rand_contribs"][l], dtype=np.float32)
        np.savez(metrics_file, **npz_payload)
        atomic_json(qual_file, metrics_res["qualitative"])
        atomic_json(sel_file, {"mode_counts": metrics_res["mode_counts"], "mean_k": float(np.mean(metrics_res["sink_k_counts"])) if metrics_res["sink_k_counts"] else 0.0})
        del metrics_res, npz_payload
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gen_stats = {}
    for cond in ("baseline", "mask_sink", "mask_random"):
        pred_file = sdir / f"predictions_{cond}.jsonl"
        if pred_file.is_file():
            gen_stats[cond] = {"resumed": True}
            continue
        preds, g_counts = run_generation_condition(
            model,
            tokenizer,
            shard_rows,
            projected,
            sink_dims,
            mode=cond,
            tau=request["tau"],
            fallback_min_k=request["fallback_min_k"],
            max_sink_ratio=request["max_sink_ratio"],
            batch_size=request["batch_size"],
        )
        atomic_jsonl(pred_file, preds)
        gen_stats[cond] = g_counts
        del preds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    atomic_json(sdir / "done.json", {"shard": shard, "count": len(shard_rows), "gen_mode_counts": gen_stats})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    run_shard(read_json(args.request))


if __name__ == "__main__":
    main()

