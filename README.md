# DriveMM-7B token pruning (branch `drivemm-7b`)

This branch is the working copy for porting the multi-view token-pruning research from
**InternVL2.5-2B** to **DriveMM-7B** (`DriveMM/DriveMM`, Llama-3 8B + SigLIP, 6 cameras per sample), following
Prune2Drive and MVPruner. It was split from `internvl2-5-2b-benchmark` at commit `ef02528`.

**Status: every `internvl_*` package below is still the 2B implementation and has not been ported yet.**
The first DriveMM piece is `drivemm_cache/`: a reusable fp16 cache of DriveMM's `encode_images` output for the 189
test frames (official vision code vendored byte for byte, images from a Kaggle input), with a separate notebook that
checks it bit for bit against the official model. See [the cache guide](docs/drivemm_cache.md).
`drivemm_baseline/` runs the unpruned DriveMM-7B on all 16,817 questions from that cache on Colab and records the
peak VRAM/RAM/disk; see [the baseline guide](docs/drivemm_baseline.md).

## What is kept

| Area | Packages | Notes |
|---|---|---|
| Shared base | `internvl_benchmark`, `internvl_analysis`, `internvl_topk_benchmark`, `internvl_sum24`, `internvl_lora` (cache + sources only are imported) | Imported by almost everything else; port these first. |
| Router | `internvl_router`, `internvl_router_reg`, `router/` | Label data `router/router_nll.json` was computed by 2B and must be recomputed with DriveMM. |
| Pre-LLM Top-K benchmarks | `internvl_topk_sweep`, `internvl_sum24_last_topk`, `internvl_head_topk`, `internvl_priortr_benchmark`, `internvl_priortr_last`, `internvl_priortr_inlayer`, `internvl_map_qcts`, `internvl_div_ablation`, `internvl_bias_swap` | Layer/K sweeps, PriorTR, MAP diversity ablation, positional-bias swap. |
| Online pruning baselines | `internvl_online_pruning` | MVPruner and V2Drop. |
| Analysis and visualisation | `internvl_head_analysis`, `internvl_compact_checks`, `internvl_priortr_vis`, `internvl_priortr_scores`, `internvl_prompt_mean`, `internvl_drivelm_val` | Causal/localisation, per-head attention, PriorTR figures, official DriveLM val. |
| Data | `data/drivelm_attention_v1/` | Frozen, model-independent DriveLM metadata (16,817 test questions, causal and localisation subsets). |
| Tooling | `notebooks/`, `scripts/`, `tests/` | Kaggle notebooks and their builders (`scripts/build_*_notebook.py`), source setup, CPU tests. |

The 2B layer/head counts (24 layers x 16 heads) and 2048-d features are hard-coded in several packages;
DriveMM has 32 layers, 32 heads (8 KV) and 4096-d projected features.

## Guides

[2B benchmark](docs/internvl2_5_2b_benchmark.md) |
[LoRA](docs/internvl_lora.md) ([verification](docs/internvl_lora_verification.md)) |
[analysis](docs/internvl_analysis.md) ([verification](docs/internvl_analysis_verification.md)) |
[attention Top-K](docs/internvl_attention_topk.md) |
[Sum24](docs/internvl_sum24.md) |
[layer/K sweep](docs/internvl_topk_sweep.md) |
[compact causal/localisation](docs/internvl_compact_checks.md) |
[online pruning](docs/internvl_online_pruning.md) |
[router](docs/internvl_router.md), [label generation](docs/router_label_generation_design.md),
[tau allocation](docs/router_tau_global_allocation.md) |
[repo reading guide](docs/superpowers/plans/2026-12-15-repo-onboarding-and-reading-guide.md) |
[positional-bias literature](docs/superpowers/plans/2026-12-17-positional-bias-literature-and-experiments.md).

## Removed from this branch

`json/` (2B prediction files), `checkpoint/` (2B router weights), `reference/smolvlm/` (SmolVLM archive),
`internvl_router_diag/` and `internvl_router_attn/` (router diagnostics and label-attention export, with their notebooks, builders and tests; both already ran on 2B),
the 2026-12-01 cleanup report/inventory, the LoRA review notes and eight finished implementation plans.
All of them are still in Git history; restore with `git show ef02528:<path>` or `git checkout ef02528 -- <path>`.

## Tests

Run `python -m pytest` in an environment with the test dependencies (numpy, torch and the pinned requirements of
each package). The suite is CPU-only and covers the 2B code, not DriveMM.
