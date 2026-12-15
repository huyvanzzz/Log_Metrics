# Repository Onboarding & Reading Guide (`Visualize-InternVL2_5-2B`)

> **For incoming agents (READ-ONLY ONBOARDING):** Do **NOT** modify, refactor, or create any code files while reading this guide. Your goal is to understand how this repository is organized, how its core data/cache/model/inference/benchmark pipelines work, and what strict isolation rules govern future development.

**Repository Purpose:** End-to-end research codebase for **`OpenGVLab/InternVL2_5-2B`** on **6-camera DriveLM nuScenes** — covering frozen-projector visual caching, post-projector LoRA fine-tuning, attention/head/localization analysis, visual token pruning benchmarks (before-block-0 and in-layer), and data artifacts for future dynamic token budgeting/routing.

---

## 1. Core System Architecture & Data Flow

```mermaid
flowchart TD
    subgraph "1. Pinned External Sources (HuggingFace / Kaggle Input)"
        HF_M["OpenGVLab/InternVL2_5-2B<br/>(24 LLM layers, 16Q/8KV GQA, dim=2048)"]
        HF_D["huyvanzzz/prepared_data<br/>train: 341,381 | val: 19,785 | test: 16,817"]
        HF_I["minhdang0901/drivelm-nuscenes-v1-0<br/>6-camera surround images"]
    end

    subgraph "2. Frozen-Projector Visual Cache (Skip ViT Forever)"
        CACHE_T["Test-Only Cache (189 frames)<br/>internvl_benchmark/cache.py"]
        CACHE_A["All-Splits Cache (4,072 frames)<br/>internvl_lora/cache.py<br/>shape: (N, 6, 256, 2048) fp16"]
    end

    subgraph "3. Post-Projector LLM Training & Inference"
        LORA["LoRA SFT (internvl_lora/)<br/>rank=32, alpha=64 on wqkv/wo/w1/w2/w3<br/>-> FP32 CPU Merge to FP16"]
        ADAPT["Native InternLM2 SDPA Adapter<br/>internvl_benchmark/adapter.py<br/>fuse_and_compact + Original RoPE"]
    end

    subgraph "4. Analysis, Pruning & Evaluation Pipelines"
        ANA["Attention / Probing / Localization<br/>internvl_analysis/, internvl_head_analysis/,<br/>internvl_priortr_vis/, internvl_priortr_scores/"]
        PRU["Offline & Online Token Pruning Benchmarks<br/>internvl_topk_benchmark/, internvl_topk_sweep/,<br/>internvl_online_pruning/, internvl_priortr_*"]
        SCORE["Local & Kaggle Evaluation<br/>internvl_benchmark/scoring.py<br/>(CIDEr, ROUGE-L, BLEU, METEOR)"]
    end

    HF_M --> CACHE_T & CACHE_A & LORA
    HF_D --> CACHE_A & LORA & PRU
    HF_I --> CACHE_T & CACHE_A
    CACHE_A --> LORA --> ADAPT
    CACHE_T --> ADAPT
    ADAPT --> ANA & PRU --> SCORE
```

### Core Technical Invariants (Every Package Relies on These)

- **Pinned Base Model:** `OpenGVLab/InternVL2_5-2B`, revision `573169ee54df216786bb9a189e9a32a060a008cf`.
- **LLM Geometry:** `24` InternLM2 layers, `hidden_size = 2048`, `16` query heads, `8` KV heads (GQA, `2` query heads per KV head), `head_dim = 128`, `vocab_size = 92553`.
- **6-Camera Surround Layout (Canonical Order):**
  `('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')`
  Each camera is resized to `448×448` (`dynamic_tiles = False`) → `256` visual tokens (`16×16` grid) → **`1,536` total visual tokens per sample**.
- **Special Token IDs:** `<IMG_CONTEXT> = 92546`, `</img> = 92545`, `<|im_end|> = 92542` (EOS), `</s> = 2` (PAD). The token at `img_end + 1` (right after the final `</img>`) is verified to be pure `'\n'`.
- **Frozen Vision + Projector Paradigm:** Every training, analysis, and benchmark workflow reads pre-extracted FP16 projected visual embeddings `(6, 256, 2048)` from memmap cache (`CacheReader`), avoiding Vision Encoder / Projector compute entirely.
- **RoPE Position Policy:** Whenever visual tokens are pruned/compacted, surviving tokens **retain their original RoPE position IDs** (`original RoPE positions`) and original ascending spatial order.
- **LoRA Merging Policy:** Post-LoRA adapters (`rank=32, alpha=64` on `wqkv, wo, w1, w2, w3`) are merged in **FP32 in an isolated CPU subprocess** (`internvl_analysis/checkpoint.py` + `merge_worker.py`) and saved as verified FP16 safetensors before GPU execution.

---

## 2. Complete Package & Data Inventory

### A. Core Infrastructure (Read-Only Foundation — Reuse These)
| Package | Purpose | Key Reusable Files |
|---|---|---|
| `internvl_benchmark/` | Pinned artifact resolution, test-only projected cache, native InternLM2 SDPA adapter (`load_llm`, `build_adapter`, `fuse_and_compact`), greedy generation, atomic JSON/JSONL store, COCO caption scoring (`CIDEr`, `ROUGE-L`, `BLEU`, `METEOR`). | `artifacts.py`, `adapter.py`, `cache.py`, `inputs.py`, `scoring.py`, `store.py` |
| `internvl_lora/` | All-splits (`train`/`val`/`test`) source resolution (`341,381` / `19,785` / `16,817` rows; `3,673` / `210` / `189` frames), multi-GPU all-splits projected cache (`internvl-lora-all-splits-v1`), SFT input tokenization, `FeatureDataset` memmap loader, LoRA training. | `sources.py`, `cache.py`, `data.py`, `inputs.py` |
| `internvl_analysis/` | Post-LoRA CPU FP32 merge (`resolve_adapter`, `prepare_model`, `load_merged`), unified cache validator (`validate_analysis_cache` for both test-only and all-splits caches), Kaggle input discovery (`find_cache`), FP32 post-RoPE attention collector (`AttentionObserver`), localization geometry (`_geometry`, `_center`, `_inside`, `bbox_contains_grid_center`). | `checkpoint.py`, `cache.py`, `runtime.py`, `collector.py`, `localization.py`, `inputs.py` |

### B. Completed Analysis & Pruning Packages (Isolated — Do Not Modify)
| Package | Purpose |
|---|---|
| `internvl_head_analysis/` | Latest isolated package (`24 × 16` per-head attention & localization analysis across `Q`, `P_last`, `P_mean`, `Visual Mass`, `Token/Spatial Entropy`, `Positional Bias`, `KL`, `PeakAcc/In-BBox/Lift`, 9 summary PNGs + 15-sample visual ZIP). |
| `internvl_topk_benchmark/` | Full-test (`16,817` samples) offline Top-K benchmark using saved attention scores (before block 0). |
| `internvl_topk_sweep/` | Multi-layer / multi-K sweep benchmarks. |
| `internvl_online_pruning/` | Online in-LLM pruning engine (`MVPruner` / `V2Drop`-style) during prefill. |
| `internvl_sum24/` & `internvl_prompt_mean/` | Sum-over-24-layers and mean-nonvisual-query attention reduction, probing, and Top-K benchmarks. |
| `internvl_compact_checks/` | Compact causal/localization verification checks. |
| `internvl_priortr_vis/` | Single-sample 24-layer PriorTR (`Q`, `P`, `S_pos`) 2×3 camera grid visualization + GT bbox overlay (`ImageResolver`, `build_2x3_composite`). |
| `internvl_priortr_scores/` | 2-GPU full-test export of `prior_q.npy`, `posterior_p.npy`, `priortr_s.npy` `(16817, 24, 1536)` float16. |
| `internvl_priortr_benchmark/`, `internvl_priortr_inlayer/`, `internvl_priortr_last/` | Before-block-0 Top-64, in-layer Top-64 (`GPU0=priortr_s` vs `GPU1=posterior_p`), and 2-stage last-token (`L15, L17`) PriorTR benchmarks. |

### C. Data, Notebooks, Docs & Tests
| Path | Contents |
|---|---|
| `data/drivelm_attention_v1/` | Frozen, SHA256-verified evaluation metadata: `causal.jsonl` (`2,581` rows), `localization_with_coordinates.jsonl` (`749` single-target rows), `localization_without_coordinates.jsonl` (`210` multi-target rows), `manifest.json`. |
| `router/` | Pre-computed offline NLL table `router_nll.jsonl` (`34,138` rows = 10% of `train.jsonl`) + `manifest.json` (`schema: internvl-router-nll-v1`, columns `id`, `nll_ref`, `nll_8`, `nll_16`, `nll_32`, `nll_64`, `nll_128`, `nll_256`, `nll_512` generated with `huyvanzzz/internvl2_5-2b-drivelm-lora-ep1`, `original RoPE positions`). |
| `json/` | User-placed prediction JSON files from Kaggle runs (do not delete or modify). |
| `notebooks/` | Self-contained Kaggle/Colab notebooks (one per workflow; pull from GitHub `internvl2-5-2b-benchmark`, pin Kaggle CUDA torch via pip constraints, export ZIPs for Save & Run All). |
| `docs/` | Architecture guides, verification reports, and `docs/superpowers/plans/`. |
| `tests/` | CPU-runnable unit test suites (`pytest`). |
| `reference/smolvlm/` | Legacy SmolVLM research archive (separate from active InternVL suites; read only if specifically asked). |

---

## 3. Ordered Reading Plan for an Incoming Agent

Read these files **in order** (read-only) to understand the codebase thoroughly before designing any new feature:

### Phase 1 — Repo Overview & Rules (5 min)
1. [README.md](file:///d:/AD/Visualize-InternVL2_5-2B/README.md) — project overview, cache compatibility, and package layout.
2. [docs/internvl2_5_2b_benchmark.md](file:///d:/AD/Visualize-InternVL2_5-2B/docs/internvl2_5_2b_benchmark.md) — pinned artifacts, timing/generation policies, RoPE preservation.
3. [docs/internvl_lora.md](file:///d:/AD/Visualize-InternVL2_5-2B/docs/internvl_lora.md) — all-splits cache and LoRA training workflow.

### Phase 2 — Core Reusable APIs (Read-Only Building Blocks)
4. [internvl_benchmark/artifacts.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_benchmark/artifacts.py) — `resolve_artifacts`, `model_identity`, pinned HF revisions.
5. [internvl_benchmark/adapter.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_benchmark/adapter.py) — `load_llm`, `build_adapter`, `_sdpa`, `fuse_and_compact` (how visual tokens are fused/compacted with original RoPE).
6. [internvl_benchmark/cache.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_benchmark/cache.py) (lines 1–85) & [internvl_lora/cache.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_lora/cache.py) (lines 1–90) — memmap cache format `(N, 6, 256, 2048)` float16 and `CacheReader`.
7. [internvl_lora/sources.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_lora/sources.py) & [internvl_lora/data.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_lora/data.py) — `train`/`val`/`test` split counts, `sample_id` conventions, `FeatureDataset` for PyTorch `DataLoader`.
8. [internvl_analysis/checkpoint.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_analysis/checkpoint.py) & [internvl_analysis/cache.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_analysis/cache.py) — FP32 CPU LoRA merge (`prepare_model`, `load_merged`) and `validate_analysis_cache`.

### Phase 3 — Existing Analysis, Pruning & Data Contracts
9. [internvl_analysis/collector.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_analysis/collector.py) & [internvl_head_analysis/collector.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_head_analysis/collector.py) — how FP32 post-RoPE attention is reconstructed via `wqkv` hooks without altering model outputs or OOMing.
10. [internvl_online_pruning/engine.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_online_pruning/engine.py) or [internvl_priortr_inlayer/engine.py](file:///d:/AD/Visualize-InternVL2_5-2B/internvl_priortr_inlayer/engine.py) — how in-layer KV/token pruning works with `InternLM2`.
11. [data/drivelm_attention_v1/manifest.json](file:///d:/AD/Visualize-InternVL2_5-2B/data/drivelm_attention_v1/manifest.json) & [router/manifest.json](file:///d:/AD/Visualize-InternVL2_5-2B/router/manifest.json) — exact schemas and provenance of the two dataset directories in the repo.
12. [notebooks/kaggle_internvl_head_analysis.ipynb](file:///d:/AD/Visualize-InternVL2_5-2B/notebooks/kaggle_internvl_head_analysis.ipynb) (Cells 1–2) — canonical Kaggle setup pattern (Git pull, CUDA torch version constraints, `HF_TOKEN` secret, ZIP export for Save & Run All).

---

## 4. Development & Isolation Conventions (Must Follow When Designing Future Code)

1. **Strict Package Isolation:** Every new experiment/feature MUST be created as a **brand-new top-level package** (e.g., `internvl_<feature>/`) with its own `requirements.txt`, its own notebook in `notebooks/kaggle_internvl_<feature>.ipynb`, and its own CPU unit tests in `tests/test_<feature>.py`. **Never modify existing packages or notebooks.**
2. **Lazy Torch Imports for CPU Testability:** Keep pure-NumPy/logic modules testable on CPU without requiring CUDA/PyTorch, and guard `torch` imports inside runtime/worker functions where appropriate.
3. **Kaggle Save & Run All Friendly:**
   - Cell 1 locks Kaggle's preinstalled `torch`/`torchvision`/`torchaudio` via a temporary pip constraints file before installing `requirements.txt`.
   - Auto-discover `/kaggle/input/*` caches and load `HF_TOKEN` from `kaggle_secrets.UserSecretsClient` if present.
   - Package all key outputs (JSON, NPZ, checkpoints, PNG figures) into `.zip` archives under `/kaggle/working/...`.
4. **No Hallucinations / Verify Before Assuming:** Always verify exact schemas, token IDs, and SHA256/fingerprint contracts directly from files on disk; ask the user whenever an external artifact or mapping contract is outside the repo.

---

## 5. Ready-to-Use Onboarding Prompt for Another Agent

Copy-paste this prompt into a new agent session:

```text
Hãy đọc kỹ tài liệu hướng dẫn tại `docs/superpowers/plans/2026-12-15-repo-onboarding-and-reading-guide.md`, sau đó đọc toàn bộ các file được liệt kê trong Mục 3 (Ordered Reading Plan) theo đúng thứ tự (chỉ đọc read-only, tuyệt đối KHÔNG sửa hay tạo bất kỳ file nào).

Sau khi đọc xong, hãy tóm tắt ngắn gọn để xác nhận bạn đã nắm chắc:
1. Kiến trúc tổng thể của repo (cache, LoRA merge, adapter RoPE, các nhánh phân tích/pruning và dữ liệu trong `data/` & `router/`).
2. Những module core nào được dùng lại read-only và quy tắc cách ly code khi thiết kế tính năng mới.

Chưa code hay sửa gì cho đến khi tôi đưa yêu cầu tiếp theo.
```
