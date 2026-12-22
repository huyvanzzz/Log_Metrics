# Research Report: Efficiency Benchmarking Methodology for VLM Visual Token Pruning (Target: 1× RTX 4090)

**Date:** 2026-12-22  
**Scope:** Primary-source audit of efficiency measurement protocols (`Prefill`, `Decode`, `FLOPs %`, `KV Cache MB`, hardware/runtime fairness, and Dynamic-K Router accounting) across Autonomous Driving (AD) and General VLM visual token pruning papers and official repositories.  
**Zero-Hallucination Policy:** Every entry below is verified directly from cloned local repositories (`D:\AD\Repo_code\Prune2Drive`, `D:\AD\Repo_code\MVPruner`), current repo files, or arXiv HTML full text. Sources not directly readable are explicitly marked in Section 5.

---

## 1. Verbatim Comparison Matrix (Papers & Official Repos)

| Paper / Repo | Category | Latency Hook & Timer | Decode Protocol | FLOPs (%) Method | KV Cache (MB) Method | Kernel / Hardware Fairness |
|---|---|---|---|---|---|---|
| **Prune2Drive** *(CVPR 2026)* + `D:\AD\Repo_code\Prune2Drive\llava\model\language_model\llava_llama.py:64-162` | AD, In-LLM | `torch.cuda.Event(enable_timing=True)` + `torch.cuda.synchronize()` wrapping `self.model(...)` (LLM only, excludes ViT & `lm_head`). | **Bug in repo:** flips `self.phase = "prefill"` after 1st decode token (`L158-160`), timing only 1 decode step/sample. Reports `Speedup (Pre.)` & `Speedup (Dec.)` (Table 4). | Analytic ratio (`FLOPs %`, Table 4); no FLOPs script in repo. | Reported in MB (Table 4); no KV script in repo. | 1× A100-80GB, full DriveLM benchmark. |
| **MVPruner** *(ECCV 2026)* + `D:\AD\Repo_code\MVPruner\drivelmm-o1\modeling\modeling_internlm2_mvpruner.py:1367-1488` | AD, 2-Stage In-LLM | Identical `torch.cuda.Event` + `synchronize()` hook wrapping `self.model(...)` (includes DRA/CCTS/IRA/ITS inside LLM, excludes ViT & `lm_head`). | Same 1-step `self.phase` flip (`L1483-1487`). Reports `Prefilling (ms & ×)`, `Decoding (ms & ×)`, `Throughput (samples/s)` (Table 5) + module breakdown `DRA/CCTS/IRA/ITS (ms)` (Table 6). | Analytic ratio (`FLOPs %`, Table 5); no FLOPs script in repo. | Not in Table 5 (reports `GPU Peak Memory GB`). | 1× GPU, full DriveLMM-o1 / DriveLM benchmark. |
| **FastV** *(ECCV 2024, `arXiv:2403.06764`)* | General, In-LLM (`K=2`) | Practical latency on A-OKVQA. | End-to-end latency on A-OKVQA. | Analytic layer-sum MACs: $4nd^2 + 2n^2d + 2ndm$, summed across $K$ full layers + $(T-K)$ pruned layers. | Not reported. | Eager attention (note: HAWK explicitly notes FastV does not support FlashAttention). |
| **PyramidDrop** *(CVPR 2025, `arXiv:2410.17247`)* | General, Multi-Stage In-LLM | Inference & training time on A100-80GB. | End-to-end inference time. | Analytic layer-sum updated for SwiGLU (3 FFN linears): $4nd^2 + 2n^2d + 3ndm$ summed per stage. | Not reported in main efficiency table. | Uses FlashAttention (avoids full attention materialization). |
| **SparseVLM** *(ICML 2025, `arXiv:2410.04417`)* | General, Multi-Stage In-LLM | CUDA time on 1× A100-80GB (includes image encoding if applicable, KV load, transformer forward; excludes model loading). | Identical prompt lengths & single-image inputs. | Analytic `FLOPs (T)` (notes rater attention cost $L_t \times L_v$ is negligible). | Not reported in main table. | FlashAttention, 1× A100-80GB. |
| **VisionZip** *(CVPR 2025, `arXiv:2412.04467`, Table 4)* | General, Pre-LLM | Practical total time (s) + per-sample `Prefilling time (ms)` on 1× A800-80GB on full **POPE**. | Full POPE total runtime. | Not in Table 4. | Reports CUDA Memory Save (Appendix B.3). | 1× A800-80GB, FlashAttention. |
| **DivPrune** *(CVPR 2025, `arXiv:2503.02175`, Sec 4.5)* | General, Pre-LLM | `Prefill time` + `End-to-End (E2E)` latency + `max allocated memory` on full **VideoChatGPT (499 samples)**. | Natural E2E generation on 499 samples. | Not in Sec 4.5. | Reports max allocated memory (MB). | Single GPU; explicitly includes distance-matrix pruning cost in Prefill. |
| **CDPruner** *(2025, `arXiv:2506.10967`, Table 5)* | General, Pre-LLM | `Prefill Time (ms)` & **`Decode Time (ms/token)`** on full **POPE** (`LLaVA-NeXT-7B/13B`). | Per-token decode latency (`ms/token`). | Analytic `FLOPs (T)` (41.7 T → 4.2–4.5 T). | **Exact post-prefill analytic/physical KV Cache (MB):** `2880` tokens → `1440.0 MB` (`0.5 MB/token` across 32 layers); `320` avg tokens → `160.2–161.2 MB`. | Single GPU, matched layer-averaged `#Token = 320` across FastV, PDrop, SparseVLM, VisionZip, CDPruner. |
| **HAWK** *(CVPR 2026, `arXiv:2604.07812`, Table 5)* | General, Dynamic/Head-Aware | Benchmark on 8 GPUs; **efficiency separately on 1 GPU** (full **MME**, total E2E minutes/seconds). | Full MME E2E latency. | Not in Table 5. | Per-sample `KV Cache (MB)` + `GPU Memory (GB)`. | 1 GPU, FlashAttention (explicitly excludes FastV due to FlashAttention incompatibility). |
| **PruneSID** *(ICLR 2026, `arXiv:2603.09480v2`, Table 8)* | General, Pre-LLM (Dynamic option) | Per-sample `Prefilling Time (ms)` & `Inference Time (ms)` on 1× A800-80GB on full **POPE**. | Per-sample E2E inference time. | Not in Table 8. | Not in Table 8. | 1× A800-80GB (follows VisionZip Table 4). |
| **MAP** *(`arXiv:2608.06411`, Table 7)* | General, Pre-LLM (Learned Predictor) | Average `Prefill (ms)` & `End-to-End (ms)` across 10 benchmarks (includes lightweight predictor overhead). | E2E ms across 10 benchmarks. | Not in Table 7. | `KV Cache (MB)` (`576 → 336 MB`, `32 → 64 MB`, i.e., post-prefill visual + text KV). | Single GPU; predictor runs before LLM. |
| **E-AdaPrune** *(`arXiv:2603.05950`, RQ3)* | General, Dynamic Budget | Total runtime (s) on full **MMBench** on 1× A6000 + explicit budget-determination overhead (`rSVD ~8 ms/image`). | Full MMBench runtime. | Matched `Mean K`. | Not in RQ3. | 1× A6000; explicitly charges budget-determination overhead to total latency. |
| **Local Repo** (`internvl_router/flops.py`, `docs/internvl2_5_2b_benchmark.md`) | Local InternVL2.5-2B | Wall-clock timing with `quota = min(len(GT)+1, 512)` at `batch_size=16` on 2× T4 (no per-phase Prefill/Decode split). | Fixed GT `quota` (explicitly NOT natural-EOS quality). | Exact 2-FLOP-per-MAC GQA + SwiGLU analytic formula (`llm_prefill_flops` + `router_flops`), cross-checked with `FlopCounterMode`. | Not yet implemented. | FP16 SDPA (`FLASH_ATTENTION` / `EFFICIENT_ATTENTION`), cached projected visual features (ViT excluded). |

---

## 2. Key Technical Findings & Pitfalls Discovered

### 2.1. Prefill vs. Decode Timing Boundaries
1. **What belongs inside `Prefill (ms)`?**
   - **Consensus (`Prune2Drive`, `MVPruner`, `DivPrune`, `MAP`, `E-AdaPrune`):** `Prefill (ms)` MUST include **every online pruning/routing cost** (e.g., `MLP Scorer` + `Dynamic Router` forward for Ours; `DRA + CCTS` + Layer-11 attention + `IRA + ITS` for MVPruner; Layer-1 attention + Top-K for FastV) plus the 24-layer LLM prefill forward.
   - **ViT / Projector exclusion:** Both `Prune2Drive` and `MVPruner` place `cuda.Event` around `self.model(...)` (LLM only, excluding ViT). Since our repo already uses pre-projected visual features (`(6, 256, 2048)` FP16), excluding ViT matches both `Prune2Drive` and `MVPruner` AND isolates the exact acceleration of LLM inference. *(If desired, we can note "LLM-only prefill, identical ViT cost across all methods".)*
2. **Critical Bug to Avoid in `Decode` Timing:**
   - Both `Prune2Drive` (`llava_llama.py:158-160`) and `MVPruner` (`modeling_internlm2_mvpruner.py:1483-1487`) have a bug that flips `self.phase` back to `"prefill"` after the **1st decode token**, so their code only times 1 decode step per sample.
   - **Correct protocol (matching `CDPruner` Table 5):** Time **every** decode step $t = 1 \dots G_i$ with `torch.cuda.Event` (or wrap the decode loop after prefill), divide by the actual number of decode steps $G_i$ to get **`Decode Time (ms/token)`**, and compute `Speedup (Dec.) = mean_ms_per_tok(Base) / mean_ms_per_tok(Method)`.
   - **Why `ms/token` is essential for fairness:** Under natural-EOS generation, pruned methods sometimes generate slightly shorter or longer answers than `Base`. Reporting **`ms/token`** (per-token decode latency) removes answer-length distortion without needing artificial GT `quota`!
3. **Kernel Fairness (`SDPA` across all methods):**
   - `HAWK` had to exclude `FastV` because `FastV`'s naive implementation breaks FlashAttention.
   - Our repo's `internvl_online_pruning/engine.py` already solves this cleanly: **all 24 layers** of `Base`, `MVPruner`, `FastV`, and `Ours` run the **exact same FP16 SDPA kernel** (`FLASH_ATTENTION` / `EFFICIENT_ATTENTION`), and `MVPruner`/`FastV` only compute chunked query-to-visual attention at their single `attention_layer`. This is maximally fair to in-LLM baselines.

### 2.2. Analytic `FLOPs (%)` Formula (Generalized for Multi-Stage & Dynamic-K)
- **Consensus (`FastV` → `PyramidDrop` SwiGLU update → `internvl_router/flops.py` GQA update):**
  For `InternLM2-1.8B` (`layers=24`, `hidden=2048`, `heads=16`, `kv_heads=8`, `head_dim=128`, `intermediate=8192`, `vocab=92553`), at layer $\ell \in \{0..23\}$ with physical sequence length $n_\ell = n_{\text{text}} + N_{\text{vis},\ell}$:
  $$\text{FLOPs}_\ell(n_\ell) = 2 n_\ell h (d + 2 d_{kv}) + 4 n_\ell^2 d + 2 n_\ell d h + 6 n_\ell h m$$
  where $d = 16 \times 128 = 2048$, $d_{kv} = 8 \times 128 = 1024$, $h = 2048$, $m = 8192$.
  - Total LLM prefill FLOPs for sample $i$: $\sum_{\ell=0}^{23} \text{FLOPs}_\ell(n_{i,\ell}) + 2 h V$ (last-position `lm_head`).
  - Add method-specific overhead FLOPs (e.g., `router_flops` + `scorer_flops` for Ours; `DRA/CCTS` + `attention_layer` for MVPruner; `attention_layer` for FastV — all tiny, `< 0.5%` of Base, but transparent and cross-checkable via `FlopCounterMode`).
  - Report $\text{FLOPs (\%)} = \frac{\text{mean}_i(\text{Total FLOPs}_i^{\text{method}})}{\text{mean}_i(\text{Total FLOPs}_i^{\text{base}})} \times 100\%$.

### 2.3. `KV Cache (MB)` Formula
- **Consensus (`CDPruner` Table 5, `MAP` Table 7, `HAWK` Table 5):** Post-prefill physical KV cache size summed across all 24 layers (FP16, 2 bytes):
  $$\text{KV Cache}_i \text{ (MB)} = \frac{2 \text{ (K,V)} \times 2 \text{ (FP16)} \times H_{kv} \times d_h \times \sum_{\ell=0}^{23} n_{i,\ell}}{1024^2} = \frac{4096 \times \sum_{\ell=0}^{23} n_{i,\ell}}{1024^2}$$
  - Automatically handles **single-stage Pre-LLM** ($n_{i,\ell}$ constant across 24 layers), **multi-stage In-LLM** (`MVPruner`, `FastV` — exact per-layer sum), and **Dynamic-K Router** (averaged across samples $i$).
  - Can be cross-checked directly against `sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in past_key_values) / 1024**2` on GPU!

---

## 3. Recommended Protocol for 1× RTX 4090

| Dimension | Recommended Choice | Rationale |
|---|---|---|
| **Hardware & Batch** | 1× RTX 4090, `batch_size = 1`, `FP16`, `allow_tf32 = False`, SDPA (`FLASH_ATTENTION` / `EFFICIENT_ATTENTION`) | Matches `Prune2Drive`, `MVPruner`, `CDPruner`, `HAWK`, `VisionZip`; fair across Pre-LLM & In-LLM. |
| **Warmup** | 10 samples (discarded from timing) | Stabilizes CUDA kernels, allocator, and GPU clock before recording. |
| **Prefill Timing** | `torch.cuda.Event` + `synchronize()` wrapping `[online selection/router + 24-layer LLM prefill]` (ViT excluded, cached features) | Matches `Prune2Drive` / `MVPruner` / `E-AdaPrune`; charges router/scorer/selection overhead honestly. |
| **Decode Timing** | Time **all** decode steps under natural EOS, divide by `num_decode_steps` → **`ms/token`**; `Speedup (Dec.) = Base_ms_per_tok / Method_ms_per_tok` | Fixes MVPruner/Prune2Drive 1-step bug; removes answer-length bias without needing GT `quota`. |
| **FLOPs (%)** | Per-layer analytic SwiGLU+GQA formula (matching `internvl_router/flops.py`) + online selector/router FLOPs, divided by Base | Exact for multi-stage (`MVPruner`, `FastV`) & dynamic-K (`Router`), deterministic, cross-checked with `FlopCounterMode`. |
| **KV Cache (MB)** | Post-prefill physical KV cache summed across 24 layers, verified against actual `past_key_values` bytes | Matches `CDPruner` / `MAP` / `HAWK` verbatim. |
| **Sample Set** | **Option A (Gold standard):** Full 16,817 DriveLM test set (~1.5–3h/config on 4090). **Option B (Fast):** Fixed stratified subset (`N = 2,000`, stratified by `frame` + `acc_type`, fixed seed, verified `|ΔMean K| < 0.5` & `|Δgen_len| < 1–2%`). | Both supported by the same script (`--sample-ids` optional). |

---

## 4. Open Decisions for User Sign-Off (Before Any Code Plan)

1. **Sample set on RTX 4090:** Full 16,817 test set (Option A) vs. Stratified 2,000-sample subset (Option B) — or build support for both?
2. **Decode protocol:** Natural-EOS `ms/token` (recommended, matches `CDPruner` and avoids GT `quota`) vs. fixed decode length (e.g., 32 tokens)?
3. **Router/Selection breakdown:** Include `Router/Scorer` time inside `Prefill (ms)` for the main table AND log a separate breakdown column (`Sel./Router ms`) for ablation (like `MVPruner` Table 6)?

---

## 5. Sources Not Directly Readable (Explicit Disclosure)

- Local PDFs in `D:\AD\Paper\` (`LearnPruner` ICLR 2026, `V2Drop` CVPR 2026, `Prune2Drive`, `MVPruner`) could not be text-extracted programmatically in this turn because neither `fitz` (`PyMuPDF`) nor `pypdf` is installed in the active Python environment. `Prune2Drive` and `MVPruner` were verified directly from their **cloned local GitHub repos** (`D:\AD\Repo_code\Prune2Drive`, `D:\AD\Repo_code\MVPruner`) plus prior manual PDF audit recorded in `docs/research/2026-12-20-pruning-comparison-baselines.md`.
- `DART` (`2502.11494`) and the official GitHub repos of `LearnPruner` and `V2Drop` were not fetched in this pass and are therefore excluded from the verbatim matrix above.
