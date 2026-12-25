# VLM Text-to-Vision Attention Representation Research Plan

> **For agentic workers:** Execute this research plan task-by-task using `search_web` and direct PDF reads (zero hallucination: separate directly-read PDF facts from web-search snippets). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce an evidence-backed literature survey and debate matrix (2024–2026, rank A/A\* & key arXiv papers) answering which text-to-vision attention representation (`last-token query`, `mean over question tokens`, `filtered visually-relevant text tokens`, `head-aware / debiased`) works best for VLM visual token pruning, how papers critique each other, and why `last` vs `mean` flips between `InternVL2.5-2B (DriveLM)` and `8B (DriveLMM-o1)`.

**Architecture:** The research runs in 5 sequential phases: (1) extract verified ground-truth facts from local PDFs already in the conversation artifacts (`MAP`, `MVPruner`, `SGPrune`), (2) systematically search 2024–2026 top-venue papers across all 4 query-aggregation schools, (3) extract direct head-to-head ablations and critiques (`last` vs `mean` vs `filtered` vs `debiased`), (4) synthesize the Taxonomy Table and Debate Matrix into a structured report at `docs/research/2026-12-25-attention-representation-survey.md`, and (5) verify every citation, equation, and number against its primary source with zero unverified claims.

**Architecture Diagram:**

```mermaid
graph TD
    subgraph "Phase 1: Local PDF Ground Truth"
        P1["MAP (arXiv:2608.06411v2)"]
        P2["MVPruner (arXiv:2606.27660v2)"]
        P3["SGPrune (ICLR 2027 sub)"]
    end
    subgraph "Phase 2: Targeted Web Research (2024-2026)"
        W1["School 1: Last-Token Query (FastV, PyramidDrop)"]
        W2["School 2: Mean Question Query (MAP, MVPruner, LearnPruner)"]
        W3["School 3: Filtered Text Query (SparseVLM, SGPrune)"]
        W4["School 4: Debiased / Head-Aware (HAWK, PriorTR, DriveSink, DART)"]
    end
    subgraph "Phase 3-4: Synthesis & Verification"
        S1["Taxonomy Table (Paper x Query x Layer x Debias x Task)"]
        S2["Debate Matrix (Critiques & Ablations)"]
        S3["Actionable Guidance: 2B DriveLM vs 8B DriveLMM-o1"]
    end
    P1 --> S1
    P2 --> S1
    P3 --> S1
    W1 --> S2
    W2 --> S2
    W3 --> S2
    W4 --> S2
    S1 --> S3
    S2 --> S3
```

**Tech Stack:** `read_file` (local PDFs), `search_web` (Google Scholar / arXiv / CVPR / ICCV / ECCV / ICLR / NeurIPS / ICML / AAAI / EMNLP), Markdown report (`docs/research/2026-12-25-attention-representation-survey.md`).

---

## Strict Evidence Rules

> [!IMPORTANT]
> Every claim in the final report MUST carry an explicit provenance tag:
> - **`[PDF-verified]`**: Read directly from an attached PDF (with exact page/equation/table reference).
> - **`[Web-snippet]`**: Obtained from `search_web` summary/abstract (never extrapolate unstated table numbers).
> - Never merge or conflate results from two different papers.

---

### Task 1: Audit Local PDFs Already on Disk (Ground-Truth Anchors)

**Files:**
- Read: `C:/Users/Admin/.gemini/antigravity/brain/135d280d-e558-4760-9394-775e215ffcc1/.user_uploaded/media_1797484408182_353ed8a5.pdf` (`MAP`, arXiv:2608.06411v2)
- Read: `C:/Users/Admin/.gemini/antigravity/brain/135d280d-e558-4760-9394-775e215ffcc1/.user_uploaded/media_1797744643795_7e795fbb.pdf` (`MVPruner`, arXiv:2606.27660v2)
- Read: `C:/Users/Admin/.gemini/antigravity/brain/135d280d-e558-4760-9394-775e215ffcc1/.user_uploaded/media_1797745027083_84f85c6c.pdf` (`SGPrune`, ICLR 2027 submission)

- [ ] **Step 1: Record exact query-aggregation equations from all 3 local PDFs**
  - `MAP` (p. 4, Eq. 1): $a_n^l = \frac{1}{HM}\sum_{h=1}^H \sum_{m=1}^M A^l_{h,m,n}$ (mean over all $H$ heads and $M$ question tokens, $\ell_1$-normalized; contrasts against reference question `"What is shown in this image?"` via JS divergence, Eq. 2).
  - `MVPruner` (p. 8, Eq. 5): $S_{p,i}^r = \frac{1}{\tilde{N}} \sum_{j=1}^{\tilde{N}} A^p_{i,j}$ (mean over $\tilde{N}$ instruction tokens at layer 16 of 32).
  - `SGPrune` (p. 4–5, Eq. 1–5): filters candidate text tokens $C$ to visually relevant subset $R = \{j \in C : a_j > \bar{a}\}$, removes content-independent RoPE bias $\tilde{A} = A / \Pi_{p,p'}$, selects top-$H_s$ heads ($16/32$) at $\ell = 15$, then averages over $h \in H, r \in R$.

- [ ] **Step 2: Check whether any of the 3 PDFs includes a `last` vs `mean` vs `filtered` ablation**
  - Inspect Section 4 / Appendix of each PDF for any explicit justification or ablation of query aggregation.

---

### Task 2: Research School 1 (`Last-Token Query`) & School 3 (`Filtered Text Tokens`)

**Target Papers:** `FastV` (ECCV 2024), `PyramidDrop` (CVPR 2025), `SparseVLM` (ICML 2025), `FiCoCo` / `FitPrune` (AAAI 2025).

- [ ] **Step 1: Run targeted web searches for `FastV` and `PyramidDrop` query definitions & ablations**
  - Query 1: `"FastV" "last token" OR "average attention" visual token pruning VLM ablation`
  - Query 2: `"PyramidDrop" "last token" OR "instruction tokens" text-to-vision attention pruning`

- [ ] **Step 2: Run targeted web searches for `SparseVLM` critique of `last-token` and `all-token mean`**
  - Query 3: `"SparseVLM" "raters" text tokens "last token" OR "mean" visual token pruning ablation`
  - Record: exact reason `SparseVLM` rejects raw `all-text mean` (irrelevant stopwords/system tokens dilute attention) and how its text-rater selection works.

---

### Task 3: Research School 2 (`Mean Question`) & School 4 (`Debiased / Head-Aware / Anti-Attention`)

**Target Papers:** `DART` (EMNLP 2025), `VisionZip` (CVPR 2025), *Beyond Text-Visual Attention* (ICCV 2025), `LearnPruner` (ICLR 2026), `HAWK` (CVPR 2026), `HoloV` (2025/2026), `DriveSink` (arXiv:2612.05634).

- [ ] **Step 1: Search critiques of raw text-to-vision attention (`last` & `mean`)**
  - Query 1: `"Beyond Text-Visual Attention" ICCV 2025 "last token" OR "positional bias" OR "attention shift"`
  - Query 2: `"DART" "Stop Looking for Important Tokens" attention bias "last token" OR "mean"`
  - Query 3: `"LearnPruner" "2604.23950" query attention "last token" OR "question tokens" middle layer`
  - Query 4: `"HAWK" "2604.07812" pre-RoPE attention instruction tokens head importance`

- [ ] **Step 2: Search specifically for `last token` vs `mean query` ablations on short VQA vs long CoT / reasoning VLMs**
  - Query 5: `"last token attention" "mean attention" visual token pruning MLLM CoT OR reasoning`
  - Query 6: `"attention sink" "last token" visual token pruning InternVL OR Qwen2.5-VL`

---

### Task 4: Synthesize Report (`Taxonomy Table`, `Debate Matrix`, & `2B vs 8B` Diagnosis)

**Files:**
- Create: `docs/research/2026-12-25-attention-representation-survey.md`

- [ ] **Step 1: Build the Taxonomy Table**
  - Columns: `Paper (Venue, Year)` | `Provenance` | `Query Representation` | `Head Aggregation` | `Layer` | `Debiasing` | `Backbones / Tasks`.

- [ ] **Step 2: Build the Debate Matrix (Who Critiques Whom)**
  - Organize into 4 explicit clash axes:
    1. `Last-Token` vs `All-Question Mean` (short direct answer vs long CoT reasoning; `\n` sink bias vs stopword dilution).
    2. `All-Question Mean` vs `Filtered Text Tokens` (`SparseVLM` / `SGPrune` raters vs `MAP` / `MVPruner` full question).
    3. `All Heads Mean` vs `Head-Selected` (`HAWK` / `SGPrune` top-$H_s$ heads).
    4. `Raw Attention` vs `Debiased Attention` (`RoPE removal` in `SGPrune`/`HAWK` vs `Question Contrastive` in `MAP` vs `PriorTR`).

- [ ] **Step 3: Connect directly to the user's `2B (DriveLM)` vs `8B (DriveLMM-o1)` flip**
  - Map the empirical flip observed by the user onto the literature findings (answer length `~12` vs `~192` tokens, LoRA template vs open CoT, sink behavior at delimiter tokens).
  - Propose 2 concrete, low-cost diagnostic checks the user can run if they want to unify query selection across both `2B` and `8B`.

---

### Task 5: Self-Audit & Zero-Hallucination Check

- [ ] **Step 1: Verify every citation and number in `docs/research/2026-12-25-attention-representation-survey.md`**
  - Confirm every row has a `[PDF-verified]` or `[Web-snippet]` tag.
  - Confirm no unverified table numbers or invented ablations exist.
  - Confirm no existing code packages were modified (`git status`).
