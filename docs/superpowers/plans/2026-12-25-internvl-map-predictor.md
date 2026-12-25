# Full Online MAP (`Middle-layer Attention Prediction`) Implementation Plan (Verified v2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement full end-to-end **online MAP** (`arXiv:2608.06411v2`, Eq. 1–4) in a standalone package `internvl_map_predictor/` + Kaggle T4 × 2 notebook: extract and save **full 24-layer** question-mean & reference attention on the `34,138`-row router train split (`3,673` unique frames), split `90/10` **by frame chunks (zero frame overlap) stratified by question categories (`qtype × has_coords`)**, compute QCTS teachers (`l*`, `p^{l*}`), train the lightweight `AttentionPredictor` (`input_dim=2048, hidden_dim=256, proj_dim=128`, `1,246,208` params ≈ `1.25M`, 10 epochs, KL loss), and run online pre-LLM pruning (`MAP_div153` with `K=153, K0=115` and `MAP_div76` with `K=76, K0=57`) on all `16,817` official DriveLM test questions scored strictly with **`drivevqa_eval`**.

**Architecture:** Strictly isolated new package `internvl_map_predictor/` (zero edits to any existing/legacy package or `.gitignore`). Reuses verified read-only repo contracts:
- `internvl_router.labels.read_table` (`34,138` rows / `3,673` frames / `49` logs from `router/router_nll.json`)
- `internvl_online_pruning.artifacts.resolve_inputs` (resolves `all-splits projected cache`, merged LoRA model at pinned `adde5155af54600fceacecf17c2ae2f4543b6bd3`, and `test.jsonl` without needing any prior attention export)
- `internvl_online_pruning.artifacts.add_question_positions` (character-exact sentinel offset mapping — excludes system prompt, `<img>`, `<IMG_CONTEXT>`, `</img>`, leading `\n`, and trailing `<|im_end|>\n<|im_start|>assistant\n`)
- `internvl_analysis.collector.collect_replay_attention` + `internvl_benchmark.adapter.fuse_and_compact` (exact FP32 MAP Eq. 1 head- & question-averaged attention over all 24 layers, left-pad offset aware)
- `internvl_router.prepare.extract_embedding` (frozen `language_model.model.tok_embeddings.weight` `[92553, 2048]` FP16)
- `internvl_map_qcts.qcts.js_divergence_layers` + `_l1_normalize_f64` (exact FP64 MAP Eq. 2 QCTS)
- `internvl_div_ablation.selection.select_diversity_all` (exact FP32 GPU MAP Eq. 4 orthogonal residual Gram-Schmidt)
- `internvl_map_qcts.worker.execute_config` + `internvl_topk_benchmark.generation.generate_batch` (Before-Block-0 generation, original RoPE positions, natural EOS, no `quota` field)
- `drivevqa_eval.score.score_rows` (PTB language metrics + 7,525 closed-answer ACC, passes `tests/test_scorer_guard.py`)

**Architecture Diagram:**

```mermaid
graph TD
    subgraph "Offline Phase 1: 24-Layer Mean Attention Extraction (2x T4, Resumable)"
        D1["router/router_nll.json (34,138 rows / 3,673 frames / 49 logs)"] --> D2["add_question_positions (character-exact question tokens only)"]
        D1 --> SP["90/10 Frame-Chunk Split (chunk=8 frames/log, zero frame leak, stratified by qtype x has_coords)"]
        C1["all-splits projected cache (projected.npy)"] --> E1["2-GPU collect_replay_attention (all 24 layers, FP32, left-pad aware)"]
        D2 --> E1
        E1 --> S1["attention_24layer/ref_mean_attn.npy (3673, 24, 1536) FP16 (~0.27 GB)"]
        E1 --> S2["attention_24layer/train_mean_attn.npy (34138, 24, 1536) FP16 (~2.52 GB)"]
    end

    subgraph "Offline Phase 2: QCTS + Predictor Training (1x T4, 10 epochs)"
        S1 --> Q1["MAP Eq. 2 QCTS (FP64): l* = argmax_l JS(p^l || p^l_ref)"]
        S2 --> Q1
        Q1 --> Q2["qcts/p_star.npy (34138, 1536) FP32 + l_star.npy + 24-layer histogram"]
        SP --> T2["AttentionPredictor Eq. 3 (2048->256->256->128 + InternLM2 RoPE, 1.25M params)"]
        Q2 --> T2
        C1 --> T2
        T2 --> CKPT["predictor/best_predictor.pt (lowest val KL)"]
    end

    subgraph "Online Phase 3-4: Test Inference & Benchmark (2x T4, 16,817 rows)"
        CKPT --> INF["Online Predictor on Test (NO LLM attention!) -> pred_p_hat (16817, 1536)"]
        INF --> DIV["MAP Eq. 4 Diversity (GPU Gram-Schmidt)"]
        DIV --> G0["GPU 0: MAP_div153 (K=153, K0=115, Before Block 0)"]
        DIV --> G1["GPU 1: MAP_div76 (K=76, K0=57, Before Block 0)"]
        G0 --> SC["drivevqa_eval.score.score_rows (PTB + 7,525 ACC)"]
        G1 --> SC
        SC --> ZIP["map_predictor_results.zip"]
    end
```

**Tech Stack:** Python 3.10+, PyTorch (FP32 predictor training/inference with `tf32=False`, FP16 LLM generation), NumPy, Transformers 4.46.3, `drivevqa_eval`, `pytest`.

---

## Paper Provenance vs. Locked Design Audit

> [!IMPORTANT]
> **Primary reference:** `MAP` (`arXiv:2608.06411v2`, 9-page PDF, no public GitHub repo and no Appendix). Branch `origin/duong-ablation` was inspected strictly as a reference.
> - **Paper-defined (exact):**
>   - **Eq. 1:** Per-layer text-to-vision attention averaged over all $H=16$ heads and $M$ question tokens, $\ell_1$-normalized over all $N=1536$ visual tokens.
>   - **Eq. 2 (QCTS):** Reference question `"What is shown in this image?"`, $l^\star = \arg\max_l D_{\text{JS}}(\mathbf{p}^l, \mathbf{p}^l_{\text{ref}})$ (natural log, exact FP64).
>   - **Eq. 3 (Predictor):** Modality-specific MLPs $f_T, f_V$, linear projections $\mathbf{W}_Q, \mathbf{W}_K$ (no $W_V, W_O$), RoPE at original unpadded sequence positions (`image_positions`, `question_positions` matching `fuse_and_compact`'s `prompt_positions`), $\hat{p}_n = \frac{1}{M}\sum_{m=1}^M \operatorname{softmax}_n(\langle \mathbf{W}_Q f_T(\mathbf{t}_m), \mathbf{W}_K f_V(\mathbf{v}_n)\rangle / \sqrt{d})$, trained with frozen MLLM minimizing $D_{\text{KL}}(\mathbf{p}^{l^\star} \| \hat{\mathbf{p}})$.
>   - **Eq. 4 (Selection):** Top-$K_0$ by $\hat{\mathbf{p}}$, then greedy $\arg\max_i \hat{p}_i \|\mathbf{v}_i - \mathbf{B}_{t-1}\mathbf{B}_{t-1}^\top \mathbf{v}_i\|_2$ until $K$ tokens, restored to ascending order with original RoPE positions, pruned before LLM Layer 0.
> - **Locked with user (omitted in 9-page PDF):**
>   - Train data: `router/router_nll.json` (`34,138` rows / `3,673` unique frames / `49` nuScenes logs), pinned adapter `huyvanzzz/internvl2_5-2b-drivelm-lora-ep1@adde5155af54600fceacecf17c2ae2f4543b6bd3` (verified live on HF Hub).
>   - **Split rule (90/10):** Frame-disjoint temporal chunks (`chunk_frames=8` contiguous frames per log — **zero frame overlap between train and val**, preventing both frame leakage and near-duplicate adjacent-frame leakage), **stratified across all joint `(qtype, has_coords)` question buckets + total row count** using greedy + local-swap optimization (exact same verified strategy as `internvl_router/split.py`).
>   - Predictor sizes: `input_dim=2048`, `hidden_dim=256`, `proj_dim=128` (`1,246,208` params ≈ `1.25M`), 2-layer GELU MLP, InternLM2 rotate-half RoPE (`rope_base=1_000_000.0`).
>   - Training recipe: `10` epochs, `AdamW(lr=3e-4, weight_decay=0.01)`, `CosineAnnealingLR`, `batch_size=32`, grad clip `1.0`, FP32 (`tf32=False`), best checkpoint by `val KL`.
>   - Eval configs: `MAP_div153` (`K=153, K0=115`, ↓90%) and `MAP_div76` (`K=76, K0=57`, ↓95%). No latency measurement.
>   - Saved reusable 24-layer attention exports: `attention_24layer/ref_mean_attn.npy` `(3673, 24, 1536)` FP16 (~0.27 GB) and `attention_24layer/train_mean_attn.npy` `(34138, 24, 1536)` FP16 (~2.52 GB), plus `PRECOMPUTED_ATTN_DIR` reuse across sessions.

---

## Verified Audit Checklist (Bugs Prevented Upfront)

1. **Left-padding offset in `collect_replay_attention`:** `internvl_benchmark.adapter.fuse_and_compact` left-pads every batch (`ids[i, -n:] = tokens`). In `extract.py`, both `image_positions` and `question_positions` MUST be shifted by `offset = width - len(row['input_ids'])` before calling `collect_replay_attention` (identical to `internvl_prompt_mean/collector.py:29-31`).
2. **Exact RoPE positions in `AttentionPredictor`:** `fuse_and_compact` places unpadded indices `0 .. len(input_ids)-1` into `prompt_positions` (regardless of left-padding). Thus `AttentionPredictor` receives unpadded `row['question_positions']` and `row['image_positions']`, guaranteeing 100% exact relative RoPE distances matching `InternLM2`.
3. **No stray `\n` in question tokens:** `internvl_online_pruning.artifacts.add_question_positions` uses a character-level sentinel `'ONLINE_QUESTION_BOUNDARY_7d290a'` + fast tokenizer `offset_mapping` + native/fast ID parity assertion, ensuring **zero** system prompt, **zero** `<img>`/`</img>`/`<IMG_CONTEXT>`, **zero** leading `\n`, and **zero** `<|im_end|>\n<|im_start|>assistant\n`.
4. **No `prompt_attention_input` required:** `prepare_map_predictor_run` resolves `all-splits projected cache` + merged LoRA model via `internvl_online_pruning.artifacts.resolve_inputs` using pinned `ADAPTER_REPO` / `ADAPTER_REVISION` from `router/manifest.json` (or `MERGED_MODEL_INPUT` directly).
5. **Strict `drivevqa_eval` compliance:** `internvl_topk_benchmark.generation.generate_batch` emits `prediction`, `generated_ids`, `generated_length`, `stop_reason` (no `'quota'` field). `runtime.py` imports **`from drivevqa_eval.score import score_rows`** only — passing `tests/test_scorer_guard.py`.
6. **Zero RAM blowup during training:** `train_predictor` reads frames from `CacheReader` (`mmap_mode='r'`) on demand per batch (and groups/shuffles with optional per-epoch frame-clustered minibatching or direct memmap indexing — peak RAM < 1 GB, never loading the 23 GB `projected.npy` into RAM!).

---

## File Structure

All files are **new** — zero edits to any existing package or `.gitignore`:

- Create: `internvl_map_predictor/__init__.py`
- Create: `internvl_map_predictor/requirements.txt`
- Create: `internvl_map_predictor/config.py`
- Create: `internvl_map_predictor/data.py`
- Create: `internvl_map_predictor/extract.py`
- Create: `internvl_map_predictor/model.py`
- Create: `internvl_map_predictor/worker.py`
- Create: `internvl_map_predictor/runtime.py`
- Create: `notebooks/kaggle_internvl_map_predictor.ipynb`
- Create: `tests/test_map_predictor.py`

---

### Task 1: Package Skeleton & Config (`config.py`, `requirements.txt`, `__init__.py`)

**Files:**
- Create: `internvl_map_predictor/config.py`
- Create: `internvl_map_predictor/requirements.txt`
- Create: `internvl_map_predictor/__init__.py`
- Test: `tests/test_map_predictor.py`

- [ ] **Step 1: Write failing config tests in `tests/test_map_predictor.py`**

```python
import pytest


def test_config_defaults_and_eval_specs():
    from internvl_map_predictor.config import (
        ADAPTER_REPO,
        ADAPTER_REVISION,
        EVAL_SPECS,
        LAYERS,
        PREDICTOR_CFG,
        REFERENCE_QUESTION,
        SPLIT_CFG,
        TRAIN_CFG,
        VISUAL,
        validate_eval_specs,
    )

    assert VISUAL == 1536
    assert LAYERS == 24
    assert REFERENCE_QUESTION == 'What is shown in this image?'
    assert ADAPTER_REPO == 'huyvanzzz/internvl2_5-2b-drivelm-lora-ep1'
    assert ADAPTER_REVISION == 'adde5155af54600fceacecf17c2ae2f4543b6bd3'
    assert PREDICTOR_CFG == dict(input_dim=2048, hidden_dim=256, proj_dim=128, rope_base=1_000_000.0)
    assert TRAIN_CFG['epochs'] == 10
    assert SPLIT_CFG == dict(val_fraction=0.10, chunk_frames=8, seed=42)
    assert [(s['name'], s['k'], s['k0'], s['gpu']) for s in EVAL_SPECS] == [
        ('MAP_div153', 153, 115, 0),
        ('MAP_div76', 76, 57, 1),
    ]
    validate_eval_specs(EVAL_SPECS)
    with pytest.raises(ValueError):
        validate_eval_specs([dict(name='bad', k=76, k0=80, gpu=0)])
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_map_predictor.py::test_config_defaults_and_eval_specs -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `config.py`, `requirements.txt`, `__init__.py`**

```python
# internvl_map_predictor/config.py
"""Constants and validators for full online MAP (arXiv:2608.06411v2)."""

from __future__ import annotations

import re

SCHEMA = 'internvl-map-predictor-v1'
VISUAL = 1536
LAYERS = 24
EPS = 1e-12
REFERENCE_QUESTION = 'What is shown in this image?'
COORD_RE = re.compile(r'<c\d+,CAM_[A-Z_]+,\d+\.\d+,\d+\.\d+>')

ADAPTER_REPO = 'huyvanzzz/internvl2_5-2b-drivelm-lora-ep1'
ADAPTER_REVISION = 'adde5155af54600fceacecf17c2ae2f4543b6bd3'

PREDICTOR_CFG = dict(
    input_dim=2048,
    hidden_dim=256,
    proj_dim=128,
    rope_base=1_000_000.0,
)

SPLIT_CFG = dict(
    val_fraction=0.10,
    chunk_frames=8,
    seed=42,
)

TRAIN_CFG = dict(
    epochs=10,
    batch_size=32,
    lr=3e-4,
    weight_decay=0.01,
    grad_clip=1.0,
    seed=42,
)

EVAL_SPECS = (
    dict(name='MAP_div153', k=153, k0=115, gpu=0),
    dict(name='MAP_div76', k=76, k0=57, gpu=1),
)

EXTRACT_CHUNK_SIZE = 256
EXTRACT_BATCH_SIZE = 4
BENCH_BATCH_SIZE = 8


def validate_eval_specs(specs) -> list[dict]:
    if not specs:
        raise ValueError('EVAL_SPECS must be non-empty')
    seen = set()
    out = []
    for item in specs:
        name = str(item['name'])
        k = int(item['k'])
        k0 = int(item['k0'])
        gpu = int(item['gpu'])
        if name in seen:
            raise ValueError(f'Duplicate config name: {name}')
        if not (1 <= k0 <= k <= VISUAL):
            raise ValueError(f'{name}: expected 1 <= k0 <= k <= {VISUAL}, got k0={k0}, k={k}')
        if gpu not in (0, 1):
            raise ValueError(f'{name}: gpu must be 0 or 1, got {gpu}')
        seen.add(name)
        out.append(dict(name=name, k=k, k0=k0, gpu=gpu))
    return out
```

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/test_map_predictor.py::test_config_defaults_and_eval_specs -v`
Expected: PASS.

---

### Task 2: Frame-Disjoint Stratified 90/10 Split, Exact Question Spans & Ragged Packing (`data.py`)

**Files:**
- Create: `internvl_map_predictor/data.py`
- Test: `tests/test_map_predictor.py`

**Design details:**
- `make_stratified_frame_split(records, *, val_fraction=0.10, chunk_frames=8, seed=42)`:
  1. Calls `frame_table(records)` and `make_chunks(frames, chunk_frames)` (same proven frame-grouping & contiguous temporal chunking per nuScenes log as `internvl_router/split.py`).
  2. Assigns each record a joint question stratum: `stratum = (r['qtype'], bool(COORD_RE.search(r['question'])))` (up to 8 joint strata: `perception/prediction/planning/behavior` × `WITH_COORDS/NO_CAM_TAG`, plus total row count column!).
  3. Builds `counts` `(num_chunks, num_strata + 1)` and runs deterministic greedy + local swap optimization (`fractions = (1.0 - val_fraction, val_fraction)`) to minimize weighted relative deviation across every question stratum AND total rows!
  4. Returns `row_split` (`0 = train`, `1 = val`, length `len(records)`), `frame_split`, and `report` proving:
     - `train_frames ∩ val_frames == ∅` (strict assertion!)
     - `train_rows`, `val_rows`, `val_row_fraction`
     - `per_stratum_counts` (`train` vs `val`) & `max_stratum_relative_error`.
- `tokenize_with_question_positions(rows, model_dir)`:
  - Tokenizes unique questions once using native `AutoTokenizer(..., use_fast=False)` + `render_prompt`, then runs `internvl_online_pruning.artifacts.add_question_positions` (character-exact sentinel offset mapping + native/fast ID parity) so every row has exact `input_ids`, `image_positions` (`len == 1536`), and `question_positions` (exact question tokens only, zero `\n`/template).
- `build_ref_rows(unique_feature_indices, model_dir, reference_question=REFERENCE_QUESTION)`:
  - Tokenizes `reference_question` once with exact `question_positions`, builds `F` rows (`slot = 0..F-1`, `feature_index`).
- `pack_question_arrays(rows, vocab)` + `padded_question_batch(packed, indices)`:
  - Packs ragged `local_ids` (`int32`), `q_positions` (`int32`, unpadded RoPE positions!), `offsets` (`int64`), and `image_positions` (`int32`, `[1536]` verified identical across rows or `[N, 1536]`).

- [ ] **Step 1: Write failing tests for frame-disjoint stratified 90/10 split (including real `router/router_nll.json` check!) and ragged packing in `tests/test_map_predictor.py`**

```python
def test_stratified_frame_split_is_frame_disjoint_and_question_balanced():
    import numpy as np
    from internvl_map_predictor.data import make_stratified_frame_split

    qtypes = ('perception', 'prediction', 'planning', 'behavior')
    records = []
    idx = 0
    for log_i in range(10):
        for frame_i in range(24):
            fk = f'log{log_i}_f{frame_i}'
            for j in range(4):
                qt = qtypes[(frame_i + j) % 4]
                q = f'What is <c1,CAM_FRONT,100.0,200.0>?' if j % 2 == 0 else 'Describe the scene.'
                records.append(dict(
                    index=idx, log=f'log_{log_i}', timestamp=frame_i * 500_000,
                    frame_key=fk, feature_index=log_i * 24 + frame_i, qtype=qt, question=q,
                ))
                idx += 1

    split1, rep1 = make_stratified_frame_split(records, val_fraction=0.10, chunk_frames=8, seed=42)
    split2, _ = make_stratified_frame_split(records, val_fraction=0.10, chunk_frames=8, seed=42)
    assert split1.tolist() == split2.tolist()
    train_frames = {r['frame_key'] for r, s in zip(records, split1) if s == 0}
    val_frames = {r['frame_key'] for r, s in zip(records, split1) if s == 1}
    assert train_frames and val_frames and train_frames.isdisjoint(val_frames)
    assert abs(rep1['val_row_fraction'] - 0.10) < 0.02
    assert rep1['max_stratum_relative_error'] < 0.15


def test_pack_question_tokens_and_positions():
    import numpy as np
    from internvl_map_predictor.data import pack_question_arrays, padded_question_batch

    rows = [
        dict(input_ids=[1, 92546, 10, 20, 30, 92542], question_positions=[2, 3, 4], image_positions=[1]),
        dict(input_ids=[1, 92546, 20, 40, 92542], question_positions=[2, 3], image_positions=[1]),
    ]
    vocab = np.array([10, 20, 30, 40], dtype=np.int32)
    packed = pack_question_arrays(rows, vocab)
    assert packed['offsets'].tolist() == [0, 3, 5]
    assert packed['local_ids'].tolist() == [0, 1, 2, 1, 3]
    assert packed['q_positions'].tolist() == [2, 3, 4, 2, 3]
    ids, pos, mask = padded_question_batch(packed, [0, 1])
    assert ids.tolist() == [[0, 1, 2], [1, 3, 0]]
    assert pos.tolist() == [[2, 3, 4], [2, 3, 0]]
    assert mask.tolist() == [[True, True, True], [True, True, False]]
```

- [ ] **Step 2: Run tests to verify failure**

Run: `pytest tests/test_map_predictor.py -k "stratified_frame_split or pack_question" -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `internvl_map_predictor/data.py`**

- [ ] **Step 4: Run tests to verify pass**

Run: `pytest tests/test_map_predictor.py -k "stratified_frame_split or pack_question" -v`
Expected: PASS.

---

### Task 3: Full 24-Layer Mean-Attention Extraction & Exact FP64 QCTS (`extract.py`)

**Files:**
- Create: `internvl_map_predictor/extract.py`
- Test: `tests/test_map_predictor.py`

**Design details:**
- `extract_mean_attention_batch(model, batch_rows, projected, *, query_chunk_size=8)`:
  - Calls `internvl_benchmark.adapter.fuse_and_compact(model, batch_rows, projected, topk=False)`
  - Computes exact left-padding shift `offset = width - len(row['input_ids'])` for each sample in the batch
  - Passes `shifted_q_pos = [[offset + p for p in r['question_positions']] for r in batch_rows]` and `shifted_img_pos = [[offset + p for p in r['image_positions']] for r in batch_rows]` into `internvl_analysis.collector.collect_replay_attention(model, batch, shifted_q_pos, shifted_img_pos, layer_ids=tuple(range(24)), query_chunk_size=query_chunk_size)`
  - Validates finite, nonnegative, row sum ≤ `1.0001`, returns `(B, 24, 1536)` FP32.
- `run_extraction_chunks(chunks_dir, rows, chunk_starts, chunk_size, model, reader, *, batch_size=4, progress=...)`:
  - Saves each chunk atomically (`chunk_{start:06d}.npy`) in FP16 with resume check (skips already-written valid chunks).
- `finalize_24layer_array(chunks_dir, total_rows, chunk_size, out_path, *, layers=24, visual=1536)`:
  - Streams chunks into a temp memmap `(total_rows, 24, 1536)` FP16 and atomically replaces `out_path` (`ref_mean_attn.npy` and `train_mean_attn.npy`).
- `compute_qcts_from_24layer(train_attn_path, ref_attn_path, frame_slots, *, out_dir, block_size=256, questions=None)`:
  - Streams `train_mean_attn.npy` via `mmap_mode='r'` in blocks of 256 rows (peak RAM < 50 MB).
  - Calls `internvl_map_qcts.qcts.js_divergence_layers` + `_l1_normalize_f64` (exact FP64 $\ell_1$-normalization over `1,536` visual tokens + exact natural-log JS divergence).
  - Saves `l_star.npy` `(N,)` int32, `p_star.npy` `(N, 1536)` float32 ($\ell_1$-normalized!), `max_js.npy` `(N,)` float32, and `qcts_stats.json` (full 24-layer histogram, overall + `WITH_COORDS` vs `NO_CAM_TAG`).

- [ ] **Step 1: Write failing tests for chunk merge & exact QCTS calculation in `tests/test_map_predictor.py`**

```python
def test_finalize_24layer_and_qcts_selection(tmp_path):
    import numpy as np
    from internvl_map_predictor.extract import compute_qcts_from_24layer, finalize_24layer_array

    rng = np.random.default_rng(7)
    n, f, layers, visual = 10, 3, 24, 16
    ref = rng.uniform(0.01, 1.0, size=(f, layers, visual)).astype(np.float16)
    trn = ref[np.arange(n) % f].copy()
    trn[:, 17, :] = 0.001
    trn[:, 17, 0] = 5.0

    ref_dir = tmp_path / 'ref_chunks'
    ref_dir.mkdir()
    np.save(ref_dir / 'chunk_000000.npy', ref[:2])
    np.save(ref_dir / 'chunk_000002.npy', ref[2:])
    ref_out = finalize_24layer_array(ref_dir, f, chunk_size=2, out_path=tmp_path / 'ref_mean_attn.npy', visual=visual)

    trn_dir = tmp_path / 'trn_chunks'
    trn_dir.mkdir()
    for s in range(0, n, 4):
        np.save(trn_dir / f'chunk_{s:06d}.npy', trn[s:s + 4])
    trn_out = finalize_24layer_array(trn_dir, n, chunk_size=4, out_path=tmp_path / 'train_mean_attn.npy', visual=visual)

    frame_slots = np.arange(n, dtype=np.int64) % f
    stats = compute_qcts_from_24layer(trn_out, ref_out, frame_slots, out_dir=tmp_path / 'qcts', block_size=4)
    l_star = np.load(tmp_path / 'qcts' / 'l_star.npy')
    p_star = np.load(tmp_path / 'qcts' / 'p_star.npy')

    assert (l_star == 17).all()
    assert p_star.shape == (n, visual)
    assert np.allclose(p_star.sum(axis=-1), 1.0, atol=1e-5)
    assert stats['layer_histogram']['17'] == n
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_map_predictor.py::test_finalize_24layer_and_qcts_selection -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `internvl_map_predictor/extract.py`**

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/test_map_predictor.py::test_finalize_24layer_and_qcts_selection -v`
Expected: PASS.

---

### Task 4: MAP Eq. 3 `AttentionPredictor`, Training Loop & Online Inference (`model.py`)

**Files:**
- Create: `internvl_map_predictor/model.py`
- Test: `tests/test_map_predictor.py`

**Design details:**
- `rotate_half_rope(x, positions, base=1_000_000.0)`: exact InternLM2 rotate-half RoPE in FP32 on `[..., T, d]`.
- `AttentionPredictor(input_dim=2048, hidden_dim=256, proj_dim=128, rope_base=1_000_000.0)`:
  - `self.f_t = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))`
  - `self.f_v = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))`
  - `self.w_q = nn.Linear(hidden_dim, proj_dim, bias=False)`
  - `self.w_k = nn.Linear(hidden_dim, proj_dim, bias=False)`
  - Verified exact parameter count: **`1,246,208` (~`1.25M`)**.
  - `forward(text_embeds, text_pos, text_mask, visual_embeds, visual_pos)` -> `log_p_hat` `[B, N]` FP32 (exact MAP Eq. 3).
- `kl_loss(target_p, log_p_hat)`: exact $D_{\text{KL}}(\mathbf{p}^{l^\star} \| \hat{\mathbf{p}})$ with safe $0 \log 0 = 0$.
- `train_predictor(...)`:
  - FP32 (`tf32=False`), `10` epochs, `AdamW(lr=3e-4, weight_decay=0.01)`, `CosineAnnealingLR(T_max=epochs)`, grad clip `1.0`.
  - Reads frames per batch via `CacheReader` (`mmap_mode='r'`, FP16 -> FP32 on GPU) and `embedding.npy` (tiny subset in RAM) -> peak RAM < 1 GB.
  - Evaluates exact `val KL` every epoch on the frame-disjoint 10% val split, saves `best_predictor.pt` (lowest `val KL`) + `train_history.json`.
- `predict_test_attention(model, test_packed, embedding_table, cache_reader, test_frame_indices, *, batch_size=32, device='cuda:0')`:
  - Runs online predictor on all `16,817` official test questions (NO LLM attention!) -> `(16817, 1536)` FP32 probabilities summing to `1.0`.

- [ ] **Step 1: Write failing tests for parameter count, RoPE relative-position sensitivity, KL convergence, and checkpoint round-trip in `tests/test_map_predictor.py`**

```python
def test_predictor_param_count_and_kl_convergence(tmp_path):
    import torch
    from internvl_map_predictor.model import AttentionPredictor, kl_loss, load_predictor, save_predictor

    torch.manual_seed(0)
    pred_full = AttentionPredictor(input_dim=2048, hidden_dim=256, proj_dim=128)
    assert sum(p.numel() for p in pred_full.parameters()) == 1_246_208

    model = AttentionPredictor(input_dim=16, hidden_dim=16, proj_dim=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    text = torch.randn(4, 5, 16)
    text_pos = torch.arange(20, 25)[None].expand(4, 5)
    text_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 1, 0]], dtype=torch.bool)
    visual = torch.randn(4, 12, 16)
    visual_pos = torch.arange(2, 14)[None].expand(4, 12)
    target = torch.softmax(torch.randn(4, 12) * 3.0, dim=-1)

    init_loss = float(kl_loss(target, model(text, text_pos, text_mask, visual, visual_pos)))
    for _ in range(40):
        opt.zero_grad()
        loss = kl_loss(target, model(text, text_pos, text_mask, visual, visual_pos))
        loss.backward()
        opt.step()
    final_loss = float(kl_loss(target, model(text, text_pos, text_mask, visual, visual_pos)))
    assert final_loss < init_loss * 0.25

    ckpt = tmp_path / 'best_predictor.pt'
    save_predictor(ckpt, model, meta=dict(best_epoch=1, best_val_kl=final_loss))
    loaded, meta = load_predictor(ckpt, device='cpu')
    assert meta['best_epoch'] == 1
    torch.testing.assert_close(
        loaded(text, text_pos, text_mask, visual, visual_pos),
        model(text, text_pos, text_mask, visual, visual_pos),
    )
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_map_predictor.py::test_predictor_param_count_and_kl_convergence -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `internvl_map_predictor/model.py`**

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/test_map_predictor.py::test_predictor_param_count_and_kl_convergence -v`
Expected: PASS.

---

### Task 5: 2-GPU Workers, Controller & `drivevqa_eval` Scoring (`worker.py`, `runtime.py`)

**Files:**
- Create: `internvl_map_predictor/worker.py`
- Create: `internvl_map_predictor/runtime.py`
- Modify: `internvl_map_predictor/__init__.py`
- Test: `tests/test_map_predictor.py`

**Design details:**
- **4 clean resumable public entrypoints in `runtime.py`:**
  1. `prepare_map_predictor_run(output, *, projected_cache_input='', merged_model_input='', base_input='', prepared_input='', router_nll_input='', precomputed_attn_dir='', epochs=10, batch_size=8, run_preflight=True)`:
     - Resolves `all-splits projected cache`, merged LoRA model (`resolve_inputs` with pinned `ADAPTER_REPO` / `ADAPTER_REVISION`), `router/router_nll.json` (`34,138` rows / `3,673` frames), and official `16,817` test rows.
     - Computes leak-free 90/10 frame-chunk stratified split (`split.npy` + `split_report.json`).
     - Tokenizes `train_inputs.jsonl`, `ref_inputs.jsonl`, `test_inputs.jsonl` with exact `question_positions` (`add_question_positions`).
     - Packs `predictor_inputs.npz` + `embedding.npy` + `vocab.npy` (`extract_embedding`).
     - Writes `run.json` + `execution.json`.
  2. `run_extract_and_qcts(output)`:
     - If `precomputed_attn_dir` already provides validated `ref_mean_attn.npy` + `train_mean_attn.npy` (or they already exist under `OUTPUT/attention_24layer/`), reuses them directly!
     - Otherwise spawns 2 GPU subprocesses (`CUDA_VISIBLE_DEVICES=0`, `CUDA_VISIBLE_DEVICES=1`) with live `tqdm` bars for `extract_ref` (`3,673` frames) → `attention_24layer/ref_mean_attn.npy` `(3673, 24, 1536)` FP16, then `extract_train` (`34,138` rows) → `attention_24layer/train_mean_attn.npy` `(34138, 24, 1536)` FP16.
     - Runs CPU FP64 `compute_qcts_from_24layer` → `qcts/l_star.npy`, `qcts/p_star.npy`, `qcts/qcts_stats.json`.
  3. `run_train_and_select(output)`:
     - Runs `worker.py --phase train` in a clean GPU-0 subprocess (10 epochs) → `predictor/best_predictor.pt`, `predictor/train_history.json`.
     - Runs `worker.py --phase predict_and_select` in a clean GPU-0 subprocess → `predictor/test_pred_p_hat.npy` `(16817, 1536)` FP32 + `select_diversity_all` (MAP Eq. 4 GPU Gram-Schmidt) for **`MAP_div153` (`K=153, K0=115`)** and **`MAP_div76` (`K=76, K0=57`)** → `configs/<name>/selection.npy`.
  4. `run_benchmark_and_score(output)`:
     - Spawns 2 GPU subprocesses in parallel (`GPU 0 = MAP_div153`, `GPU 1 = MAP_div76`) with `numerical_preflight`, `execute_config`, and live `tqdm`.
     - Calls `build_report(output)`: merges batches into `configs/<name>/predictions.jsonl` (`16,817` rows sorted by `eval_id`), scores strictly via **`drivevqa_eval.score.score_rows`**, writes `summary.csv` + `report.json`, and packs `map_predictor_results.zip` (keeping `attention_24layer/*.npy` separate so the ZIP stays light!).

- [ ] **Step 1: Write failing report + `drivevqa_eval` test in `tests/test_map_predictor.py`**

```python
def test_build_report_uses_drivevqa_eval_and_bundles_zip(tmp_path):
    import zipfile
    from internvl_benchmark.store import atomic_json, atomic_jsonl
    from internvl_map_predictor.runtime import build_report

    root = tmp_path / 'run'
    for cname, k, k0 in (('MAP_div153', 153, 115), ('MAP_div76', 76, 57)):
        bdir = root / 'configs' / cname / 'batches'
        bdir.mkdir(parents=True)
        rows = [
            dict(eval_id=i, sample_id=f's{i}', question='Is it moving?', reference='Yes.', prediction='Yes.')
            for i in range(4)
        ]
        atomic_jsonl(bdir / 'batch_000000.jsonl', rows)
        atomic_json(bdir / 'batch_000000.timing.json', dict(elapsed_s=1.25))
    atomic_json(root / 'run.json', dict(
        schema='internvl-map-predictor-v1',
        count=4,
        batch_size=4,
        eval_specs=[dict(name='MAP_div153', k=153, k0=115, gpu=0), dict(name='MAP_div76', k=76, k0=57, gpu=1)],
    ))

    def fake_score(rows):
        return dict(
            metrics={'BLEU-1': 0.7, 'BLEU-2': 0.6, 'BLEU-3': 0.55, 'BLEU-4': 0.5, 'METEOR': 0.37, 'ROUGE-L': 0.77, 'CIDEr': 3.5},
            metrics_display={'BLEU-1': 0.7, 'BLEU-4': 0.5, 'METEOR': 0.37, 'ROUGE-L': 0.77, 'CIDEr': 0.35},
            acc={'overall': {'acc': 0.85, 'correct': 3, 'count': 4}, 'yes_no': {'acc': 0.86}, 'labels': {'acc': 0.83}},
        )

    rep = build_report(root, score_fn=fake_score)
    assert len(rep['summary']) == 2
    assert rep['summary'][0]['acc_overall'] == 0.85
    zpath = root / 'map_predictor_results.zip'
    assert zpath.is_file()
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
    assert {'summary.csv', 'report.json', 'configs/MAP_div153/predictions.jsonl', 'configs/MAP_div76/predictions.jsonl'} <= names
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_map_predictor.py::test_build_report_uses_drivevqa_eval_and_bundles_zip -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `worker.py`, `runtime.py`, and `__init__.py`**

- [ ] **Step 4: Run tests + scorer guard check**

Run: `pytest tests/test_map_predictor.py tests/test_scorer_guard.py -v`
Expected: ALL PASS.

---

### Task 6: Kaggle T4 × 2 Notebook (`notebooks/kaggle_internvl_map_predictor.ipynb`) & Final Verification

**Files:**
- Create: `notebooks/kaggle_internvl_map_predictor.ipynb`

**6-Cell Structure:**
1. **Cell 1:** Pull `internvl2-5-2b-benchmark`, install deps keeping Kaggle CUDA Torch/torchvision, ensure `java` for `PTBTokenizer` / `METEOR`.
2. **Cell 2:** Configuration (`OUTPUT`, `PROJECTED_CACHE_INPUT`, `MERGED_MODEL_INPUT`, `BASE_INPUT`, `PREPARED_INPUT`, `PRECOMPUTED_ATTN_DIR=''`, `EPOCHS=10`, `BATCH_SIZE=8`, `RUN_PREFLIGHT=True`, `HF_TOKEN`).
3. **Cell 3:** `prepare_map_predictor_run(...)` + print 90/10 frame-disjoint stratified `split_report.json` (verifying 0 frame overlap & per-question balance).
4. **Cell 4:** `run_extract_and_qcts(OUTPUT)` — 2-GPU resumable extraction saving full 24-layer `ref_mean_attn.npy` & `train_mean_attn.npy` + CPU QCTS + prints 24-layer histogram.
5. **Cell 5:** `run_train_and_select(OUTPUT)` — trains `AttentionPredictor` (`2048→256→256→128`, 10 epochs) + prints train/val KL curve + online test prediction + MAP Eq. 4 Diversity (`MAP_div153`, `MAP_div76`).
6. **Cell 6:** `run_benchmark_and_score(OUTPUT)` — 2-GPU parallel benchmark (`GPU 0 = MAP_div153`, `GPU 1 = MAP_div76`), scores with **`drivevqa_eval`**, prints summary table, and shows paths to `map_predictor_results.zip` + saved 24-layer `.npy` files.

- [ ] **Step 1: Create `notebooks/kaggle_internvl_map_predictor.ipynb`**

- [ ] **Step 2: Run full verification suite**

Run:
1. `python -m py_compile internvl_map_predictor/*.py`
2. JSON + AST check on all 6 code cells of `notebooks/kaggle_internvl_map_predictor.ipynb`
3. `pytest tests/test_map_predictor.py tests/test_scorer_guard.py -v`
4. `git status --short` (verify zero edits to existing/legacy files)

Expected: ALL PASS, exit code 0.
