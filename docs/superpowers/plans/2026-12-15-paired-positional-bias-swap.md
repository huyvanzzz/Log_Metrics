# Paired Positional-Bias Swap (`L17_no_bias` vs `L16_plus_bias`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an isolated, reproducible Kaggle T4 × 2 causal-intervention benchmark (`internvl_bias_swap/`) that tests necessity and sufficiency of InternViT's 102 positional-bias / global-register positions (`(0, 15)` and `row == 15` across all 6 cameras) by pairing `L17_no_bias` (GPU 0) and `L16_plus_bias` (GPU 1) on all `16,817` DriveLM test samples at `Top-64` before block 0.

**Architecture:** Reuses read-only exports, cache validation, merged LoRA loading, `numerical_preflight`, 4-argument `generate_batch`, and COCO `score_rows` from existing packages without modifying any existing file. A pure-NumPy selection module (`internvl_bias_swap/selection.py`) deterministically builds the paired `(16817, 64)` `uint16` selections and offline swap statistics from the existing `last`-query attention export (`attention.npy`). Two isolated GPU worker subprocesses (`worker.py`) run `numerical_preflight` and resume-safe atomic batch generation in parallel under a 3-bar `tqdm` controller (`runtime.py`) that scores COCO metrics and bundles `bias_swap_results.zip`.

**Architecture Diagram:**

```mermaid
graph TD
    subgraph "Read-Only Inputs & Core Modules"
        EXP["attention.npy (16817, 24, 1536)"]
        CACHE["projected.npy (189, 6, 256, 2048)"]
        MODEL["Merged LoRA FP16 (load_merged)"]
        PRE["internvl_topk_benchmark.preflight.numerical_preflight"]
        GEN["internvl_topk_benchmark.generation.generate_batch"]
        SCORE["internvl_benchmark.scoring.score_rows"]
    end

    subgraph "New Isolated Package: internvl_bias_swap/"
        SEL["selection.py: build_bias_mask + compute_paired_swap_selections"]
        RUN["runtime.py: prepare_run + 3-bar tqdm + build_report"]
        W0["worker.py (GPU 0): L17_no_bias"]
        W1["worker.py (GPU 1): L16_plus_bias"]
    end

    EXP --> SEL
    SEL -->|"L17_no_bias/selection.npy + swap_stats.json"| RUN
    SEL -->|"L16_plus_bias/selection.npy"| RUN
    CACHE --> RUN
    MODEL --> W0
    MODEL --> W1
    RUN --> W0
    RUN --> W1
    PRE --> W0
    PRE --> W1
    GEN --> W0
    GEN --> W1
    W0 -->|"atomic batch JSONLs"| RUN
    W1 -->|"atomic batch JSONLs"| RUN
    SCORE --> RUN
    RUN -->|"bias_swap_summary.csv/json + bias_swap_results.zip"| OUT["Kaggle Output"]
```

**Tech Stack:** Python 3.10+, NumPy (pure CPU selection & tests), PyTorch FP16 + Transformers `4.46.3` / Tokenizers `0.20.4` (lazy-imported in GPU workers), `tqdm.auto`, `pycocoevalcap==1.2` + OpenJDK 17 (METEOR), `pytest`.

---

## Locked-In Specification & Strict Constraints

> [!IMPORTANT]
> **Zero edits to existing packages/files:** Do NOT modify `internvl_benchmark/`, `internvl_lora/`, `internvl_analysis/`, `internvl_topk_benchmark/`, `internvl_sum24/`, `internvl_router/`, `internvl_head_analysis/`, `internvl_head_topk/`, `internvl_sum24_last_topk/`, `json/`, or `router/`. Only read-only imports are allowed.

### Exact Paired Swap Rules (Per Sample $i \in \{0, \dots, 16816\}$, $K = 64$)
1. **Positional-bias mask $B$:** For each of the 6 cameras (`16×16` row-major), mark `(0, 15)` (`idx % 256 == 15`) and the entire bottom row `row == 15` (`idx % 256 ∈ 240..255`). Total: `17 × 6 = 102` positions (`1,434` non-bias positions).
2. **`L17_no_bias` (GPU 0):**
   - Sort `L17` scores descending with `np.argsort(-s17, axis=1, kind='stable')`.
   - Record $R_i = \text{Top64}_{L17}(i) \cap B$ (preserving `L17` descending score order) and $m_{17} = |R_i|$.
   - Drop all tokens in $B$ from `L17`'s full ranking and take the first `64` non-bias tokens (skipping rank 65, 66, ... if they are also in $B$). Sort the 64 indices ascending (`uint16`) to preserve original RoPE positions.
3. **`L16_plus_bias` (GPU 1):**
   - Sort `L16` scores descending with `np.argsort(-s16, axis=1, kind='stable')`.
   - Let $S_{16}(i) = \text{Top64}_{L16}(i)$ and $b_{16} = |S_{16}(i) \cap B|$.
   - **Stop rule:** If $b_{16} \ge m_{17}$, keep $S_{16}(i)$ unchanged (sorted ascending).
   - **Inject rule:** If $b_{16} < m_{17}$, let $d_i = m_{17} - b_{16}$.
     - Candidate pool: $R_i \setminus S_{16}(i)$ ordered by **`L17` score descending**. (Mathematically guaranteed $|R_i \setminus S_{16}(i)| \ge m_{17} - b_{16} = d_i$ because $R_i \cap S_{16}(i) \subseteq B \cap S_{16}(i)$.)
     - Take the top $d_i$ highest-scoring candidates from $R_i \setminus S_{16}(i)$.
     - Replace the bottom $d_i$ lowest-scoring **non-bias** tokens in $S_{16}(i)$ (keeping all $b_{16}$ existing bias tokens in $S_{16}(i)$ untouched).
     - Final selection has exact `m_17` bias tokens and `64` unique tokens, sorted ascending (`uint16`).
4. **Numerical Preflight:** Enabled (`internvl_topk_benchmark.preflight.numerical_preflight`) on both GPUs before generation (~1–2 min).
5. **Generation & Scoring Contract:**
   - `internvl_topk_benchmark.generation.generate_batch(model, tokenizer, batch, projected)` (exact 4-arg contract; each row in `batch` carries `selection`).
   - `internvl_benchmark.scoring.score_rows(preds, count)` returns a nested dict `{'metrics': {'BLEU-1': ..., 'CIDEr': ...}, 'diagnostics': ..., 'scoring_identity': ...}` — unpack `scores['metrics']`.

---

## File Structure

| File | Responsibility |
|---|---|
| `internvl_bias_swap/requirements.txt` | Isolated dependencies (`-r ../internvl_analysis/requirements.txt` + `pycocoevalcap==1.2`). |
| `internvl_bias_swap/__init__.py` | Public API exports (`build_bias_mask`, `compute_paired_swap_selections`, `prepare_run`, `run_benchmark`). |
| `internvl_bias_swap/selection.py` | Pure-NumPy `build_bias_mask()` and `compute_paired_swap_selections()` + swap diagnostics. |
| `internvl_bias_swap/worker.py` | Single-GPU subprocess worker: loads merged LoRA, runs `numerical_preflight`, executes atomic resume-safe `generate_batch` loop with heartbeat. |
| `internvl_bias_swap/runtime.py` | Controller: `prepare_run()` (validates export/cache/model, saves selections & `swap_stats.json`), `run_benchmark()` (2-GPU launch + 3 live `tqdm` bars from second 0), `build_report()` (COCO scoring + CSV/JSON + `bias_swap_results.zip`). |
| `notebooks/kaggle_internvl_bias_swap_benchmark.ipynb` | 5-cell Kaggle T4 × 2 notebook (Git sync + CUDA-safe pip + Java, Config, Prepare & print `swap_stats`, Run 2-GPU benchmark, Display metrics table + ZIP links). |
| `tests/test_bias_swap.py` | Pure-CPU unit tests (mask geometry, exact swap logic & edge cases, mock end-to-end pipeline with nested `score_rows` + ZIP, notebook AST validation). |

---

### Task 1: Package Dependencies & Pure-NumPy Paired Selection Logic (`selection.py`)

**Files:**
- Create: `internvl_bias_swap/requirements.txt`
- Create: `internvl_bias_swap/__init__.py`
- Create: `internvl_bias_swap/selection.py`
- Test: `tests/test_bias_swap.py`

- [ ] **Step 1: Write the failing CPU tests for `build_bias_mask` and `compute_paired_swap_selections`**

Create `tests/test_bias_swap.py`:

```python
"""CPU unit tests for isolated paired positional-bias swap (L17_no_bias vs L16_plus_bias)."""
import ast
import json
from pathlib import Path
import zipfile

import numpy as np

from internvl_bias_swap.selection import build_bias_mask, compute_paired_swap_selections


def test_bias_mask_has_exact_102_positions_0_15_and_bottom_row():
    mask = build_bias_mask()
    assert mask.shape == (1536,)
    assert mask.dtype == bool
    assert int(mask.sum()) == 102
    for cam in range(6):
        base = cam * 256
        assert mask[base + 15]  # (0, 15)
        assert not mask[base + 0]  # (0, 0) is NOT in B
        assert mask[base + 240:base + 256].all()  # full row 15
        assert int(mask[base:base + 256].sum()) == 17


def test_paired_swap_skips_rank_65_66_bias_and_injects_top_l17_bias_into_l16():
    k = 8
    mask = build_bias_mask()
    s16 = np.full((2, 1536), 1e-4, dtype=np.float32)
    s17 = np.full((2, 1536), 1e-4, dtype=np.float32)

    # Row 0: L17 Top-8 has 3 bias tokens: 15 (0.9), 255 (0.8), 240 (0.7) + 5 non-bias: 1..5
    # Rank 9 and 10 of L17 are ALSO bias tokens (241=0.55, 242=0.54), followed by non-bias 10, 11, 12
    s17[0, [15, 255, 240]] = [0.9, 0.8, 0.7]
    s17[0, [1, 2, 3, 4, 5]] = [0.65, 0.64, 0.63, 0.62, 0.61]
    s17[0, [241, 242]] = [0.55, 0.54]
    s17[0, [10, 11, 12]] = [0.50, 0.49, 0.48]

    # Row 0: L16 Top-8 has 1 bias token (255=0.85) + 7 non-bias (20..26, where 25, 26 are lowest)
    # Since b_16=1 < m_17=3, d=2: must inject top-2 from R_0 \ S_16 = [15 (0.9), 240 (0.7)],
    # dropping bottom-2 non-bias of L16 (25, 26) and keeping existing bias 255!
    s16[0, 255] = 0.85
    s16[0, [20, 21, 22, 23, 24, 25, 26]] = [0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]

    # Row 1: L16 already has b_16=2 >= m_17=1 -> L16 must remain UNCHANGED
    s17[1, 15] = 0.9
    s17[1, [1, 2, 3, 4, 5, 6, 7, 8]] = [0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    s16[1, [15, 255]] = [0.9, 0.8]
    s16[1, [30, 31, 32, 33, 34, 35]] = [0.7, 0.6, 0.5, 0.4, 0.3, 0.2]

    sel17_no, sel16_plus, stats = compute_paired_swap_selections(s16, s17, k=k, bias_mask=mask)

    # Row 0 L17_no_bias: 0 bias tokens, skipped 241 & 242, picked 1..5 and 10..12
    assert sel17_no[0].tolist() == [1, 2, 3, 4, 5, 10, 11, 12]
    assert not mask[sel17_no[0]].any()

    # Row 0 L16_plus_bias: kept 20..24 and 255, dropped 25 & 26, added 15 & 240 (sorted ascending)
    assert sel16_plus[0].tolist() == [15, 20, 21, 22, 23, 24, 240, 255]
    assert int(mask[sel16_plus[0]].sum()) == 3

    # Row 1 L16_plus_bias: unchanged because b_16=2 >= m_17=1
    assert sel16_plus[1].tolist() == [15, 30, 31, 32, 33, 34, 35, 255]
    assert stats['pct_l16_already_ge_l17'] == 50.0
    assert stats['mean_bias_injected_into_l16'] == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_bias_swap.py -v`
Expected: `ModuleNotFoundError: No module named 'internvl_bias_swap'`

- [ ] **Step 3: Create `requirements.txt`, `__init__.py`, and `selection.py`**

Create `internvl_bias_swap/requirements.txt`:

```text
# Keep Kaggle CUDA Torch/torchvision. Isolated dependencies for internvl_bias_swap.
-r ../internvl_analysis/requirements.txt
pycocoevalcap==1.2
```

Create `internvl_bias_swap/__init__.py`:

```python
"""Isolated paired causal intervention: L17_no_bias vs L16_plus_bias (Top-64, before block 0)."""
from .selection import build_bias_mask, compute_paired_swap_selections

__all__ = ['build_bias_mask', 'compute_paired_swap_selections']
```

Create `internvl_bias_swap/selection.py`:

```python
"""Exact paired positional-bias swap between Layer 17 (remove bias) and Layer 16 (inject bias)."""
from __future__ import annotations

import numpy as np

GRID = 16
TOKENS_PER_CAM = GRID * GRID  # 256
CAMERAS = 6
VISUAL = CAMERAS * TOKENS_PER_CAM  # 1536
CONFIG_NAMES = ('L17_no_bias', 'L16_plus_bias')


def build_bias_mask() -> np.ndarray:
    """Boolean mask (1536,): True at (0, 15) and full bottom row (row == 15) for all 6 cameras (102 total)."""
    cam = np.zeros((GRID, GRID), dtype=bool)
    cam[0, 15] = True
    cam[15, :] = True
    return np.tile(cam.reshape(-1), CAMERAS)


def compute_paired_swap_selections(
    scores_l16: np.ndarray,
    scores_l17: np.ndarray,
    *,
    k: int = 64,
    bias_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute paired Top-K selections sorted ascending for original RoPE positions."""
    s16 = np.asarray(scores_l16, dtype=np.float32)
    s17 = np.asarray(scores_l17, dtype=np.float32)
    if s16.ndim != 2 or s16.shape != s17.shape or s16.shape[1] != VISUAL:
        raise ValueError(f'Expected matching (N, {VISUAL}) arrays, got {s16.shape} and {s17.shape}')
    if not np.isfinite(s16).all() or not np.isfinite(s17).all():
        raise ValueError('Non-finite attention scores')

    bmask = build_bias_mask() if bias_mask is None else np.asarray(bias_mask, dtype=bool)
    if bmask.shape != (VISUAL,):
        raise ValueError(f'bias_mask must have shape ({VISUAL},)')
    n_non_bias = int((~bmask).sum())
    if not (1 <= k <= n_non_bias):
        raise ValueError(f'k={k} out of valid range [1, {n_non_bias}]')

    n = s16.shape[0]
    out_l17 = np.empty((n, k), dtype=np.uint16)
    out_l16 = np.empty((n, k), dtype=np.uint16)

    m17_counts = np.zeros(n, dtype=np.int32)
    b16_counts = np.zeros(n, dtype=np.int32)
    added_counts = np.zeros(n, dtype=np.int32)

    order17 = np.argsort(-s17, axis=1, kind='stable')
    order16 = np.argsort(-s16, axis=1, kind='stable')

    for i in range(n):
        ord17 = order17[i]
        ord16 = order16[i]

        top17 = ord17[:k]
        r_i = top17[bmask[top17]]  # L17 bias tokens in descending L17 score order
        m17 = int(len(r_i))
        m17_counts[i] = m17

        # L17_no_bias: skip all bias tokens (including ranks 65, 66, ...) until k non-bias tokens filled
        non_bias_17 = ord17[~bmask[ord17]][:k]
        out_l17[i] = np.sort(non_bias_17).astype(np.uint16)

        # L16_plus_bias
        top16 = ord16[:k]
        is_bias_16 = bmask[top16]
        b16 = int(is_bias_16.sum())
        b16_counts[i] = b16

        if b16 >= m17:
            out_l16[i] = np.sort(top16).astype(np.uint16)
            continue

        d = m17 - b16
        top16_set = set(top16.tolist())
        candidates = [int(tok) for tok in r_i.tolist() if int(tok) not in top16_set]
        if len(candidates) < d:
            raise RuntimeError(f'Unexpected candidate shortage at row {i}: {len(candidates)} < {d}')
        to_add = candidates[:d]
        added_counts[i] = d

        keep_bias_16 = top16[is_bias_16].tolist()
        non_bias_16 = top16[~is_bias_16].tolist()
        if len(non_bias_16) < d:
            raise RuntimeError(f'Not enough non-bias tokens in L16 Top-K at row {i}')
        keep_non_bias_16 = non_bias_16[:-d]

        merged = keep_bias_16 + keep_non_bias_16 + to_add
        if len(merged) != k or len(set(merged)) != k:
            raise RuntimeError(f'Invalid merged selection at row {i}')
        out_l16[i] = np.sort(np.asarray(merged, dtype=np.uint16))

    stats = {
        'count': int(n),
        'k': int(k),
        'bias_positions_total': int(bmask.sum()),
        'bias_positions_per_cam': int(bmask.sum() // CAMERAS),
        'mean_l17_bias_removed': round(float(m17_counts.mean()), 3),
        'mean_l16_bias_original': round(float(b16_counts.mean()), 3),
        'mean_bias_injected_into_l16': round(float(added_counts.mean()), 3),
        'pct_l17_modified': round(float((m17_counts > 0).mean() * 100.0), 2),
        'pct_l16_modified': round(float((added_counts > 0).mean() * 100.0), 2),
        'pct_l16_already_ge_l17': round(float((b16_counts >= m17_counts).mean() * 100.0), 2),
    }
    return out_l17, out_l16, stats
```

- [ ] **Step 4: Run tests to verify Task 1 passes**

Run: `pytest tests/test_bias_swap.py -v`
Expected: `2 passed`

---

### Task 2: Single-GPU Worker with `numerical_preflight` & Resume-Safe Batch Generation (`worker.py`)

**Files:**
- Create: `internvl_bias_swap/worker.py`
- Modify: `tests/test_bias_swap.py` (add `execute_config` & resume test)

- [ ] **Step 1: Add failing test for `execute_config` (exact 4-arg `generate_batch` contract + batch resume)**

Append to `tests/test_bias_swap.py`:

```python
def test_execute_config_uses_4arg_generate_batch_and_resumes_atomically(tmp_path):
    from internvl_bias_swap.worker import execute_config

    count, bsz, k = 10, 4, 8
    rows = [
        {'eval_id': i, 'sample_id': f'test-{i}', 'feature_index': 0, 'question': f'Q{i}', 'answer': f'A{i}'}
        for i in range(count)
    ]
    sel = np.tile(np.arange(k, dtype=np.uint16), (count, 1))
    reader = [np.zeros((6, 256, 2048), dtype=np.float16)]
    calls = []

    def fake_gen(model, tokenizer, batch, projected):
        calls.append(len(batch))
        return [
            {'prediction': f"p-{r['eval_id']}-k{len(r['selection'])}", 'generated_ids': [1], 'generated_length': 1, 'stop_reason': 'eos'}
            for r in batch
        ]

    done1 = execute_config(tmp_path, config_name='L17_no_bias', batch_size=bsz, k=k, rows=rows, selection=sel,
                           model=None, tokenizer=None, reader=reader, attempt='a1', rank=0, generate_fn=fake_gen)
    assert done1 == count
    assert calls == [4, 4, 2]

    # Resume must skip all committed batches (0 new generate_fn calls)
    done2 = execute_config(tmp_path, config_name='L17_no_bias', batch_size=bsz, k=k, rows=rows, selection=sel,
                           model=None, tokenizer=None, reader=reader, attempt='a2', rank=0, generate_fn=fake_gen)
    assert done2 == count
    assert calls == [4, 4, 2]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_bias_swap.py::test_execute_config_uses_4arg_generate_batch_and_resumes_atomically -v`
Expected: `ModuleNotFoundError: No module named 'internvl_bias_swap.worker'`

- [ ] **Step 3: Implement `internvl_bias_swap/worker.py`**

Create `internvl_bias_swap/worker.py` (with lazy `torch` imports, `numerical_preflight` enabled on CUDA before barrier, 4-arg `generate_batch`, atomic batch JSONLs + timing JSON, and 10s heartbeat):

```python
"""2-GPU parallel worker: GPU 0 runs L17_no_bias, GPU 1 runs L16_plus_bias (with numerical_preflight)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import threading
import time

import numpy as np

from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl


def _batch_file(batches_dir: Path, start: int) -> Path:
    return batches_dir / f'batch_{int(start):06d}.jsonl'


def _timing_file(batches_dir: Path, start: int) -> Path:
    return batches_dir / f'batch_{int(start):06d}.timing.json'


def execute_config(
    root,
    *,
    config_name: str,
    batch_size: int,
    k: int,
    rows: list[dict],
    selection: np.ndarray,
    model,
    tokenizer,
    reader,
    attempt: str,
    rank: int = 0,
    generate_fn=None,
    progress=lambda **kw: None,
) -> int:
    if generate_fn is None:
        from internvl_topk_benchmark.generation import generate_batch as generate_fn

    root = Path(root)
    batches_dir = root / 'configs' / config_name / 'batches'
    batches_dir.mkdir(parents=True, exist_ok=True)

    torch = None
    device = None
    if model is not None:
        import torch
        device = next(model.parameters()).device
    on_cuda = device is not None and device.type == 'cuda'

    def sync():
        if on_cuda:
            torch.cuda.synchronize(device)

    processed = 0
    for start in range(0, len(rows), batch_size):
        bfile = _batch_file(batches_dir, start)
        tfile = _timing_file(batches_dir, start)
        if bfile.exists() and tfile.exists():
            old = read_jsonl(bfile)
            processed += len(old)
            progress(stage='generation', config=config_name, processed=processed)
            continue

        batch_rows = rows[start:start + batch_size]
        batch = [dict(r, selection=selection[start + i].tolist()) for i, r in enumerate(batch_rows)]
        projected = [reader[r['feature_index']] for r in batch]

        sync()
        t0 = time.monotonic()
        generated = generate_fn(model, tokenizer, batch, projected)
        sync()
        elapsed = time.monotonic() - t0

        if len(generated) != len(batch):
            raise ValueError('generate_fn returned unexpected batch length')
        records = [
            dict(
                value,
                sample_id=r.get('sample_id', f"eval-{r['eval_id']}"),
                eval_id=r['eval_id'],
                question=r.get('question', ''),
                reference=r.get('answer', r.get('reference', '')),
            )
            for r, value in zip(batch, generated)
        ]
        atomic_jsonl(bfile, records)
        atomic_json(
            tfile,
            dict(start=int(start), count=len(records), elapsed_s=float(elapsed), rank=int(rank), attempt=str(attempt), k=int(k)),
        )
        processed += len(records)
        progress(stage='generation', config=config_name, processed=processed)

    return processed


def run_worker(root_dir: str, rank: int, config_name: str, attempt: str):
    root = Path(root_dir).resolve()
    status_path = root / f'status_rank{rank}.json'
    lock = threading.Lock()
    current = dict(
        state='starting',
        stage='loading_model',
        config=config_name,
        rank=int(rank),
        attempt=str(attempt),
        pid=os.getpid(),
        processed=0,
        heartbeat=time.time(),
    )

    def write_status(**updates):
        with lock:
            current.update(updates)
            current['heartbeat'] = time.time()
            atomic_json(status_path, dict(current))

    stop_event = threading.Event()

    def hb():
        while not stop_event.wait(10):
            write_status()

    hb_thread = threading.Thread(target=hb, daemon=True)
    hb_thread.start()

    try:
        import torch
        from transformers import AutoTokenizer
        from internvl_analysis.checkpoint import load_merged
        from internvl_benchmark.cache import CacheReader
        from internvl_topk_benchmark.preflight import numerical_preflight

        write_status(stage='loading_model')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for GPU worker')
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        run = read_json(root / 'run.json')
        execution = read_json(root / 'execution.json')
        k = int(run['k'])
        batch_size = int(run['batch_size'])

        model = load_merged(execution['model_dir'], 'cuda:0')
        model.eval().requires_grad_(False)
        if hasattr(model, 'gradient_checkpointing_disable'):
            model.gradient_checkpointing_disable()
        tokenizer = AutoTokenizer.from_pretrained(
            execution['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True
        )
        reader = CacheReader(execution['cache_receipt'])
        rows = read_jsonl(root / 'inputs.jsonl')
        selection = np.load(root / 'configs' / config_name / 'selection.npy', mmap_mode='r')
        if selection.shape != (len(rows), k):
            raise ValueError(f'Selection shape mismatch: {selection.shape} vs ({len(rows)}, {k})')

        if run.get('run_preflight', True):
            write_status(stage='preflight')
            pf_report = numerical_preflight(
                model, tokenizer, rows, reader, selection, batch_size,
                progress=lambda detail: write_status(stage=f'preflight:{detail}'),
            )
            atomic_json(root / f'preflight_rank{rank}_{config_name}.json', pf_report)

        write_status(state='ready', stage='waiting_go')
        go_file = root / 'go.json'
        while not go_file.exists():
            time.sleep(0.5)

        write_status(state='running', stage='generation')
        execute_config(
            root,
            config_name=config_name,
            batch_size=batch_size,
            k=k,
            rows=rows,
            selection=selection,
            model=model,
            tokenizer=tokenizer,
            reader=reader,
            attempt=attempt,
            rank=rank,
            progress=lambda **kw: write_status(state='running', **kw),
        )
        write_status(state='done', stage='done')
    except BaseException as exc:
        write_status(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stop_event.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.root, args.rank, args.config, args.attempt)


if __name__ == '__main__':
    main()
```

- [ ] **Step 4: Run tests to verify Task 2 passes**

Run: `pytest tests/test_bias_swap.py -v`
Expected: `3 passed`

---

### Task 3: 2-GPU Controller, 3-Bar `tqdm`, COCO Scoring & ZIP Report (`runtime.py`)

**Files:**
- Create: `internvl_bias_swap/runtime.py`
- Modify: `internvl_bias_swap/__init__.py` (re-export `prepare_run`, `run_benchmark`)
- Modify: `tests/test_bias_swap.py` (add end-to-end `build_report` test with nested `score_rows` + ZIP check)

- [ ] **Step 1: Add failing test for `build_report` with real nested `score_rows` structure**

Append to `tests/test_bias_swap.py`:

```python
def test_build_report_unpacks_nested_score_rows_and_writes_zip(tmp_path):
    from internvl_benchmark.store import atomic_json
    from internvl_bias_swap.runtime import build_report
    from internvl_bias_swap.worker import execute_config

    count, bsz, k = 8, 4, 8
    rows = [
        {'eval_id': i, 'sample_id': f'test-{i}', 'feature_index': 0, 'question': f'Q{i}', 'answer': f'A{i}'}
        for i in range(count)
    ]
    sel = np.tile(np.arange(k, dtype=np.uint16), (count, 1))
    reader = [np.zeros((6, 256, 2048), dtype=np.float16)]
    atomic_json(tmp_path / 'run.json', {'schema': 'internvl-bias-swap-v1', 'configs': ['L17_no_bias', 'L16_plus_bias'], 'k': k, 'batch_size': bsz, 'count': count})
    atomic_json(tmp_path / 'swap_stats.json', {'mean_l17_bias_removed': 12.5})

    def fake_gen(model, tokenizer, batch, projected):
        return [{'prediction': f"p-{r['eval_id']}", 'generated_ids': [1], 'generated_length': 1, 'stop_reason': 'eos'} for r in batch]

    for cname in ('L17_no_bias', 'L16_plus_bias'):
        execute_config(tmp_path, config_name=cname, batch_size=bsz, k=k, rows=rows, selection=sel,
                       model=None, tokenizer=None, reader=reader, attempt='a1', generate_fn=fake_gen)

    def fake_score(preds, expected_count):
        assert len(preds) == expected_count
        return {
            'metrics': {'BLEU-1': 0.62, 'BLEU-2': 0.56, 'BLEU-3': 0.52, 'BLEU-4': 0.49, 'METEOR': 0.35, 'ROUGE-L': 0.74, 'CIDEr': 3.38},
            'diagnostics': {'prediction_count': expected_count},
        }

    rep = build_report(tmp_path, score_fn=fake_score)
    assert len(rep['summary']['results']) == 2
    assert all(r['CIDEr'] == 3.38 and r['BLEU-4'] == 0.49 for r in rep['summary']['results'])
    zp = Path(rep['zip_path'])
    assert zp.is_file()
    with zipfile.ZipFile(zp, 'r') as zf:
        names = set(zf.namelist())
        assert 'bias_swap_summary.json' in names
        assert 'bias_swap_summary.csv' in names
        assert 'swap_stats.json' in names
        assert 'configs/L17_no_bias/predictions.jsonl' in names
        assert 'configs/L16_plus_bias/predictions.jsonl' in names
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_bias_swap.py::test_build_report_unpacks_nested_score_rows_and_writes_zip -v`
Expected: `ModuleNotFoundError: No module named 'internvl_bias_swap.runtime'`

- [ ] **Step 3: Implement `internvl_bias_swap/runtime.py` and update `__init__.py`**

Create `internvl_bias_swap/runtime.py`:

```python
"""Controller for 2-GPU paired causal intervention: GPU0=L17_no_bias, GPU1=L16_plus_bias."""
from __future__ import annotations

import csv
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import zipfile

import numpy as np

from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl
from .selection import CONFIG_NAMES, compute_paired_swap_selections

_PROCESSES = {}


def _config_complete(root: Path, config_name: str, count: int, batch_size: int) -> bool:
    batches_dir = root / 'configs' / config_name / 'batches'
    for s in range(0, count, batch_size):
        if not (batches_dir / f'batch_{s:06d}.jsonl').exists() or not (batches_dir / f'batch_{s:06d}.timing.json').exists():
            return False
    return True


def prepare_run(
    output,
    *,
    attention_input: str = '',
    projected_cache_input: str = '',
    merged_model_input: str = '',
    base_input: str = '',
    prepared_input: str = '',
    top_k: int = 64,
    batch_size: int = 8,
    run_preflight: bool = True,
) -> dict:
    """Validate export/cache/model once, build paired selections, save swap_stats.json."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'run.json').exists() and (root / 'execution.json').exists() and (root / 'swap_stats.json').exists():
        run = read_json(root / 'run.json')
        if int(run['k']) == int(top_k) and int(run['batch_size']) == int(batch_size):
            return read_json(root / 'swap_stats.json')

    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.runtime import find_cache
    from internvl_topk_benchmark.data import align_rows, find_export, open_export
    from internvl_topk_benchmark.runtime import _model_for_export

    reader = open_export(find_export(attention_input))
    measurement = reader.metadata['measurement']
    cache = validate_analysis_cache(find_cache(projected_cache_input), model_identity=measurement['model']['base'])
    if cache_identity(cache) != measurement['cache']:
        raise ValueError('Cache identity differs from prompt attention export')

    artifact, artifacts = _model_for_export(reader, root, merged_model_input, base_input, prepared_input)
    rows = prepare_test_inputs(artifacts, cache)
    align_rows(rows, reader.samples)

    scores_l16 = np.asarray(reader.array[:, 16, :], dtype=np.float32)
    scores_l17 = np.asarray(reader.array[:, 17, :], dtype=np.float32)
    sel_l17_no_bias, sel_l16_plus_bias, swap_stats = compute_paired_swap_selections(
        scores_l16, scores_l17, k=int(top_k)
    )

    for cname, sel in (('L17_no_bias', sel_l17_no_bias), ('L16_plus_bias', sel_l16_plus_bias)):
        cdir = root / 'configs' / cname
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / 'selection.npy', sel)

    atomic_jsonl(root / 'inputs.jsonl', rows)
    atomic_json(root / 'execution.json', dict(model_dir=artifact['path'], cache_receipt=cache))
    atomic_json(
        root / 'run.json',
        dict(
            schema='internvl-bias-swap-v1',
            configs=list(CONFIG_NAMES),
            k=int(top_k),
            batch_size=int(batch_size),
            count=len(rows),
            run_preflight=bool(run_preflight),
        ),
    )
    atomic_json(root / 'swap_stats.json', swap_stats)
    return swap_stats


def _launch_two_gpu_workers(root: Path, pending_configs: list[str], count: int, attempt: str):
    from tqdm.auto import tqdm

    go_file = root / 'go.json'
    go_file.unlink(missing_ok=True)
    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}
    for rank, cname in enumerate(pending_configs):
        sp = root / f'status_rank{rank}.json'
        sp.unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
        env['PYTHONPATH'] = os.pathsep.join([source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
        log_path = root / f'worker_rank{rank}_{cname}.log'
        handle = log_path.open('a', encoding='utf-8')
        proc = subprocess.Popen(
            [
                sys.executable, '-m', 'internvl_bias_swap.worker',
                '--root', str(root), '--rank', str(rank), '--config', cname, '--attempt', attempt,
            ],
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        procs[rank] = (proc, handle, log_path, cname)
        _PROCESSES[proc.pid] = proc

    bars = {}
    total_bar = None
    try:
        total_samples = count * len(pending_configs)
        for rank, cname in enumerate(pending_configs):
            bars[rank] = tqdm(total=count, desc=f'GPU {rank} ({cname})', unit='sample', position=rank)
            bars[rank].set_postfix(stage='loading_model')
        total_bar = tqdm(total=total_samples, desc='Total', unit='sample', position=len(pending_configs))

        go_sent = False
        while True:
            states = {}
            all_done = True
            total_done = 0
            for rank, (proc, _h, log_path, cname) in procs.items():
                sp = root / f'status_rank{rank}.json'
                st = read_json(sp) if sp.exists() else {}
                rc = proc.poll()
                state_val = st.get('state', 'starting')
                states[rank] = state_val
                if state_val == 'failed' or (rc is not None and (rc != 0 or state_val != 'done')):
                    raise RuntimeError(f'Worker {cname} rank {rank} failed rc={rc} (see {log_path}): {st.get("error")}')

                done_r = int(st.get('processed', 0))
                if state_val == 'done':
                    done_r = max(done_r, count)
                total_done += done_r

                delta_r = done_r - bars[rank].n
                if delta_r > 0:
                    bars[rank].update(delta_r)
                bars[rank].set_postfix(stage=st.get('stage', state_val))
                if rc is None or state_val != 'done':
                    all_done = False

            delta_total = total_done - total_bar.n
            if delta_total > 0:
                total_bar.update(delta_total)

            if not go_sent and all(s in ('ready', 'running', 'done') for s in states.values()):
                atomic_json(go_file, dict(attempt=attempt, started=time.time()))
                go_sent = True

            if all_done:
                if total_bar.n < total_samples:
                    total_bar.update(total_samples - total_bar.n)
                break
            time.sleep(1.0)
    finally:
        for bar in bars.values():
            bar.close()
        if total_bar is not None:
            total_bar.close()
        for rank, (proc, handle, _lp, _cn) in procs.items():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            handle.close()
            _PROCESSES.pop(proc.pid, None)


def build_report(output, *, score_fn=None) -> dict:
    if score_fn is None:
        from internvl_benchmark.scoring import score_rows as score_fn

    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['count'])
    batch_size = int(run['batch_size'])
    k = int(run['k'])
    swap_stats = read_json(root / 'swap_stats.json') if (root / 'swap_stats.json').exists() else {}

    summary_rows = []
    for cname in run['configs']:
        cdir = root / 'configs' / cname
        batches_dir = cdir / 'batches'
        preds = []
        elapsed_s = 0.0
        for s in range(0, count, batch_size):
            preds.extend(read_jsonl(batches_dir / f'batch_{s:06d}.jsonl'))
            elapsed_s += float(read_json(batches_dir / f'batch_{s:06d}.timing.json').get('elapsed_s', 0.0))
        preds.sort(key=lambda r: int(r['eval_id']))
        if len(preds) != count:
            raise ValueError(f'{cname}: expected {count} predictions, got {len(preds)}')

        atomic_jsonl(cdir / 'predictions.jsonl', preds)
        scores = score_fn(preds, count)
        metrics = scores['metrics'] if isinstance(scores, dict) and isinstance(scores.get('metrics'), dict) else scores
        row = dict(
            name=cname,
            k=k,
            count=count,
            elapsed_s=round(elapsed_s, 2),
            **{mk: float(mv) for mk, mv in metrics.items() if isinstance(mv, (int, float))},
        )
        summary_rows.append(row)

    summary = dict(schema=run['schema'], k=k, count=count, swap_stats=swap_stats, results=summary_rows)
    summary_json = root / 'bias_swap_summary.json'
    atomic_json(summary_json, summary)

    summary_csv = root / 'bias_swap_summary.csv'
    if summary_rows:
        with summary_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            for r in summary_rows:
                writer.writerow(r)

    zip_path = root / 'bias_swap_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ('run.json', 'swap_stats.json', 'bias_swap_summary.json', 'bias_swap_summary.csv'):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        for cname in run['configs']:
            p = root / 'configs' / cname / 'predictions.jsonl'
            if p.is_file():
                zf.write(p, arcname=f'configs/{cname}/predictions.jsonl')
        for pf in sorted(root.glob('preflight_rank*.json')):
            zf.write(pf, arcname=pf.name)

    return dict(summary=summary, summary_json=str(summary_json), summary_csv=str(summary_csv), zip_path=str(zip_path))


def run_benchmark(output) -> dict:
    """Run GPU0=L17_no_bias & GPU1=L16_plus_bias in parallel (resume-safe) + COCO metrics & ZIP."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['count'])
    batch_size = int(run['batch_size'])

    pending = [c for c in run['configs'] if not _config_complete(root, c, count, batch_size)]
    if pending:
        attempt = uuid.uuid4().hex[:8]
        _launch_two_gpu_workers(root, pending, count, attempt)

    print('[report] Scoring COCO metrics & building ZIP...', flush=True)
    return build_report(root)
```

Update `internvl_bias_swap/__init__.py` to export `prepare_run` and `run_benchmark`.

- [ ] **Step 4: Run tests to verify Task 3 passes**

Run: `pytest tests/test_bias_swap.py -v`
Expected: `4 passed`

---

### Task 4: Kaggle T4 × 2 Notebook (`kaggle_internvl_bias_swap_benchmark.ipynb`) & Final Verification

**Files:**
- Create: `notebooks/kaggle_internvl_bias_swap_benchmark.ipynb`
- Modify: `tests/test_bias_swap.py` (add notebook AST + required-tokens test)

- [ ] **Step 1: Add failing notebook test to `tests/test_bias_swap.py`**

```python
def test_bias_swap_notebook_ast_and_tokens():
    nb_path = Path(__file__).resolve().parents[1] / 'notebooks' / 'kaggle_internvl_bias_swap_benchmark.ipynb'
    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    codes = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(codes) == 5
    for cell in codes:
        ast.parse(''.join(cell['source']))
    src = '\n'.join(''.join(c['source']) for c in codes)
    assert 'internvl_bias_swap' in src
    assert 'prepare_run' in src
    assert 'run_benchmark' in src
    assert 'RUN_PREFLIGHT = True' in src
    assert 'openjdk-17-jre-headless' in src
```

- [ ] **Step 2: Create `notebooks/kaggle_internvl_bias_swap_benchmark.ipynb`**

5 code cells:
1. **Cell 1:** Pull `internvl2-5-2b-benchmark` from `huyvanzzz/Log_Metrics`, CUDA-safe `pip install -c constraints -r internvl_bias_swap/requirements.txt`, evict `internvl_bias_swap*` from `sys.modules`, verify `transformers==4.46.3`, `tokenizers==0.20.4`, `sentencepiece`, and install `openjdk-17-jre-headless` if `java` missing.
2. **Cell 2:** Config (`PROMPT_ATTENTION_INPUT`, `PROJECTED_CACHE_INPUT`, `MERGED_MODEL_INPUT`, `TOP_K = 64`, `BATCH_SIZE = 8`, `RUN_PREFLIGHT = True`, `OUTPUT = Path('/kaggle/working/internvl_bias_swap_run')`, `HF_TOKEN` from `kaggle_secrets`).
3. **Cell 3:** Call `prepare_run(...)` and print full `swap_stats` (mean bias removed from `L17`, mean bias originally in `L16`, mean bias injected into `L16`, `%` samples already `b_16 >= m_17`).
4. **Cell 4:** Call `run_benchmark(OUTPUT)` (runs `numerical_preflight` + 2-GPU parallel Top-64 with 3 live `tqdm` bars + COCO scoring + ZIP).
5. **Cell 5:** Display full `pd.DataFrame` (`BLEU-1..4`, `METEOR`, `ROUGE-L`, `CIDEr`, `elapsed_s`) alongside baseline `L16 (3.1566)` and `L17 (3.4091)` reference values, plus `FileLink` for `bias_swap_results.zip`.

- [ ] **Step 3: Run full CPU verification & confirm zero edits to existing files**

Run:
- `pytest tests/test_bias_swap.py -v` → Expected: `5 passed`
- `py_compile` on all `internvl_bias_swap/*.py` → Expected: exit code 0
- `git diff --stat` → Expected: completely empty (zero existing files modified)
