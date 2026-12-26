# InternVL2.5-2B Test 24-Layer Mean-Query Attention & Layer 7–20 Top-76 Benchmark Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a brand-new standalone package `internvl_layer_mean_bench/` + Kaggle 2×T4 notebook `notebooks/kaggle_internvl_layer_mean_topk76.ipynb` that (1) extracts and saves full 24-layer question-mean attention `(16817, 24, 1536)` FP16 on the official DriveLM test set (reusable via `PRECOMPUTED_TEST_ATTN`), and (2) benchmarks pure Top-76 pre-LLM pruning across layers `7..20` (14 layers split 7+7 across 2 GPUs) scored strictly with `drivevqa_eval.score.score_rows`.

**Architecture:** The pipeline is a 4-stage resumable 2-GPU system reusing verified repo primitives (`internvl_online_pruning.artifacts.resolve_inputs`, `internvl_map_predictor.extract`, `internvl_topk_benchmark.preflight.numerical_preflight`, `internvl_map_qcts.worker.execute_config`, and `drivevqa_eval.score.score_rows`) without touching any existing package. Stage 1 validates the merged InternVL2.5-2B LoRA model, projected cache, and 16,817 test prompts with exact character-mapped `question_positions`. Stage 2 extracts full 24-layer question-mean attention across 2 GPUs, merges into a single `attention_24layer/test_mean_attn_24layer.npy` (`~1.24 GB` FP16), cleans up temporary chunk files, and generates deterministic ascending Top-76 selections for layers `7..20`. Stage 3 launches 2 GPU workers (`GPU 0 = layers 7..13`, `GPU 1 = layers 14..20`), each loading the LLM once, running `numerical_preflight` once, and generating all assigned layers sequentially. Stage 4 scores all 14 layers with `drivevqa_eval.score.score_rows`, writes `summary.csv` (with both raw `CIDEr` and `display_CIDEr`) + `report.json`, and bundles `layer_mean_topk76_results.zip` (keeping `test_mean_attn_24layer.npy` outside the ZIP for fast download and direct Kaggle Output reuse).

**Architecture Diagram:**

```mermaid
graph TD
    subgraph "Stage 1: Prepare (CPU)"
        A["Kaggle Input: Projected Cache + Merged/HF LoRA"] --> B["resolve_inputs (16,817 test rows + exact question_positions)"]
        B --> C["test_inputs.jsonl + run.json + execution.json"]
    end

    subgraph "Stage 2: 24-Layer Mean-Query Attention & Top-76 Selection"
        C --> D{"PRECOMPUTED_TEST_ATTN set?"}
        D -- "No" --> E0["GPU 0: extract chunks (0..8408)"]
        D -- "No" --> E1["GPU 1: extract chunks (8409..16816)"]
        E0 --> F["finalize_24layer_array -> test_mean_attn_24layer.npy (16817,24,1536) FP16 + delete chunks"]
        E1 --> F
        D -- "Yes" --> F
        F --> G["select_topk_layers (layers 7..20, K=76, ascending RoPE order)"]
    end

    subgraph "Stage 3: 2-GPU Sequential Layer Benchmark (~8.1h on 2xT4)"
        G --> H0["GPU 0: preflight -> layers 7,8,9,10,11,12,13 (Top-76 Before Block 0)"]
        G --> H1["GPU 1: preflight -> layers 14,15,16,17,18,19,20 (Top-76 Before Block 0)"]
    end

    subgraph "Stage 4: Official Scoring & Reporting"
        H0 --> I["drivevqa_eval.score.score_rows (PTB + ACC 7,525)"]
        H1 --> I
        I --> J["summary.csv (CIDEr + display_CIDEr) + report.json + layer_mean_topk76_results.zip"]
    end
```

**Tech Stack:** Python 3.10+, PyTorch FP16 (`tf32=False`), `transformers==4.46.3`, `peft==0.13.2`, `numpy`, `tqdm`, `pycocoevalcap==1.2` + OpenJDK (`drivevqa_eval.score.score_rows`).

---

## Resource & Safety Budget (Verified)

> [!IMPORTANT]
> **Hard constraints:**
> - **Zero edits** to any existing/legacy package or `.gitignore`.
> - **Mandatory scorer:** `from drivevqa_eval.score import score_rows` only (must pass `tests/test_scorer_guard.py`).
> - **Environment safety:** Set `USE_TF='0'`, `USE_FLAX='0'`, `USE_TORCH='1'` in both notebook Cell 1 and `runtime.py`, and check/install Java in Cell 1 before starting heavy GPU work.

| Resource | Estimate on Kaggle 2×T4 | Kaggle Limit | Status |
| :--- | :--- | :--- | :--- |
| 24-layer test attention extract (`16,817` rows, 2×T4) | ~25 min | 12 hours | Safe |
| 14-layer Top-76 benchmark (7 layers/GPU × `1.15h`/layer) | ~8.1 hours | 12 hours | Safe |
| CPU scoring (`drivevqa_eval` × 14 configs) | ~6 min | 12 hours | Safe |
| **Total wall time** | **~8.6 hours** | **12 hours** | **Fits 1 session** |
| `/kaggle/working` disk (`test_mean_attn_24layer.npy` `1.24 GB` + merged model `4.5 GB` + predictions `0.1 GB` + inputs `0.35 GB`, chunks deleted after merge) | ~6.5 GB | 19.5 GB | Safe |

---

## File Structure

| File | Responsibility |
| :--- | :--- |
| `internvl_layer_mean_bench/requirements.txt` | Dependencies (`-r ../internvl_analysis/requirements.txt` + `pycocoevalcap==1.2`). |
| `internvl_layer_mean_bench/config.py` | Constants (`SCHEMA`, `DEFAULT_LAYERS = tuple(range(7, 21))`, `DEFAULT_TOP_K = 76`, pinned LoRA), validators (`validate_layers`, `config_name`, `split_layers_for_gpus`). |
| `internvl_layer_mean_bench/selection.py` | Streaming FP32 Top-K selection from `test_mean_attn_24layer.npy` (stable tie-break, ascending RoPE order `uint16`) + selection stats. |
| `internvl_layer_mean_bench/worker.py` | GPU subprocess worker for 2 phases: `extract_test` (24-layer question-mean chunks) and `benchmark_layers` (load model once, run `numerical_preflight` once, run all assigned layers sequentially via `execute_config`). |
| `internvl_layer_mean_bench/runtime.py` | Controller: `prepare_layer_mean_run`, `run_extract_and_select` (with `PRECOMPUTED_TEST_ATTN` reuse + chunk cleanup), `run_benchmark_and_score` (auto-rebalances pending layers across 2 GPUs), `build_report` (`drivevqa_eval.score.score_rows`, raw + `display_CIDEr`, compact ZIP). |
| `internvl_layer_mean_bench/__init__.py` | Clean public exports. |
| `notebooks/kaggle_internvl_layer_mean_topk76.ipynb` | 5-cell Kaggle 2×T4 notebook (`USE_TF=0` + Java check, config, prepare, extract+select, benchmark+score). |
| `tests/test_layer_mean_bench.py` | Unit + integration tests (config/split, Top-K selection exactness & RoPE order, chunk cleanup, `build_report` dual CIDEr + ZIP contract). |

---

### Task 1: Requirements & Config (`config.py`)

**Files:**
- Create: `internvl_layer_mean_bench/requirements.txt`
- Create: `internvl_layer_mean_bench/config.py`
- Test: `tests/test_layer_mean_bench.py`

- [ ] **Step 1: Write failing config tests in `tests/test_layer_mean_bench.py`**

```python
import pytest
from internvl_layer_mean_bench.config import (
    DEFAULT_LAYERS,
    DEFAULT_TOP_K,
    config_name,
    split_layers_for_gpus,
    validate_layers,
)


def test_config_validation_and_gpu_split():
    assert DEFAULT_LAYERS == tuple(range(7, 21))
    assert DEFAULT_TOP_K == 76
    layers = validate_layers(list(range(7, 21)))
    assert layers == [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    assert split_layers_for_gpus(layers, 2) == [
        [7, 8, 9, 10, 11, 12, 13],
        [14, 15, 16, 17, 18, 19, 20],
    ]
    assert config_name(7, 76) == 'layer_07_top0076'
    with pytest.raises(ValueError):
        validate_layers([])
    with pytest.raises(ValueError):
        validate_layers([7, 7])
    with pytest.raises(ValueError):
        validate_layers([24])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_layer_mean_bench.py::test_config_validation_and_gpu_split -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'internvl_layer_mean_bench'`

- [ ] **Step 3: Create `internvl_layer_mean_bench/requirements.txt` and `internvl_layer_mean_bench/config.py`**

`internvl_layer_mean_bench/requirements.txt`:
```text
-r ../internvl_analysis/requirements.txt
pycocoevalcap==1.2
```

`internvl_layer_mean_bench/config.py`:
```python
"""Constants and validators for 24-layer test mean-query attention & Layer 7-20 Top-76 benchmark."""

from __future__ import annotations

SCHEMA = 'internvl-layer-mean-bench-v1'
TEST_COUNT = 16817
VISUAL = 1536
LAYERS = 24
DEFAULT_LAYERS = tuple(range(7, 21))
DEFAULT_TOP_K = 76
EXTRACT_BATCH_SIZE = 4
EXTRACT_CHUNK_SIZE = 256
BENCH_BATCH_SIZE = 8

ADAPTER_REPO = 'huyvanzzz/internvl2_5-2b-drivelm-lora-ep1'
ADAPTER_REVISION = 'adde5155af54600fceacecf17c2ae2f4543b6bd3'


def validate_layers(layers) -> list[int]:
    if not layers:
        raise ValueError('LAYER_IDS must be a non-empty list of unique integers in 0..23')
    out = []
    seen = set()
    for raw in layers:
        if isinstance(raw, bool) or not isinstance(raw, int) or not (0 <= raw < LAYERS):
            raise ValueError(f'Invalid layer index: {raw!r} (expected int in 0..{LAYERS - 1})')
        if raw in seen:
            raise ValueError(f'Duplicate layer index: {raw}')
        seen.add(raw)
        out.append(raw)
    return out


def validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (1 <= top_k <= VISUAL):
        raise ValueError(f'TOP_K must be an int in 1..{VISUAL}, got {top_k!r}')
    return top_k


def config_name(layer: int, top_k: int) -> str:
    return f'layer_{int(layer):02d}_top{int(top_k):04d}'


def split_layers_for_gpus(layers: list[int], num_gpus: int = 2) -> list[list[int]]:
    layers = list(layers)
    if num_gpus <= 1 or len(layers) <= 1:
        return [layers] if layers else []
    n = len(layers)
    shards = [layers[(r * n) // num_gpus:((r + 1) * n) // num_gpus] for r in range(num_gpus)]
    return [s for s in shards if s]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_layer_mean_bench.py::test_config_validation_and_gpu_split -v`
Expected: PASS

---

### Task 2: Streaming Top-K Selection (`selection.py`)

**Files:**
- Create: `internvl_layer_mean_bench/selection.py`
- Test: `tests/test_layer_mean_bench.py`

- [ ] **Step 1: Add failing Top-K selection test**

```python
import numpy as np
from internvl_layer_mean_bench.selection import select_topk_layers


def test_select_topk_layers_exact_and_sorted(tmp_path):
    rng = np.random.default_rng(0)
    attn = rng.uniform(0.0, 1.0, size=(12, 24, 32)).astype(np.float16)
    # Force exact winners on layer 7: tokens [20, 5, 11, 2]
    attn[:, 7, :] = 0.01
    attn[:, 7, [20, 5, 11, 2]] = np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float16)
    attn_path = tmp_path / 'test_mean_attn_24layer.npy'
    np.save(attn_path, attn)

    stats = select_topk_layers(attn_path, layers=[7, 14], top_k=4, out_root=tmp_path, block_size=5)
    sel7 = np.load(tmp_path / 'configs' / 'layer_07_top0004' / 'selection.npy')
    assert sel7.shape == (12, 4)
    assert sel7.dtype == np.uint16
    # Must be sorted ascending (original RoPE order)
    for row in sel7:
        assert row.tolist() == [2, 5, 11, 20]
    assert set(stats['configs']) == {'layer_07_top0004', 'layer_14_top0004'}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_layer_mean_bench.py::test_select_topk_layers_exact_and_sorted -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `internvl_layer_mean_bench/selection.py`**

```python
"""Streaming pure Top-K selection per layer from 24-layer FP16 mean-query attention."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from internvl_benchmark.store import atomic_json
from internvl_map_predictor.extract import _atomic_npy
from .config import config_name


def select_topk_layers(
    attn_path,
    *,
    layers: list[int],
    top_k: int,
    out_root,
    block_size: int = 1024,
) -> dict:
    """Compute ascending-RoPE uint16 Top-K selections for each layer via memmap streaming."""
    root = Path(out_root)
    mm = np.load(attn_path, mmap_mode='r')
    if mm.ndim != 3:
        raise ValueError(f'Expected 3D attention array (N, L, V), got {mm.shape}')
    n, num_layers, visual = mm.shape
    if not (1 <= int(top_k) <= visual):
        raise ValueError(f'top_k={top_k} out of range 1..{visual}')

    summary = dict(count=int(n), layers=list(layers), top_k=int(top_k), visual=int(visual), configs={})
    for layer in layers:
        if not (0 <= int(layer) < num_layers):
            raise ValueError(f'Layer {layer} out of range 0..{num_layers - 1}')
        cname = config_name(layer, top_k)
        cdir = root / 'configs' / cname
        cdir.mkdir(parents=True, exist_ok=True)
        sel_path = cdir / 'selection.npy'

        if sel_path.is_file():
            existing = np.load(sel_path, mmap_mode='r')
            if existing.shape == (n, int(top_k)) and existing.dtype == np.uint16:
                summary['configs'][cname] = dict(layer=int(layer), top_k=int(top_k), reused=True)
                continue

        out = np.empty((n, int(top_k)), dtype=np.uint16)
        mass_sum = 0.0
        for s in range(0, n, int(block_size)):
            e = min(n, s + int(block_size))
            blk = np.asarray(mm[s:e, int(layer), :], dtype=np.float32)
            if not np.isfinite(blk).all() or (blk < 0.0).any():
                raise ValueError(f'Non-finite or negative attention in layer {layer} rows {s}:{e}')
            top = np.argsort(-blk, axis=-1, kind='stable')[:, :int(top_k)]
            row_idx = np.arange(e - s)[:, None]
            tot = blk.sum(axis=-1, dtype=np.float64)
            kept = blk[row_idx, top].sum(axis=-1, dtype=np.float64)
            mass_sum += float(np.where(tot > 0, kept / np.maximum(tot, 1e-12), 0.0).sum())
            out[s:e] = np.sort(top, axis=-1).astype(np.uint16)

        _atomic_npy(sel_path, out)
        summary['configs'][cname] = dict(
            layer=int(layer),
            top_k=int(top_k),
            mean_kept_attention_fraction=round(mass_sum / max(1, n), 6),
        )

    atomic_json(root / 'configs' / 'selection_stats.json', summary)
    return summary
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_layer_mean_bench.py::test_select_topk_layers_exact_and_sorted -v`
Expected: PASS

---

### Task 3: GPU Subprocess Worker (`worker.py`)

**Files:**
- Create: `internvl_layer_mean_bench/worker.py`

- [ ] **Step 1: Implement `internvl_layer_mean_bench/worker.py`**

Supports 2 phases:
- `extract_test`: loads merged FP16 model + `CacheReader`, runs `internvl_map_predictor.extract.run_extraction_chunks` on the chunks assigned to `rank` in `test_extract_schedule.json`.
- `benchmark_layers`: loads merged FP16 model + tokenizer + `CacheReader` **ONCE**, runs `numerical_preflight` **ONCE** (using the first assigned layer's selection), waits for `go.json` barrier, then runs `internvl_map_qcts.worker.execute_config` sequentially for every layer assigned to `rank` in `benchmark_schedule.json` (reporting cumulative `processed` across all layers assigned to this GPU).

```python
"""GPU subprocess worker: 24-layer test mean-query extraction and multi-layer sequential Top-K benchmark."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import threading
import time

import numpy as np

from internvl_benchmark.store import atomic_json, read_json, read_jsonl
from internvl_map_predictor.extract import run_extraction_chunks
from .config import config_name


def _status_writer(status_path: Path, phase: str, rank: int, attempt: str):
    lock = threading.Lock()
    current = dict(
        state='starting',
        stage='init',
        phase=phase,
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

    threading.Thread(target=hb, daemon=True).start()
    return write_status, stop_event


def _setup_cuda():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for GPU worker')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _load_llm(model_dir: str):
    from internvl_analysis.checkpoint import load_merged

    model = load_merged(model_dir, 'cuda:0')
    model.eval().requires_grad_(False)
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    return model


def _run_extract_test(root: Path, rank: int, write_status):
    from internvl_benchmark.cache import CacheReader

    _setup_cuda()
    run = read_json(root / 'run.json')
    execution = read_json(root / 'execution.json')

    write_status(stage='loading_model')
    model = _load_llm(execution['model_dir'])
    reader = CacheReader(execution['cache_receipt'])
    rows = read_jsonl(root / 'test_inputs.jsonl')
    sched = read_json(root / 'test_extract_schedule.json')
    chunk_starts = [int(s) for s in sched['shards'][rank]]

    write_status(state='running', stage='extract_test')
    run_extraction_chunks(
        root / 'attention_24layer' / 'test_chunks',
        rows,
        chunk_starts,
        int(run['extract_chunk_size']),
        model,
        reader,
        batch_size=int(run['extract_batch_size']),
        progress=lambda **kw: write_status(state='running', stage='extract_test', **kw),
    )


def _run_benchmark_layers(root: Path, rank: int, attempt: str, write_status):
    from transformers import AutoTokenizer

    from internvl_benchmark.cache import CacheReader
    from internvl_map_qcts.worker import execute_config
    from internvl_topk_benchmark.preflight import numerical_preflight

    _setup_cuda()
    run = read_json(root / 'run.json')
    execution = read_json(root / 'execution.json')
    sched = read_json(root / 'benchmark_schedule.json')
    assigned_layers = [int(l) for l in sched['shards'][rank]]
    if not assigned_layers:
        return

    top_k = int(run['top_k'])
    batch_size = int(run['batch_size'])

    write_status(stage='loading_model')
    model = _load_llm(execution['model_dir'])
    tokenizer = AutoTokenizer.from_pretrained(
        execution['model_dir'],
        trust_remote_code=True,
        use_fast=False,
        local_files_only=True,
    )
    reader = CacheReader(execution['cache_receipt'])
    rows = read_jsonl(root / 'test_inputs.jsonl')

    first_cname = config_name(assigned_layers[0], top_k)
    first_sel = np.load(root / 'configs' / first_cname / 'selection.npy', mmap_mode='r')
    if first_sel.shape != (len(rows), top_k):
        raise ValueError(f'{first_cname}: selection shape {first_sel.shape} != {(len(rows), top_k)}')

    if run.get('run_preflight', True):
        write_status(stage=f'preflight:{first_cname}')
        pf_report = numerical_preflight(
            model,
            tokenizer,
            rows,
            reader,
            first_sel,
            batch_size,
            progress=lambda detail: write_status(stage=f'preflight:{detail}'),
        )
        atomic_json(root / f'preflight_rank{rank}_{first_cname}.json', pf_report)

    write_status(state='ready', stage='waiting_go')
    go_file = root / 'go.json'
    while not go_file.exists():
        time.sleep(0.5)

    completed_offset = 0
    for idx, layer in enumerate(assigned_layers, start=1):
        cname = config_name(layer, top_k)
        sel = np.load(root / 'configs' / cname / 'selection.npy', mmap_mode='r')
        if sel.shape != (len(rows), top_k):
            raise ValueError(f'{cname}: selection shape {sel.shape} != {(len(rows), top_k)}')
        tag = f'{cname} ({idx}/{len(assigned_layers)})'
        write_status(state='running', stage=tag, processed=completed_offset)
        done_layer = execute_config(
            root,
            config_name=cname,
            batch_size=batch_size,
            k=top_k,
            rows=rows,
            selection=sel,
            model=model,
            tokenizer=tokenizer,
            reader=reader,
            attempt=attempt,
            rank=rank,
            progress=lambda processed=0, **_kw: write_status(
                state='running', stage=tag, processed=completed_offset + int(processed)
            ),
        )
        completed_offset += int(done_layer)
        write_status(state='running', stage=tag, processed=completed_offset)


def run_worker(root_dir: str, phase: str, rank: int, attempt: str):
    root = Path(root_dir).resolve()
    status_path = root / f'status_{phase}_rank{rank}.json'
    write_status, stop_event = _status_writer(status_path, phase, rank, attempt)
    try:
        if phase == 'extract_test':
            _run_extract_test(root, rank, write_status)
        elif phase == 'benchmark_layers':
            _run_benchmark_layers(root, rank, attempt, write_status)
        else:
            raise ValueError(f'Unknown worker phase: {phase}')
        write_status(state='done', stage='done')
    except BaseException as exc:
        write_status(state='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        stop_event.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--phase', required=True, choices=('extract_test', 'benchmark_layers'))
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--attempt', required=True)
    args = parser.parse_args()
    run_worker(args.root, args.phase, args.rank, args.attempt)


if __name__ == '__main__':
    main()
```

---

### Task 4: Controller, Chunk Cleanup, Dual-CIDEr Reporting (`runtime.py` & `__init__.py`)

**Files:**
- Create: `internvl_layer_mean_bench/runtime.py`
- Create: `internvl_layer_mean_bench/__init__.py`
- Test: `tests/test_layer_mean_bench.py`

- [ ] **Step 1: Add failing `build_report` test verifying both `CIDEr` and `display_CIDEr`, `drivevqa_eval` contract, and ZIP exclusions**

```python
import csv
import zipfile
from internvl_benchmark.store import atomic_json, atomic_jsonl
from internvl_layer_mean_bench.config import SCHEMA, config_name
from internvl_layer_mean_bench.runtime import build_report


def test_build_report_dual_cider_and_zip(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    layers = [7, 14]
    atomic_json(root / 'run.json', dict(schema=SCHEMA, test_count=4, batch_size=2, layers=layers, top_k=76))
    (root / 'attention_24layer').mkdir()
    np.save(root / 'attention_24layer' / 'test_mean_attn_24layer.npy', np.zeros((4, 24, 8), dtype=np.float16))

    for layer in layers:
        cname = config_name(layer, 76)
        bdir = root / 'configs' / cname / 'batches'
        for s in (0, 2):
            atomic_jsonl(bdir / f'batch_{s:06d}.jsonl', [
                dict(sample_id=f's{s}', eval_id=s, question='q', reference='yes', prediction='yes'),
                dict(sample_id=f's{s+1}', eval_id=s + 1, question='q', reference='no', prediction='no'),
            ])
            atomic_json(bdir / f'batch_{s:06d}.timing.json', dict(start=s, count=2, elapsed_s=1.25))

    def fake_score(preds, count):
        assert len(preds) == count == 4
        return dict(
            metrics={'BLEU-1': 0.62, 'BLEU-2': 0.56, 'BLEU-3': 0.51, 'BLEU-4': 0.47, 'METEOR': 0.35, 'ROUGE-L': 0.75, 'CIDEr': 3.4},
            metrics_display={'BLEU-1': 0.62, 'BLEU-2': 0.56, 'BLEU-3': 0.51, 'BLEU-4': 0.47, 'METEOR': 0.35, 'ROUGE-L': 0.75, 'CIDEr': 0.34},
            acc=dict(
                overall=dict(acc=0.84, correct=16, count=19),
                yes_no=dict(acc=0.85, correct=11, count=13),
                labels=dict(acc=0.82, correct=5, count=6),
            ),
        )

    out = build_report(root, score_fn=fake_score)
    rows = list(csv.DictReader(open(out['summary_csv'], encoding='utf-8')))
    assert len(rows) == 2
    assert float(rows[0]['CIDEr']) == pytest.approx(3.4)
    assert float(rows[0]['display_CIDEr']) == pytest.approx(0.34)
    with zipfile.ZipFile(out['zip_path']) as zf:
        names = set(zf.namelist())
    assert 'summary.csv' in names
    assert 'report.json' in names
    assert 'configs/layer_07_top0076/predictions.jsonl' in names
    assert 'configs/layer_14_top0076/predictions.jsonl' in names
    assert not any(n.startswith('attention_24layer/') for n in names)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_layer_mean_bench.py::test_build_report_dual_cider_and_zip -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `internvl_layer_mean_bench/runtime.py` and `internvl_layer_mean_bench/__init__.py`**

Key behaviors in `runtime.py`:
- Sets `USE_TF='0'`, `USE_FLAX='0'`, `USE_TORCH='1'` before `resolve_inputs` and in every spawned worker environment.
- `prepare_layer_mean_run`:
  - Reuses existing `run.json`/`execution.json`/`test_inputs.jsonl` when `top_k` and `batch_size` match, allowing `layers` or `precomputed_test_attn` to be updated cleanly without re-running `resolve_inputs`.
- `run_extract_and_select`:
  - Reuses `precomputed_test_attn` if provided (accepts **either** a direct `.npy` file path **or** a directory containing `test_mean_attn_24layer.npy`) and validated as `(test_count, 24, 1536)`.
  - Otherwise splits chunks across 2 GPUs, spawns `extract_test` workers, calls `finalize_24layer_array(..., attention_24layer/test_mean_attn_24layer.npy)`, **verifies shape `(test_count, 24, 1536)`**, writes `attention_24layer/test_mean_attn_meta.json` (provenance: shape, dtype, query policy, source identity), and deletes `attention_24layer/test_chunks/` via `shutil.rmtree` to save `~1.24 GB`.
  - Runs `select_topk_layers` for `run['layers']` (`7..20`) at `run['top_k']` (`76`).
- `run_benchmark_and_score`:
  - Finds pending layers (resume-safe per batch), splits pending layers evenly across 2 GPUs via `split_layers_for_gpus(pending_layers, 2)`, writes `benchmark_schedule.json`, spawns `benchmark_layers` workers with `use_go_barrier=True`.
  - Calls `build_report(root)` using `from drivevqa_eval.score import score_rows as score_fn`.
- `build_report`:
  - Records both raw `CIDEr` and `display_CIDEr` (from `scored['metrics_display']['CIDEr']`, falling back to `CIDEr / 10` if absent).
  - Writes `summary.csv`, `report.json`, and `layer_mean_topk76_results.zip` (including `attention_24layer/test_mean_attn_meta.json` but excluding the large `attention_24layer/test_mean_attn_24layer.npy`).

- [ ] **Step 4: Run all tests including scorer guard**

Run: `pytest tests/test_layer_mean_bench.py tests/test_scorer_guard.py -v`
Expected: ALL PASS

---

### Task 5: Kaggle 2×T4 Notebook (`notebooks/kaggle_internvl_layer_mean_topk76.ipynb`)

**Files:**
- Create: `notebooks/kaggle_internvl_layer_mean_topk76.ipynb`

- [ ] **Step 1: Create 5-cell Kaggle notebook**
  - **Cell 1:** Set `USE_TF='0'`, `USE_FLAX='0'`, `USE_TORCH='1'`; clone/pull `internvl2-5-2b-benchmark`; `pip install -q -r internvl_layer_mean_bench/requirements.txt`; **check `shutil.which('java')` and auto-install `openjdk-17-jre-headless` if missing**.
  - **Cell 2:** Config (`OUTPUT = '/kaggle/working/layer_mean_topk76_run'`, `PROJECTED_CACHE_INPUT = ''`, `MERGED_MODEL_INPUT = ''`, `BASE_INPUT = ''`, `PREPARED_INPUT = ''`, `PRECOMPUTED_TEST_ATTN = ''`, `LAYER_IDS = list(range(7, 21))`, `TOP_K = 76`, `BATCH_SIZE = 8`, `EXTRACT_BATCH_SIZE = 4`, `EXTRACT_CHUNK_SIZE = 256`, `RUN_PREFLIGHT = True`).
  - **Cell 3:** `prepare_layer_mean_run(...)`
  - **Cell 4:** `run_extract_and_select(OUTPUT, num_gpus=2)` + print saved `test_mean_attn_24layer.npy` path & GB size.
  - **Cell 5:** `run_benchmark_and_score(OUTPUT)` + display `summary.csv` DataFrame sorted by layer (and highlight top-3 layers by `acc_overall` & `BLEU-4`) + print `report_json` and `zip_path`.

- [ ] **Step 2: Run full verification**

Run:
1. `python -m py_compile internvl_layer_mean_bench/*.py`
2. Notebook JSON + AST parse check on all code cells of `notebooks/kaggle_internvl_layer_mean_topk76.ipynb`
3. `pytest tests/test_layer_mean_bench.py tests/test_scorer_guard.py -v`
4. `git status --short` confirming ZERO existing/legacy files modified.

---

## Self-Review Checklist
1. **Spec coverage:**
   - Mean-query on exact question tokens on test (`16,817`) + saved full 24 layers (`test_mean_attn_24layer.npy`, reusable via `PRECOMPUTED_TEST_ATTN`): Covered in Tasks 3 & 4.
   - Pure `Top-76` (no diversity), layers `7..20` (14 layers split 7+7 across 2 GPUs): Covered in Tasks 1, 2, 3, 4.
   - Full `16,817` test scored with `drivevqa_eval.score.score_rows`, dual CIDEr (`CIDEr` + `display_CIDEr`), Java check in Cell 1, `USE_TF=0`, chunk cleanup after merge: Covered in Tasks 4 & 5.
   - No `ref_mean_attn` on test, no edits to existing packages: Verified.
2. **Placeholder scan:** Zero TBDs or placeholders.
3. **Type consistency:** `config_name(layer, top_k)` (`layer_XX_top0076`), `split_layers_for_gpus`, `select_topk_layers`, `prepare_layer_mean_run`, `run_extract_and_select`, `run_benchmark_and_score`, `build_report` match across all tasks.
