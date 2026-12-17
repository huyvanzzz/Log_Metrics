# L15_priortr_s & L17_last MAP Diversity Ablation (`K0=48, 56`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a self-contained, resume-safe 2-GPU Kaggle benchmark package (`internvl_div_ablation/`) and notebook to evaluate exact MAP Eq. (4) Orthogonal Residual Diversity (`K=64`, `K0 ∈ {48, 56}`, Before Block 0, `P_last`, ascending RoPE order) on both `L15_priortr_s` (GPU 0) and `L17_last` (GPU 1), without modifying any existing/legacy package.

**Architecture:** A new standalone package `internvl_div_ablation/` reuses existing caches (`projected.npy`, `P_last` attention export, `prior_q.npy`) and read-only helpers from `internvl_benchmark/`, `internvl_analysis/`, `internvl_topk_benchmark/`, and `internvl_bias_swap/`. During preparation, exact FP32 MAP Eq. (4) Gram–Schmidt diversity runs on raw `projected.npy` (GPU-accelerated when CUDA is available, with exact NumPy CPU fallback) to generate 4 `selection.npy` files (`L15_priortr_s_div64_k48`, `L15_priortr_s_div64_k56`, `L17_last_div64_k48`, `L17_last_div64_k56`). During inference, two workers run in parallel—GPU 0 loads the model once and runs the two `L15_priortr_s` configs sequentially; GPU 1 loads the model once and runs the two `L17_last` configs sequentially—followed by COCO metric scoring and ZIP packaging.

**Architecture Diagram:**

```mermaid
graph TD
    subgraph "Existing Read-Only Caches"
        A1[P_last Export: L15 & L17]
        A2[prior_q.npy: L15 prior]
        A3[projected.npy: 189 frames x 1536 x 2048]
    end

    subgraph "internvl_div_ablation/selection.py"
        B1[L15_priortr_s = compute_priortr_s_last]
        B2[L17_last = P_last L17]
        B3[Exact MAP Eq.4 Diversity<br/>K=64, K0=48 & K0=56<br/>GPU FP32 / CPU NumPy]
    end

    subgraph "2-GPU Parallel Inference (Single Model Load / GPU)"
        C0[GPU 0 Worker:<br/>1. L15_priortr_s_div64_k48<br/>2. L15_priortr_s_div64_k56]
        C1[GPU 1 Worker:<br/>1. L17_last_div64_k48<br/>2. L17_last_div64_k56]
    end

    subgraph "Report & Packaging"
        D1[COCO Metrics: BLEU-1..4, METEOR, ROUGE-L, CIDEr]
        D2[div_ablation_summary.json / .csv<br/>div_ablation_results.zip]
    end

    A1 --> B1
    A2 --> B1
    A1 --> B2
    A3 --> B3
    B1 --> B3
    B2 --> B3
    B3 --> C0
    B3 --> C1
    C0 --> D1
    C1 --> D1
    D1 --> D2
```

**Tech Stack:** Python 3.10+, NumPy, PyTorch (Kaggle CUDA T4×2), `transformers`, `tqdm`, `pycocoevalcap`, `pytest`.

> [!IMPORTANT]
> **Critical Edge Case Caught During Research (`L15_priortr_s` Signed Scores):**
> `compute_priortr_s_last` produces signed scores ($s_i = \hat{p}_i \log \frac{\hat{p}_i + \epsilon}{\hat{q}_i + \epsilon}$), which are negative whenever $\hat{p}_i < \hat{q}_i$. In `internvl_map_qcts/diversity.py`, masking already-chosen tokens used `cand[chosen_mask] = -1.0`. In `internvl_div_ablation/selection.py`, we MUST use `cand[chosen_mask] = -np.inf` (and `-float('inf')` in PyTorch) so an already-chosen token can NEVER be re-selected even if unchosen scores are negative. Furthermore, because `L15_priortr_s` has hundreds of positive-score tokens per sample ($\hat{p}_i > \hat{q}_i$), `s * sqrt(res_sq)` with `-inf` masking naturally selects strictly from positive-excess tokens with the highest residual norm, matching MAP Eq. (4) cleanly.

> [!IMPORTANT]
> **Performance Optimization (4 Configs × 16,817 Samples):**
> Running 1 config of Gram–Schmidt on Kaggle CPU took ~26 minutes (`6.56s/frame`). Running 4 configs on CPU would take ~90 minutes before inference starts. `select_diversity_all` therefore runs exact FP32 Gram–Schmidt on `cuda:0` via PyTorch when CUDA is available (~1–2 minutes total for all 4 configs) and falls back to exact NumPy FP32 on CPU (used in local `pytest`).

> [!IMPORTANT]
> **Strict Non-Modification Constraint:**
> Do NOT modify any existing/legacy package (`internvl_benchmark/`, `internvl_lora/`, `internvl_analysis/`, `internvl_topk_benchmark/`, `internvl_sum24/`, `internvl_router/`, `internvl_bias_swap/`, `internvl_map_qcts/`, `internvl_drivelm_val/`, `.gitignore`, `json/`, `router/`).

---

### Task 1: Package Skeleton & Exact MAP Eq. (4) Diversity Selection (`selection.py`)

**Files:**
- Create: `internvl_div_ablation/__init__.py`
- Create: `internvl_div_ablation/requirements.txt`
- Create: `internvl_div_ablation/selection.py`
- Create: `tests/test_div_ablation.py`

- [ ] **Step 1: Write the failing unit tests for `selection.py`**

Create `tests/test_div_ablation.py`:
```python
from __future__ import annotations

import numpy as np
import pytest

from internvl_div_ablation.selection import (
    CONFIG_NAMES,
    GPU_ASSIGNMENTS,
    select_diversity_all,
    select_diversity_single,
)


def test_config_names_and_gpu_assignments():
    assert CONFIG_NAMES == (
        'L15_priortr_s_div64_k48',
        'L15_priortr_s_div64_k56',
        'L17_last_div64_k48',
        'L17_last_div64_k56',
    )
    assert GPU_ASSIGNMENTS == {
        0: ('L15_priortr_s_div64_k48', 'L15_priortr_s_div64_k56'),
        1: ('L17_last_div64_k48', 'L17_last_div64_k56'),
    }


def test_select_diversity_single_exact_and_sorted():
    rng = np.random.default_rng(42)
    v = rng.standard_normal((128, 32)).astype(np.float32)
    s = rng.uniform(0.0, 1.0, size=(128,)).astype(np.float32)

    sel48 = select_diversity_single(s, v, k=16, k0=12)
    sel56 = select_diversity_single(s, v, k=16, k0=14)
    assert sel48.dtype == np.uint16
    assert sel48.shape == (16,)
    assert np.all(sel48[:-1] < sel48[1:])
    assert len(set(sel48.tolist())) == 16
    assert sel56.shape == (16,)
    assert np.all(sel56[:-1] < sel56[1:])


def test_select_diversity_single_handles_negative_priortr_scores():
    """Signed scores (including < -1.0) must never re-select already-chosen tokens."""
    rng = np.random.default_rng(7)
    v = rng.standard_normal((64, 16)).astype(np.float32)
    # Only 6 positive scores; remaining 58 are strongly negative (< -2.0)
    s = np.full(64, -5.0, dtype=np.float32)
    s[:6] = np.linspace(1.0, 0.1, 6, dtype=np.float32)

    sel = select_diversity_single(s, v, k=10, k0=6)
    assert sel.shape == (10,)
    assert len(set(sel.tolist())) == 10
    assert np.all(sel[:-1] < sel[1:])
    # Top-6 positive tokens must all be kept
    assert set(range(6)).issubset(set(sel.tolist()))


def test_select_diversity_all_reads_each_frame_once():
    rng = np.random.default_rng(123)
    frames = {
        0: rng.standard_normal((2, 32, 16)).astype(np.float32),
        1: rng.standard_normal((2, 32, 16)).astype(np.float32),
    }

    class CountingReader:
        def __init__(self):
            self.reads = 0

        def __getitem__(self, idx):
            self.reads += 1
            return frames[idx]

    reader = CountingReader()
    scores = rng.uniform(0.0, 1.0, size=(4, 64)).astype(np.float32)
    fidx = np.array([0, 1, 0, 1], dtype=np.int64)

    out = select_diversity_all(scores, fidx, reader, k=16, k0=12, use_gpu=False)
    assert reader.reads == 2
    assert out.shape == (4, 16)
    assert out.dtype == np.uint16
    for i in range(4):
        expected = select_diversity_single(scores[i], frames[int(fidx[i])].reshape(64, 16), k=16, k0=12)
        np.testing.assert_array_equal(out[i], expected)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_div_ablation.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'internvl_div_ablation'`

- [ ] **Step 3: Create `internvl_div_ablation/__init__.py`, `requirements.txt`, and `selection.py`**

Create `internvl_div_ablation/requirements.txt`:
```text
numpy
scipy
tqdm
pycocoevalcap==1.2
```

Create `internvl_div_ablation/__init__.py`:
```python
"""L15_priortr_s & L17_last MAP Eq. (4) Diversity Ablation (K=64, K0 in {48, 56})."""
from .selection import (
    CONFIG_NAMES,
    GPU_ASSIGNMENTS,
    select_diversity_all,
    select_diversity_single,
)

__all__ = [
    'CONFIG_NAMES',
    'GPU_ASSIGNMENTS',
    'select_diversity_all',
    'select_diversity_single',
]
```

Create `internvl_div_ablation/selection.py`:
```python
"""Exact MAP Eq. (4) Orthogonal Residual Diversity selection for L15_priortr_s & L17_last."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from tqdm.auto import tqdm

CONFIG_NAMES = (
    'L15_priortr_s_div64_k48',
    'L15_priortr_s_div64_k56',
    'L17_last_div64_k48',
    'L17_last_div64_k56',
)

GPU_ASSIGNMENTS: dict[int, tuple[str, ...]] = {
    0: ('L15_priortr_s_div64_k48', 'L15_priortr_s_div64_k56'),
    1: ('L17_last_div64_k48', 'L17_last_div64_k56'),
}


def _orthonormal_basis_np(columns: np.ndarray, *, tol: float = 1e-7) -> np.ndarray:
    """Return an orthonormal basis for the column space of `columns` (D, M) in FP32."""
    q_mat, r_mat = np.linalg.qr(columns, mode='reduced')
    diag = np.abs(np.diag(r_mat))
    if diag.size > 0 and np.all(diag > tol):
        return q_mat.astype(np.float32, copy=False)
    u_mat, s_vals, _ = np.linalg.svd(columns, full_matrices=False)
    keep = s_vals > tol
    return u_mat[:, keep].astype(np.float32, copy=False)


def select_diversity_single(
    scores: np.ndarray,
    visual_embeds: np.ndarray,
    *,
    k: int = 64,
    k0: int = 48,
) -> np.ndarray:
    """Exact MAP Eq. (4) diversity selection on raw FP32 visual_embeds (V, D).

    Visual embeddings are NOT L2-normalized beforehand, preserving original token norms.
    Uses `-np.inf` masking so signed scores (e.g., PriorTR S_last) never re-select chosen tokens.
    Returns `k` token indices sorted ascending as `uint16`.
    """
    s = np.asarray(scores, dtype=np.float32)
    v = np.asarray(visual_embeds, dtype=np.float32)

    if s.ndim != 1:
        raise ValueError(f'scores must be 1D (V,), got shape {s.shape}')
    if v.ndim != 2:
        raise ValueError(f'visual_embeds must be 2D (V, D), got shape {v.shape}')
    num_tokens = v.shape[0]
    if s.shape[0] != num_tokens:
        raise ValueError(f'scores length {s.shape[0]} != visual_embeds rows {num_tokens}')
    if not (1 <= k0 <= k <= num_tokens):
        raise ValueError(f'Expected 1 <= k0 <= k <= {num_tokens}, got k0={k0}, k={k}')

    r0 = np.argsort(-s, kind='stable')[:k0]
    if k0 == k:
        return np.sort(r0).astype(np.uint16)

    b0 = _orthonormal_basis_np(v[r0].T)
    residual = v - (v @ b0) @ b0.T if b0.shape[1] > 0 else v.copy()
    res_sq = np.einsum('ij,ij->i', residual, residual)

    chosen = r0.tolist()
    chosen_mask = np.zeros(num_tokens, dtype=bool)
    chosen_mask[r0] = True

    for _ in range(k - k0):
        cand = s * np.sqrt(np.maximum(res_sq, 0.0))
        cand[chosen_mask] = -np.inf
        nxt = int(np.argmax(cand))

        chosen.append(nxt)
        chosen_mask[nxt] = True

        u = residual[nxt]
        norm_u = float(np.linalg.norm(u))
        if norm_u > 1e-8:
            q = u / norm_u
            proj = residual @ q
            residual = residual - proj[:, None] * q[None, :]
            res_sq = np.maximum(res_sq - proj * proj, 0.0)

    return np.sort(np.asarray(chosen, dtype=np.uint16))


def _select_diversity_single_torch(scores_t, v_t, *, k: int, k0: int, tol: float = 1e-7) -> np.ndarray:
    """Exact FP32 MAP Eq. (4) diversity selection on GPU using PyTorch."""
    import torch

    r0 = torch.argsort(scores_t, descending=True, stable=True)[:k0]
    if k0 == k:
        return torch.sort(r0).values.cpu().numpy().astype(np.uint16)

    cols = v_t[r0].T  # (D, k0)
    q_mat, r_mat = torch.linalg.qr(cols, mode='reduced')
    diag = torch.abs(torch.diagonal(r_mat))
    if diag.numel() > 0 and bool(torch.all(diag > tol)):
        b0 = q_mat
    else:
        u_mat, s_vals, _ = torch.linalg.svd(cols, full_matrices=False)
        b0 = u_mat[:, s_vals > tol]

    residual = v_t - (v_t @ b0) @ b0.T if b0.shape[1] > 0 else v_t.clone()
    res_sq = (residual * residual).sum(dim=-1)

    chosen = r0.tolist()
    chosen_mask = torch.zeros(v_t.shape[0], dtype=torch.bool, device=v_t.device)
    chosen_mask[r0] = True

    for _ in range(k - k0):
        cand = scores_t * torch.sqrt(torch.clamp(res_sq, min=0.0))
        cand[chosen_mask] = float('-inf')
        nxt = int(torch.argmax(cand).item())

        chosen.append(nxt)
        chosen_mask[nxt] = True

        u = residual[nxt]
        norm_u = float(torch.linalg.norm(u).item())
        if norm_u > 1e-8:
            q = u / norm_u
            proj = residual @ q
            residual = residual - proj.unsqueeze(1) * q.unsqueeze(0)
            res_sq = torch.clamp(res_sq - proj * proj, min=0.0)

    return np.sort(np.asarray(chosen, dtype=np.uint16))


def select_diversity_all(
    scores: np.ndarray,
    frame_indices: np.ndarray,
    reader,
    *,
    k: int = 64,
    k0: int = 48,
    desc: str = 'div64',
    use_gpu: bool = True,
) -> np.ndarray:
    """Compute MAP Eq. (4) diversity selections for all samples, reading each unique frame once."""
    s_arr = np.asarray(scores, dtype=np.float32)
    fidx = np.asarray(frame_indices, dtype=np.int64)

    if s_arr.ndim != 2:
        raise ValueError(f'scores must be 2D (N, V), got shape {s_arr.shape}')
    if fidx.ndim != 1 or fidx.shape[0] != s_arr.shape[0]:
        raise ValueError(f'frame_indices must have shape ({s_arr.shape[0]},), got {fidx.shape}')

    n, visual = s_arr.shape
    out = np.empty((n, k), dtype=np.uint16)

    by_frame: dict[int, list[int]] = defaultdict(list)
    for sample_idx, frame_id in enumerate(fidx.tolist()):
        by_frame[int(frame_id)].append(sample_idx)

    cuda_ready = False
    if use_gpu:
        try:
            import torch
            cuda_ready = bool(torch.cuda.is_available())
        except ImportError:
            cuda_ready = False

    if cuda_ready:
        import torch

        device = torch.device('cuda:0')
        with torch.no_grad():
            for frame_id in tqdm(sorted(by_frame.keys()), desc=f'{desc} (GPU)', unit='frame'):
                raw = np.asarray(reader[frame_id], dtype=np.float32)
                visual_embeds = raw.reshape(-1, raw.shape[-1])
                if visual_embeds.shape[0] != visual:
                    raise ValueError(
                        f'Frame {frame_id} visual token count {visual_embeds.shape[0]} != {visual}'
                    )
                v_t = torch.from_numpy(visual_embeds).to(device=device, dtype=torch.float32)
                for sample_idx in by_frame[frame_id]:
                    s_t = torch.from_numpy(s_arr[sample_idx]).to(device=device, dtype=torch.float32)
                    out[sample_idx] = _select_diversity_single_torch(s_t, v_t, k=k, k0=k0)
                del v_t
        torch.cuda.empty_cache()
        return out

    for frame_id in tqdm(sorted(by_frame.keys()), desc=f'{desc} (CPU)', unit='frame'):
        raw = np.asarray(reader[frame_id], dtype=np.float32)
        visual_embeds = raw.reshape(-1, raw.shape[-1])
        if visual_embeds.shape[0] != visual:
            raise ValueError(
                f'Frame {frame_id} visual token count {visual_embeds.shape[0]} != {visual}'
            )
        for sample_idx in by_frame[frame_id]:
            out[sample_idx] = select_diversity_single(
                s_arr[sample_idx],
                visual_embeds,
                k=k,
                k0=k0,
            )

    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_div_ablation.py -v`
Expected: `4 passed`

---

### Task 2: Single-Model-Load Multi-Config Worker (`worker.py`)

**Files:**
- Create: `internvl_div_ablation/worker.py`

- [ ] **Step 1: Implement `internvl_div_ablation/worker.py`**

Each GPU worker loads `InternVL2_5-2B + LoRA` **once** (`CUDA_VISIBLE_DEVICES=rank`), runs optional preflight on the first config, waits for `go.json`, and then executes all configs assigned via `--configs` (comma-separated, e.g., `L15_priortr_s_div64_k48,L15_priortr_s_div64_k56`) sequentially with resume-safe batch checkpoints (`configs/<cname>/batches/batch_XXXXXX.jsonl` + `.timing.json`) and live `status_rank{rank}.json` progress reporting.

```python
"""GPU worker for internvl_div_ablation: loads model once and runs assigned configs sequentially."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import traceback

import numpy as np

from internvl_benchmark.store import atomic_json, atomic_jsonl, read_json, read_jsonl


def _build_preflight_summary(
    preflight_rows: list[dict],
    selections: np.ndarray,
    k: int,
    *,
    config_name: str,
) -> dict:
    samples = []
    for i, r in enumerate(preflight_rows):
        sel = selections[i]
        samples.append(
            dict(
                eval_id=int(r['eval_id']),
                question=str(r['question']),
                ground_truth=str(r['ground_truth']),
                prediction=str(r['prediction']),
                k=int(k),
                selected_count=int(len(sel)),
                min_token_idx=int(sel[0]),
                max_token_idx=int(sel[-1]),
            )
        )
    return dict(config=config_name, k=int(k), preflight_count=len(samples), samples=samples)


def run_worker(root: Path, rank: int, config_names: list[str], attempt: str):
    status_path = root / f'status_rank{rank}.json'

    def write_status(state: str, **extra):
        atomic_json(
            status_path,
            dict(
                rank=rank,
                configs=config_names,
                attempt=attempt,
                state=state,
                updated=time.time(),
                **extra,
            ),
        )

    try:
        write_status('loading_model', stage='loading_model', processed=0)
        run = read_json(root / 'run.json')
        execution = read_json(root / 'execution.json')
        rows = read_jsonl(root / 'inputs.jsonl')
        count = int(run['count'])
        batch_size = int(run['batch_size'])
        k = int(run['k'])
        run_preflight = bool(run.get('run_preflight', True))

        from internvl_benchmark.cache import CacheReader
        from internvl_benchmark.model import load_merged
        from internvl_topk_benchmark.infer import infer_batch_selected

        model, tokenizer = load_merged(execution['model_dir'])
        cache_reader = CacheReader(execution['cache_receipt'])

        # Pre-count already-completed samples across assigned configs for resume-safe progress
        selections_map = {
            cname: np.load(root / 'configs' / cname / 'selection.npy') for cname in config_names
        }
        completed_total = 0
        for cname in config_names:
            bdir = root / 'configs' / cname / 'batches'
            bdir.mkdir(parents=True, exist_ok=True)
            for s in range(0, count, batch_size):
                if (
                    (bdir / f'batch_{s:06d}.jsonl').exists()
                    and (bdir / f'batch_{s:06d}.timing.json').exists()
                ):
                    completed_total += min(batch_size, count - s)

        if run_preflight and count > 0 and config_names:
            first_cfg = config_names[0]
            write_status('preflight', stage=f'preflight:{first_cfg}', processed=completed_total)
            pf_n = min(4, count)
            pf_sel = selections_map[first_cfg][:pf_n]
            pf_out, _ = infer_batch_selected(
                model, tokenizer, rows[:pf_n], cache_reader, pf_sel, k=k
            )
            atomic_json(
                root / f'preflight_rank{rank}.json',
                _build_preflight_summary(pf_out, pf_sel, k, config_name=first_cfg),
            )

        write_status('ready', stage='waiting_go', processed=completed_total)
        go_file = root / 'go.json'
        while not go_file.exists():
            time.sleep(0.5)

        processed = completed_total
        for cname in config_names:
            sel_all = selections_map[cname]
            bdir = root / 'configs' / cname / 'batches'
            bdir.mkdir(parents=True, exist_ok=True)
            write_status('running', stage=f'running:{cname}', current_config=cname, processed=processed)

            for s in range(0, count, batch_size):
                out_jsonl = bdir / f'batch_{s:06d}.jsonl'
                out_timing = bdir / f'batch_{s:06d}.timing.json'
                if out_jsonl.exists() and out_timing.exists():
                    continue
                e = min(count, s + batch_size)
                t0 = time.perf_counter()
                preds, _ = infer_batch_selected(
                    model, tokenizer, rows[s:e], cache_reader, sel_all[s:e], k=k
                )
                elapsed = time.perf_counter() - t0
                atomic_jsonl(out_jsonl, preds)
                atomic_json(
                    out_timing,
                    dict(start=s, end=e, count=e - s, elapsed_s=round(elapsed, 4)),
                )
                processed += e - s
                write_status(
                    'running',
                    stage=f'running:{cname}',
                    current_config=cname,
                    processed=processed,
                )

        write_status('done', stage='done', processed=processed)
    except Exception as exc:
        write_status('failed', stage='failed', error=f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}')
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--rank', type=int, required=True)
    ap.add_argument('--configs', required=True, help='Comma-separated config names')
    ap.add_argument('--attempt', required=True)
    args = ap.parse_args()
    configs = [c.strip() for c in args.configs.split(',') if c.strip()]
    run_worker(Path(args.root).resolve(), args.rank, configs, args.attempt)


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Syntax-check `worker.py`**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m py_compile internvl_div_ablation/worker.py`
Expected: exit code 0

---

### Task 3: Controller & Report Builder (`runtime.py`) + Unit Tests

**Files:**
- Create: `internvl_div_ablation/runtime.py`
- Modify: `tests/test_div_ablation.py`

- [ ] **Step 1: Add `build_report` and `find_prior_s` unit tests to `tests/test_div_ablation.py`**

Append to `tests/test_div_ablation.py`:
```python
import zipfile
from internvl_benchmark.store import atomic_json, atomic_jsonl
from internvl_div_ablation.runtime import build_report, resolve_prior_s_path


def test_resolve_prior_s_path_file_and_dir(tmp_path):
    p = tmp_path / 'prior_q.npy'
    np.save(p, np.zeros((2, 24, 1536), dtype=np.float32))
    assert resolve_prior_s_path(str(p)) == p
    assert resolve_prior_s_path(str(tmp_path)) == p


def test_build_report_creates_summary_csv_and_zip(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    atomic_json(
        root / 'run.json',
        dict(
            schema='internvl-div-ablation-v1',
            configs=list(CONFIG_NAMES),
            k=64,
            k0_values=[48, 56],
            batch_size=2,
            count=4,
        ),
    )
    atomic_json(root / 'div_ablation_stats.json', dict(count=4))
    for cname in CONFIG_NAMES:
        bdir = root / 'configs' / cname / 'batches'
        bdir.mkdir(parents=True)
        for s in (0, 2):
            atomic_jsonl(
                bdir / f'batch_{s:06d}.jsonl',
                [
                    dict(eval_id=s, prediction='a car', ground_truth='a car'),
                    dict(eval_id=s + 1, prediction='a bus', ground_truth='a bus'),
                ],
            )
            atomic_json(bdir / f'batch_{s:06d}.timing.json', dict(elapsed_s=1.25))

    def fake_score(preds, count):
        assert len(preds) == count
        return dict(metrics={'BLEU-1': 0.65, 'BLEU-4': 0.51, 'CIDEr': 3.45})

    res = build_report(root, score_fn=fake_score)
    assert len(res['summary']['results']) == 4
    assert (root / 'div_ablation_summary.json').is_file()
    assert (root / 'div_ablation_summary.csv').is_file()
    zpath = root / 'div_ablation_results.zip'
    assert zpath.is_file()
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        assert 'div_ablation_summary.json' in names
        assert 'div_ablation_summary.csv' in names
        for cname in CONFIG_NAMES:
            assert f'configs/{cname}/predictions.jsonl' in names
```

- [ ] **Step 2: Run test to verify it fails**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_div_ablation.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'internvl_div_ablation.runtime'`

- [ ] **Step 3: Implement `internvl_div_ablation/runtime.py`**

Create `internvl_div_ablation/runtime.py`:
```python
"""Controller for 2-GPU L15_priortr_s & L17_last MAP Diversity Ablation (K=64, K0 in {48, 56})."""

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
from .selection import CONFIG_NAMES, GPU_ASSIGNMENTS, select_diversity_all

_PROCESSES: dict[int, subprocess.Popen] = {}


def resolve_prior_s_path(prior_s_input: str = '') -> Path:
    """Resolve `prior_q.npy` from a direct file path, directory, or Kaggle input auto-discovery."""
    if prior_s_input:
        p = Path(prior_s_input)
        if p.is_file():
            return p
        if p.is_dir():
            cand = p / 'prior_q.npy'
            if cand.is_file():
                return cand
            matches = sorted(p.rglob('prior_q.npy'))
            if matches:
                return matches[0]
        raise FileNotFoundError(f'prior_q.npy not found at: {prior_s_input}')

    kaggle_root = Path('/kaggle/input')
    if kaggle_root.is_dir():
        matches = sorted(kaggle_root.rglob('prior_q.npy'))
        if matches:
            return matches[0]
    raise FileNotFoundError('Could not locate prior_q.npy; pass prior_s_input explicitly.')


def _config_complete(root: Path, config_name: str, count: int, batch_size: int) -> bool:
    bdir = root / 'configs' / config_name / 'batches'
    for s in range(0, count, batch_size):
        if (
            not (bdir / f'batch_{s:06d}.jsonl').exists()
            or not (bdir / f'batch_{s:06d}.timing.json').exists()
        ):
            return False
    return True


def prepare_div_ablation_run(
    output,
    *,
    attention_input: str = '',
    projected_cache_input: str = '',
    prior_s_input: str = '',
    merged_model_input: str = '',
    base_input: str = '',
    prepared_input: str = '',
    top_k: int = 64,
    batch_size: int = 8,
    run_preflight: bool = True,
    use_gpu_selection: bool = True,
) -> dict:
    """Validate caches, compute L15_priortr_s & L17_last MAP Eq.(4) selections for K0 in {48, 56}."""
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (
        (root / 'run.json').exists()
        and (root / 'execution.json').exists()
        and (root / 'div_ablation_stats.json').exists()
    ):
        run = read_json(root / 'run.json')
        if (
            run.get('configs') == list(CONFIG_NAMES)
            and int(run.get('k', -1)) == int(top_k)
            and int(run.get('batch_size', -1)) == int(batch_size)
        ):
            return read_json(root / 'div_ablation_stats.json')

    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.inputs import prepare_test_inputs
    from internvl_analysis.runtime import find_cache
    from internvl_benchmark.cache import CacheReader
    from internvl_bias_swap.selection import compute_priortr_s_last, compute_topk_selection
    from internvl_topk_benchmark.data import align_rows, find_export, open_export
    from internvl_topk_benchmark.runtime import _model_for_export

    reader = open_export(find_export(attention_input))
    measurement = reader.metadata['measurement']
    cache = validate_analysis_cache(
        find_cache(projected_cache_input),
        model_identity=measurement['model']['base'],
    )
    if cache_identity(cache) != measurement['cache']:
        raise ValueError('Cache identity differs from prompt attention export')

    artifact, artifacts = _model_for_export(
        reader, root, merged_model_input, base_input, prepared_input
    )
    rows = prepare_test_inputs(artifacts, cache)
    align_rows(rows, reader.samples)

    prior_path = resolve_prior_s_path(prior_s_input)
    prior_all = np.load(prior_path, mmap_mode='r')
    frame_indices = np.array([int(r['feature_index']) for r in rows], dtype=np.int64)

    # Extract L15 & L17 P_last (N, 1536)
    p_l15 = np.asarray(reader.array[:, 15, :], dtype=np.float32)
    p_l17 = np.asarray(reader.array[:, 17, :], dtype=np.float32)
    if prior_all.ndim == 3 and prior_all.shape[0] == p_l15.shape[0]:
        q_l15 = np.asarray(prior_all[:, 15, :], dtype=np.float32)
    elif prior_all.ndim == 3:
        q_l15 = np.asarray(prior_all[frame_indices, 15, :], dtype=np.float32)
    else:
        raise ValueError(f'Unexpected prior_q.npy shape: {prior_all.shape}')

    scores_l15 = compute_priortr_s_last(q_l15, p_l15)
    scores_l17 = p_l17

    cache_reader = CacheReader(cache)
    selections: dict[str, np.ndarray] = {}
    specs = [
        ('L15_priortr_s_div64_k48', scores_l15, 48),
        ('L15_priortr_s_div64_k56', scores_l15, 56),
        ('L17_last_div64_k48', scores_l17, 48),
        ('L17_last_div64_k56', scores_l17, 56),
    ]
    for cname, sc, k0 in specs:
        sel = select_diversity_all(
            sc,
            frame_indices,
            cache_reader,
            k=int(top_k),
            k0=k0,
            desc=cname,
            use_gpu=use_gpu_selection,
        )
        selections[cname] = sel
        cdir = root / 'configs' / cname
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / 'selection.npy', sel)

    top64_l15 = compute_topk_selection(scores_l15, k=int(top_k))
    top64_l17 = compute_topk_selection(scores_l17, k=int(top_k))

    def _mean_overlap(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) == 0:
            return 0.0
        return round(
            float(np.mean([len(set(x.tolist()).intersection(y.tolist())) for x, y in zip(a, b)])),
            3,
        )

    stats = dict(
        count=len(rows),
        k=int(top_k),
        k0_values=[48, 56],
        prior_path=str(prior_path),
        mean_overlap_vs_top64={
            'L15_priortr_s_div64_k48': _mean_overlap(top64_l15, selections['L15_priortr_s_div64_k48']),
            'L15_priortr_s_div64_k56': _mean_overlap(top64_l15, selections['L15_priortr_s_div64_k56']),
            'L17_last_div64_k48': _mean_overlap(top64_l17, selections['L17_last_div64_k48']),
            'L17_last_div64_k56': _mean_overlap(top64_l17, selections['L17_last_div64_k56']),
        },
    )

    atomic_jsonl(root / 'inputs.jsonl', rows)
    atomic_json(root / 'execution.json', dict(model_dir=artifact['path'], cache_receipt=cache))
    atomic_json(
        root / 'run.json',
        dict(
            schema='internvl-div-ablation-v1',
            configs=list(CONFIG_NAMES),
            k=int(top_k),
            k0_values=[48, 56],
            batch_size=int(batch_size),
            count=len(rows),
            run_preflight=bool(run_preflight),
        ),
    )
    atomic_json(root / 'div_ablation_stats.json', stats)
    return stats


def _launch_gpu_workers(root: Path, gpu_pending: dict[int, list[str]], count: int, attempt: str):
    from tqdm.auto import tqdm

    go_file = root / 'go.json'
    go_file.unlink(missing_ok=True)
    source_root = str(Path(__file__).resolve().parent.parent)
    procs = {}

    for rank, cfgs in sorted(gpu_pending.items()):
        if not cfgs:
            continue
        sp = root / f'status_rank{rank}.json'
        sp.unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
        env['PYTHONPATH'] = os.pathsep.join(
            [source_root] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
        )
        log_path = root / f'worker_rank{rank}.log'
        handle = log_path.open('a', encoding='utf-8')
        proc = subprocess.Popen(
            [
                sys.executable,
                '-m',
                'internvl_div_ablation.worker',
                '--root',
                str(root),
                '--rank',
                str(rank),
                '--configs',
                ','.join(cfgs),
                '--attempt',
                attempt,
            ],
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        r_total = count * len(cfgs)
        procs[rank] = (proc, handle, log_path, cfgs, r_total)
        _PROCESSES[proc.pid] = proc

    bars = {}
    total_bar = None
    try:
        total_samples = sum(r_total for _, _, _, _, r_total in procs.values())
        for pos, (rank, (_, _, _, cfgs, r_total)) in enumerate(sorted(procs.items())):
            label = 'L15_div(k48+k56)' if rank == 0 else 'L17_div(k48+k56)'
            bars[rank] = tqdm(total=r_total, desc=f'GPU {rank} ({label})', unit='sample', position=pos)
            bars[rank].set_postfix(stage='loading_model')
        total_bar = tqdm(total=total_samples, desc='Total', unit='sample', position=len(procs))

        go_sent = False
        while True:
            states = {}
            all_done = True
            total_done = 0
            for rank, (proc, _h, log_path, cfgs, r_total) in procs.items():
                sp = root / f'status_rank{rank}.json'
                st = read_json(sp) if sp.exists() else {}
                rc = proc.poll()
                state_val = st.get('state', 'starting')
                states[rank] = state_val
                if state_val == 'failed' or (rc is not None and (rc != 0 or state_val != 'done')):
                    raise RuntimeError(
                        f'Worker rank {rank} ({cfgs}) failed rc={rc} (see {log_path}): {st.get("error")}'
                    )
                done_r = int(st.get('processed', 0))
                if state_val == 'done':
                    done_r = max(done_r, r_total)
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
        for rank, (proc, handle, _lp, _cfgs, _rt) in procs.items():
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
    stats = read_json(root / 'div_ablation_stats.json') if (root / 'div_ablation_stats.json').exists() else {}

    summary_rows = []
    for cname in run['configs']:
        cdir = root / 'configs' / cname
        bdir = cdir / 'batches'
        preds = []
        elapsed_s = 0.0
        for s in range(0, count, batch_size):
            preds.extend(read_jsonl(bdir / f'batch_{s:06d}.jsonl'))
            elapsed_s += float(read_json(bdir / f'batch_{s:06d}.timing.json').get('elapsed_s', 0.0))
        preds.sort(key=lambda r: int(r['eval_id']))
        if len(preds) != count:
            raise ValueError(f'{cname}: expected {count} predictions, got {len(preds)}')

        atomic_jsonl(cdir / 'predictions.jsonl', preds)
        scores = score_fn(preds, count)
        metrics = (
            scores['metrics']
            if isinstance(scores, dict) and isinstance(scores.get('metrics'), dict)
            else scores
        )
        row = dict(
            name=cname,
            k=k,
            count=count,
            elapsed_s=round(elapsed_s, 2),
            **{mk: float(mv) for mk, mv in metrics.items() if isinstance(mv, (int, float))},
        )
        summary_rows.append(row)

    summary = dict(schema=run['schema'], k=k, count=count, stats=stats, results=summary_rows)
    summary_json = root / 'div_ablation_summary.json'
    atomic_json(summary_json, summary)

    summary_csv = root / 'div_ablation_summary.csv'
    if summary_rows:
        with summary_csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            for r in summary_rows:
                writer.writerow(r)

    zip_path = root / 'div_ablation_results.zip'
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ('run.json', 'div_ablation_stats.json', 'div_ablation_summary.json', 'div_ablation_summary.csv'):
            p = root / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        for cname in run['configs']:
            p = root / 'configs' / cname / 'predictions.jsonl'
            if p.is_file():
                zf.write(p, arcname=f'configs/{cname}/predictions.jsonl')
        for pf in sorted(root.glob('preflight_rank*.json')):
            zf.write(pf, arcname=pf.name)

    return dict(
        summary=summary,
        summary_json=str(summary_json),
        summary_csv=str(summary_csv),
        zip_path=str(zip_path),
    )


def run_benchmark(output) -> dict:
    """Run GPU0=(L15 k48->k56) & GPU1=(L17 k48->k56) in parallel + COCO metrics & ZIP."""
    root = Path(output).resolve()
    run = read_json(root / 'run.json')
    count = int(run['count'])
    batch_size = int(run['batch_size'])

    gpu_pending = {
        rank: [c for c in cfgs if not _config_complete(root, c, count, batch_size)]
        for rank, cfgs in GPU_ASSIGNMENTS.items()
    }
    if any(gpu_pending.values()):
        attempt = uuid.uuid4().hex[:8]
        _launch_gpu_workers(root, gpu_pending, count, attempt)

    print('[report] Scoring COCO metrics & building ZIP...', flush=True)
    return build_report(root)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_div_ablation.py -v`
Expected: `6 passed`

---

### Task 4: Kaggle T4×2 Notebook (`kaggle_internvl_div_ablation_benchmark.ipynb`) + AST Test

**Files:**
- Create: `notebooks/kaggle_internvl_div_ablation_benchmark.ipynb`
- Modify: `tests/test_div_ablation.py`

- [ ] **Step 1: Add notebook AST test to `tests/test_div_ablation.py`**

Append to `tests/test_div_ablation.py`:
```python
import ast
import json
from pathlib import Path


def test_div_ablation_notebook_valid_ast():
    nb_path = Path('notebooks/kaggle_internvl_div_ablation_benchmark.ipynb')
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding='utf-8'))
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code_cells) >= 4
    full_src = '\n'.join(''.join(c['source']) for c in code_cells)
    assert 'prepare_div_ablation_run' in full_src
    assert 'run_benchmark' in full_src
    for c in code_cells:
        src = ''.join(line for line in c['source'] if not line.lstrip().startswith('!'))
        ast.parse(src)
```

- [ ] **Step 2: Create `notebooks/kaggle_internvl_div_ablation_benchmark.ipynb`**

5 clean cells (Save & Run All ready):
1. Markdown header explaining GPU 0 (`L15_priortr_s_div64_k48` $\rightarrow$ `L15_priortr_s_div64_k56`) & GPU 1 (`L17_last_div64_k48` $\rightarrow$ `L17_last_div64_k56`).
2. Clone/update `https://github.com/huyvanzzz/Log_Metrics.git` (branch `internvl2-5-2b-benchmark`) and install requirements (`internvl_benchmark/requirements.txt`, `internvl_div_ablation/requirements.txt`).
3. Configuration cell (`OUTPUT_DIR = '/kaggle/working/div_ablation_run'`, `PRIOR_S_INPUT = '/kaggle/input/datasets/huynguyn12123/prior-s/prior_q.npy'`, `TOP_K = 64`, `BATCH_SIZE = 8`, `RUN_PREFLIGHT = True`).
4. Run `prepare_div_ablation_run(...)` and print `div_ablation_stats.json`.
5. Run `run_benchmark(OUTPUT_DIR)` and display `div_ablation_summary.csv` via `pandas`.

- [ ] **Step 3: Run full test suite & `py_compile`**

Run:
```powershell
D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m py_compile internvl_div_ablation/__init__.py internvl_div_ablation/selection.py internvl_div_ablation/worker.py internvl_div_ablation/runtime.py
D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_div_ablation.py -v
```
Expected: `py_compile` exit 0, `7 passed`.
