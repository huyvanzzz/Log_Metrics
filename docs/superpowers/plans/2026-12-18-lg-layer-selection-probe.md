# Local + Global Teacher Layer Selection Probe (`G1: V-Sink Norm` & `G2: 1st-PCA`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a fast, CPU-only, zero-GPU-hour diagnostic package (`internvl_lg_probe/`), unit tests (`tests/test_lg_probe.py`), and Kaggle notebook (`notebooks/kaggle_internvl_lg_layer_probe.ipynb`) to evaluate `G1` (`Pre-LLM V-sink Norm` & `Outlier > μ + 2σ`) and `G2` (`Pre-LLM 1st-PCA Structure`, StepVAR Eq. 2–3) paired with `Local` (`KL(P||Q)`, `JS(P||Q)`, and optional `JS(P||P_ref)`) across all 24 layers on `16,817` DriveLM test samples, without modifying any existing/legacy package.

**Architecture:** A standalone package `internvl_lg_probe/` reads existing Kaggle caches (`projected.npy` from `cache-internvl`, `attention.npy`, `prior_q.npy`, and optional `ref_attention.npy`). For each of the 189 unique frames, `metrics.py` computes three model-agnostic pre-LLM global token-importance vectors (`g1_norm`, `g1_outlier`, `g2_pca`) once in FP32. For all `16,817` samples in chunks, `runtime.py` computes 24-layer `Local` (`KL(P||Q)`, `JS(P||Q)`, optional `JS(P||P_ref)`) and `Global` (`sum_i P_i^(l) * g_i`) curves, applies parameter-free per-sample min-max normalization and geometric fusion (`argmax_l norm_local * norm_global`), prints the exact 24-layer Histograms (`ALL`, `WITH_COORDS`, `NO_CAM_TAG`), and saves `lg_probe_summary.json` + `lg_probe_curves.csv`.

**Architecture Diagram:**

```mermaid
graph TD
    subgraph "Existing Read-Only Kaggle Caches"
        A1[projected.npy: 189 frames x 1536 x 2048]
        A2[attention.npy: 16817 x 24 x 1536]
        A3[prior_q.npy: 16817 x 24 x 1536]
        A4[Optional ref_attention.npy: 189 x 24 x 1536]
    end

    subgraph "internvl_lg_probe/metrics.py"
        B1[Per-Frame Pre-LLM Global Scores<br/>G1a: L2 Norm<br/>G1b: Outlier > mean + 2*std<br/>G2: 1st-PCA via Power Iteration]
        B2[Per-Sample 24-Layer Curves<br/>Local: KL / JS<br/>Global: sum P * g]
        B3[Parameter-Free Fusion<br/>l* = argmax norm_Local * norm_Global]
    end

    subgraph "Outputs (CPU ~1-2 min)"
        C1[24-Layer Mean Curves Table]
        C2[24-Layer Histograms: ALL / WITH_COORDS / NO_CAM_TAG]
        C3[lg_probe_summary.json & lg_probe_curves.csv]
    end

    A1 --> B1
    B1 --> B2
    A2 --> B2
    A3 --> B2
    A4 -.-> B2
    B2 --> B3
    B3 --> C1
    B3 --> C2
    B3 --> C3
```

**Tech Stack:** Python 3.10+, NumPy, `tqdm`, `pytest` (zero PyTorch/GPU required).

> [!IMPORTANT]
> **Strict Non-Modification Constraint:**
> Do NOT modify any existing/legacy package (`internvl_benchmark/`, `internvl_lora/`, `internvl_analysis/`, `internvl_topk_benchmark/`, `internvl_sum24/`, `internvl_router/`, `internvl_bias_swap/`, `internvl_map_qcts/`, `internvl_div_ablation/`, `internvl_drivelm_val/`, `.gitignore`, `json/`, `router/`).

---

### Task 1: Core Pre-LLM Global & Local Metrics (`internvl_lg_probe/metrics.py`) + Unit Tests

**Files:**
- Create: `internvl_lg_probe/__init__.py`
- Create: `internvl_lg_probe/metrics.py`
- Create: `tests/test_lg_probe.py`

- [ ] **Step 1: Write failing unit tests in `tests/test_lg_probe.py`**

```python
from __future__ import annotations

import numpy as np
import pytest

from internvl_lg_probe.metrics import (
    compute_frame_global_scores,
    compute_local_divergences,
    fuse_local_global,
    histogram_24_layers,
    minmax_per_sample,
)


def test_compute_frame_global_scores_g1_and_g2():
    rng = np.random.default_rng(0)
    # 64 normal tokens (norm ~ 1) + 2 high-norm V-sink outliers (norm ~ 20)
    v = rng.standard_normal((66, 32)).astype(np.float32)
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    v[0] *= 20.0
    v[1] *= 20.0

    scores = compute_frame_global_scores(v, pca_iters=10)
    assert set(scores.keys()) == {'g1_norm', 'g1_outlier', 'g2_pca'}
    for k, arr in scores.items():
        assert arr.shape == (66,) and arr.dtype == np.float32
        assert np.isfinite(arr).all() and (arr >= 0).all()

    # Outlier mask must flag the 2 high-norm tokens
    assert scores['g1_outlier'][0] == 1.0 and scores['g1_outlier'][1] == 1.0
    assert scores['g1_outlier'][2:].sum() == 0.0

    # G2 (1st-PCA via power iteration) must match exact SVD 1st right singular vector
    vc = v - v.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(vc, full_matrices=False)
    exact_pca = np.abs(vc @ vt[0])
    np.testing.assert_allclose(scores['g2_pca'], exact_pca, rtol=1e-3, atol=1e-3)


def test_compute_local_divergences_and_fusion():
    # 2 samples, 4 layers, 8 tokens
    p = np.full((2, 4, 8), 1.0 / 8.0, dtype=np.float32)
    q = np.full((2, 4, 8), 1.0 / 8.0, dtype=np.float32)
    # Make layer 2 peaked on token 0, layer 3 peaked on token 1
    p[:, 2, :] = np.array([0.86, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float32)
    p[:, 3, :] = np.array([0.02, 0.86, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float32)

    kl, js = compute_local_divergences(p, q)
    assert kl.shape == (2, 4) and js.shape == (2, 4)
    assert np.allclose(kl[:, 0], 0.0, atol=1e-5)
    assert kl[0, 2] > 1.0 and js[0, 2] > 0.2

    # Global score favors layer 3 over layer 2
    g = np.array([[0.1, 0.1, 0.2, 0.9], [0.1, 0.1, 0.2, 0.9]], dtype=np.float32)
    l_star = fuse_local_global(kl, g)
    assert l_star.tolist() == [3, 3]


def test_histogram_24_layers():
    l_star = np.array([16, 17, 17, 17], dtype=np.int64)
    is_coord = np.array([True, True, False, False], dtype=bool)
    hist = histogram_24_layers(l_star, is_coord, num_layers=24)
    assert hist['count'] == 4
    assert hist['layers'][17]['all'] == 3
    assert hist['layers'][17]['with_coords'] == 1
    assert hist['layers'][17]['no_cam_tag'] == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_lg_probe.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'internvl_lg_probe'`

- [ ] **Step 3: Create `internvl_lg_probe/metrics.py` and `internvl_lg_probe/__init__.py`**

Create `internvl_lg_probe/metrics.py`:
```python
"""Pre-LLM Global (G1: V-sink Norm / Outlier, G2: 1st-PCA) & Local (KL/JS) layer-selection metrics."""

from __future__ import annotations

import numpy as np

EPS = 1e-10


def compute_frame_global_scores(
    visual_embeds: np.ndarray,
    *,
    outlier_z: float = 2.0,
    pca_iters: int = 10,
) -> dict[str, np.ndarray]:
    """Compute model-agnostic pre-LLM global token scores on raw visual_embeds (V, D).

    Returns dict with FP32 1D arrays of shape (V,):
      - `g1_norm`: L2 norm ||v_i||_2 (When Sinks Help or Hurt, ECCV 2026)
      - `g1_outlier`: binary indicator 1[||v_i||_2 > mean + outlier_z * std]
      - `g2_pca`: |v_centered_i . u_1| where u_1 is 1st PC via deterministic Power Iteration (StepVAR, ICMR 2026)
    """
    v = np.asarray(visual_embeds, dtype=np.float32)
    if v.ndim != 2:
        v = v.reshape(-1, v.shape[-1])
    num_tokens, dim = v.shape

    norms = np.linalg.norm(v, axis=-1).astype(np.float32)
    thresh = float(norms.mean() + outlier_z * norms.std())
    outlier = (norms > thresh).astype(np.float32)

    vc = v - v.mean(axis=0, keepdims=True)
    # Deterministic initialization for reproducible 1st principal component
    rng = np.random.default_rng(0)
    u = rng.standard_normal(dim).astype(np.float32)
    u /= float(np.linalg.norm(u)) + EPS
    for _ in range(int(pca_iters)):
        w = vc.T @ (vc @ u)
        wn = float(np.linalg.norm(w))
        if wn <= EPS:
            break
        u = (w / wn).astype(np.float32)
    pca_score = np.abs(vc @ u).astype(np.float32)

    return dict(g1_norm=norms, g1_outlier=outlier, g2_pca=pca_score)


def compute_local_divergences(
    p_raw: np.ndarray,
    q_raw: np.ndarray,
    *,
    eps: float = EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute KL(P_hat || Q_hat) and JS(P_hat || Q_hat) on shape (..., V)."""
    p = np.asarray(p_raw, dtype=np.float32)
    q = np.asarray(q_raw, dtype=np.float32)
    p_hat = p / (p.sum(axis=-1, keepdims=True) + eps)
    q_hat = q / (q.sum(axis=-1, keepdims=True) + eps)
    kl = np.sum(p_hat * np.log((p_hat + eps) / (q_hat + eps)), axis=-1).astype(np.float32)
    m = 0.5 * (p_hat + q_hat)
    js = (
        0.5 * np.sum(p_hat * np.log((p_hat + eps) / (m + eps)), axis=-1)
        + 0.5 * np.sum(q_hat * np.log((q_hat + eps) / (m + eps)), axis=-1)
    ).astype(np.float32)
    return kl, js


def minmax_per_sample(x: np.ndarray, *, eps: float = EPS) -> np.ndarray:
    """Min-max normalize each sample's L-layer curve (N, L) into [0, 1]."""
    arr = np.asarray(x, dtype=np.float32)
    mn = arr.min(axis=1, keepdims=True)
    mx = arr.max(axis=1, keepdims=True)
    return ((arr - mn) / (mx - mn + eps)).astype(np.float32)


def fuse_local_global(local_scores: np.ndarray, global_scores: np.ndarray) -> np.ndarray:
    """Parameter-free geometric fusion: argmax_l (minmax(local) * minmax(global))."""
    nl = minmax_per_sample(local_scores)
    ng = minmax_per_sample(global_scores)
    return np.argmax(nl * ng, axis=1).astype(np.int64)


def histogram_24_layers(
    l_star: np.ndarray,
    is_coord: np.ndarray,
    *,
    num_layers: int = 24,
) -> dict:
    """Build exact 24-layer histogram dictionary (ALL, WITH_COORDS, NO_CAM_TAG)."""
    ls = np.asarray(l_star, dtype=np.int64)
    ic = np.asarray(is_coord, dtype=bool)
    n = int(len(ls))
    layers = {}
    for l in range(num_layers):
        c_all = int((ls == l).sum())
        c_w = int((ls[ic] == l).sum())
        c_n = int((ls[~ic] == l).sum())
        layers[l] = dict(
            all=c_all,
            pct=round(100.0 * c_all / max(1, n), 2),
            with_coords=c_w,
            no_cam_tag=c_n,
        )
    return dict(
        count=n,
        mean_l_star=round(float(ls.mean()), 3) if n else 0.0,
        median_l_star=round(float(np.median(ls)), 1) if n else 0.0,
        layers=layers,
    )
```

Create `internvl_lg_probe/__init__.py`:
```python
"""CPU-only 24-layer Local+Global teacher selection probe (G1: V-sink Norm, G2: 1st-PCA)."""
from .metrics import (
    compute_frame_global_scores,
    compute_local_divergences,
    fuse_local_global,
    histogram_24_layers,
    minmax_per_sample,
)

__all__ = [
    'compute_frame_global_scores',
    'compute_local_divergences',
    'fuse_local_global',
    'histogram_24_layers',
    'minmax_per_sample',
]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_lg_probe.py -v`
Expected: `3 passed`

---

### Task 2: Probe Runner (`internvl_lg_probe/runtime.py`) + Kaggle Notebook (`notebooks/kaggle_internvl_lg_layer_probe.ipynb`)

**Files:**
- Create: `internvl_lg_probe/runtime.py`
- Modify: `internvl_lg_probe/__init__.py`
- Create: `notebooks/kaggle_internvl_lg_layer_probe.ipynb`
- Modify: `tests/test_lg_probe.py`

- [ ] **Step 1: Implement `internvl_lg_probe/runtime.py`**

`run_lg_probe(output, *, priortr_export_input='', attention_input='', projected_cache_input='', ref_attention_input='', outlier_z=2.0, pca_iters=10, chunk_size=1024)`:
1. Opens `attention.npy` (`find_export`), `prior_q.npy` (`find_priortr_prior_q`), and `projected.npy` (`CacheReader(validate_analysis_cache(find_cache(...)))`).
2. Loads `frame_indices` and `questions` directly from `reader.samples` (zero model loading needed!).
3. Computes `g1_norm`, `g1_outlier`, `g2_pca` once per unique frame (`189` frames, ~5 seconds on CPU).
4. Streams `attention.npy` and `prior_q.npy` in `chunk_size=1024` batches to compute:
   - `kl_pq`, `js_pq` (and `js_pref` if `ref_attention_input` is provided)
   - `g1_norm_curve`, `g1_outlier_curve`, `g2_pca_curve` (`sum_i P_hat_i * g_i`)
5. Computes 24-layer Histograms (`ALL`, `WITH_COORDS`, `NO_CAM_TAG`) for:
   - Pure Local: `KL(P||Q)`, `JS(P||Q)` (and `JS(P||P_ref)` if provided)
   - Dual `KL(P||Q) × {G1_norm, G1_outlier, G2_pca}`
   - Dual `JS(P||Q) × {G1_norm, G1_outlier, G2_pca}`
   - (Optional) Dual `JS(P||P_ref) × {G1_norm, G1_outlier, G2_pca}`
6. Prints clean formatted tables (24-layer mean curves + every 24-layer Histogram) and saves `lg_probe_summary.json` + `lg_probe_curves.csv`.

- [ ] **Step 2: Create `notebooks/kaggle_internvl_lg_layer_probe.ipynb`**

4 super-lightweight CPU cells (`Save & Run All` ready, **no GPU needed**, runs in ~1–2 minutes):
1. Markdown header explaining G1 (`Pre-LLM V-sink Norm` & `Outlier > μ+2σ`) and G2 (`Pre-LLM 1st-PCA`).
2. Pull repo (`internvl2-5-2b-benchmark`) and add to `sys.path` (no heavy pip install needed!).
3. Config cell (`OUTPUT`, `PRIORTR_EXPORT_INPUT = '/kaggle/input/datasets/huynguyn12123/prior-s/prior_q.npy'`, `PROJECTED_CACHE_INPUT = '/kaggle/input/datasets/huynguyn12123/cache-internvl'`, `PROMPT_ATTENTION_INPUT = ''`, `REF_ATTENTION_INPUT = ''`).
4. Call `run_lg_probe(...)` and display `lg_probe_curves.csv` + download links.

- [ ] **Step 3: Add notebook AST test to `tests/test_lg_probe.py` and run full verification**

Run:
```powershell
D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m py_compile internvl_lg_probe/__init__.py internvl_lg_probe/metrics.py internvl_lg_probe/runtime.py
D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_lg_probe.py -v
```
Expected: `py_compile` exit 0, all tests pass, zero tracked/legacy files modified.
