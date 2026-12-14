# Per-Head Attention & Localization Analysis Implementation Plan (Verified v2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an isolated, single-notebook per-head attention analysis package (`internvl_head_analysis/`) for `OpenGVLab/InternVL2_5-2B` (24 layers × 16 heads, 8 GQA KV-head pairs) on 6-camera DriveLM nuScenes, measuring 4 metric groups (`Visual Mass`, `Token & Spatial Entropy`, `Cross-Sample Positional Bias & KL(P || Q)`, `Localization: PeakAcc / In-BBox Energy / BBox Lift`) across `Q`, `P_last`, and `P_mean`, plus interactive per-head visual inspection — with **zero modifications** to any existing repository file.

**Architecture:** One prefill forward pass per unique sample extracts exact FP32 post-RoPE per-head visual attention `[B, L, 16, 1536]` for all three query types (`Q` at `img_end+1` pure `\n`, `P_last` at `len-1`, `P_mean` over `img_end:len`) without averaging across heads. Streaming split accumulators compute all 4 metric groups on the fly (keeping VRAM low and avoiding giant raw per-head dumps), export `run_config.json`, `selected_splits.json`, `head_metrics.json`, `head_ranking.json`, `head_arrays.npz`, 9 summary `(L × 16)` PNGs, and `head_analysis_results.zip`. `HeadAnalysisSession.inspect_sample(sample_index)` reuses the loaded model and ranking to render raw `2×3` GT-bbox images, `4×4` 16-head grids for any chosen `INSPECT_LAYER`, and enlarged Top-4 Localization vs Top-4 Bias/Sink head comparisons.

**Architecture Diagram:**

```mermaid
graph TD
    subgraph "Read-Only Existing Modules (Zero Edits)"
        A1[internvl_analysis: cache / checkpoint / inputs / runtime.find_cache]
        A2[internvl_analysis.localization: _geometry / _center / _inside / bbox_contains_grid_center]
        A3[internvl_benchmark: adapter / artifacts / cache / store]
        A4[internvl_priortr_vis: priortr.ImageResolver & plotting.build_2x3_composite / plot_raw_sample]
        D1[data/drivelm_attention_v1/localization_*.jsonl]
    end

    subgraph "New Isolated Package: internvl_head_analysis/"
        C[config.py] --> DATA[data.py: Disjoint Camera-Balanced Splits & Query Anchors]
        D1 --> DATA
        A1 --> RT[runtime.py: HeadAnalysisSession & execute_head_analysis]
        A3 --> RT
        DATA --> RT
        RT --> COL[collector.py: PerHeadAttentionObserver FP32]
        COL --> MET[metrics.py: SplitAccumulator, SpatialEntropy, BBox, Ranking]
        A2 --> MET
        MET --> PLT[plotting.py: 9 Summary PNGs & 3 Interactive Inspectors]
        A4 --> PLT
        RT --> OUT[Outputs: JSON, NPZ, 9 PNGs, head_analysis_results.zip]
    end

    subgraph "Kaggle Notebook (Method A — 1 GPU T4)"
        NB[notebooks/kaggle_internvl_head_analysis.ipynb] --> RT
        NB --> PLT
    end
```

**Tech Stack:** Python 3.10+, PyTorch (Kaggle CUDA, preserved via pip constraints), NumPy, SciPy (`scipy.ndimage.label` 8-connected components), Matplotlib, Pillow, `transformers==4.46.3`, `peft==0.13.2`, `pytest` (CPU unit tests in scratch venv).

---

### Pre-Implementation Audit Fixes Baked Into This Plan

1. **Dead visual head (`visual_mass <= 1e-12`) math guard:** Prevents `0 * log(eps) = 0` from falsely scoring a zero-visual-mass head as `token_entropy = 0.0` (ultra-sharp) or `positional_bias = 1.0` (extreme sink). Falls back to uniform `1/1536` (`token_entropy = 1.0`, `positional_bias = 0.0`) and records `zero_mass_count`.
2. **`NaN`-safe head ranking:** All sort keys in `rank_heads` coerce non-finite values safely so ranking never breaks on small/edge-case runs.
3. **No global `matplotlib.use('Agg')` in `plotting.py`:** Preserves Kaggle Jupyter inline `plt.show()` in Cell 5; headless `Agg` backend is configured only inside `tests/test_head_analysis.py`.
4. **Cross-split consistency figure (`09_cross_split_consistency.png`):** Quantifies Pearson $r$ across `with_coords`, `without_coords`, and `random_test` for `Visual Mass`, `Token Entropy`, and `Positional Bias`.
5. **Clamped `top_k` in `plot_top_vs_bias_heads`:** Safely handles small layer counts without index errors.
6. **Verified Kaggle Cell 1 & Cell 2 conventions:** Preserves Kaggle CUDA `torch`/`torchvision` via temporary constraints file, auto-loads `HF_TOKEN` from `kaggle_secrets`, keeps `ADAPTER_REPO = ''` (user-configured, never guessed).
7. **Strict `eval_id` ↔ `sample_id` join verification:** Validates localization rows match `prepared_test` `sample_id` on load.
8. **Full provenance in ZIP:** Includes `run_config.json`, `selected_splits.json`, `head_metrics.json`, `head_ranking.json`, `head_arrays.npz`, and `figures/01..09.png`.

---

### Task 1: Package Scaffold, Requirements & Config (`config.py`)

**Files:**
- Create: `internvl_head_analysis/__init__.py`
- Create: `internvl_head_analysis/requirements.txt`
- Create: `internvl_head_analysis/config.py`
- Test: `tests/test_head_analysis.py`

- [ ] **Step 1: Write failing config tests in `tests/test_head_analysis.py`**

```python
import matplotlib
matplotlib.use('Agg')

import pytest

from internvl_head_analysis.config import (
    CAMERA_KEYS,
    DEFAULT_CONFIG,
    NUM_HEADS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    QUERIES,
    SPLITS,
    VISUAL_TOKENS,
    validate_config,
)


def test_default_config_validates_and_has_expected_constants():
    assert NUM_LAYERS == 24
    assert NUM_HEADS == 16
    assert NUM_KV_HEADS == 8
    assert VISUAL_TOKENS == 1536
    assert CAMERA_KEYS == ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')
    assert QUERIES == ('Q', 'P_last', 'P_mean')
    assert SPLITS == ('with_coords', 'without_coords', 'random_test')

    cfg = validate_config(dict(DEFAULT_CONFIG))
    assert cfg['layer_ids'] == list(range(24))
    assert cfg['n_with_coords'] == 300
    assert cfg['n_without_coords'] == 210
    assert cfg['n_random_test'] == 300
    assert cfg['n_spatial_entropy'] == 20


def test_validate_config_rejects_invalid_layers_and_counts():
    with pytest.raises(ValueError, match='layer_ids'):
        validate_config(dict(DEFAULT_CONFIG, layer_ids=[0, 24]))
    with pytest.raises(ValueError, match='duplicate'):
        validate_config(dict(DEFAULT_CONFIG, layer_ids=[10, 10]))
    with pytest.raises(ValueError, match='n_spatial_entropy'):
        validate_config(dict(DEFAULT_CONFIG, n_with_coords=10, n_spatial_entropy=20))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'internvl_head_analysis'`

- [ ] **Step 3: Create `internvl_head_analysis/requirements.txt`, `config.py`, and `__init__.py`**

`internvl_head_analysis/requirements.txt`:
```text
# Keep Kaggle CUDA Torch/torchvision. Isolated dependencies for internvl_head_analysis.
transformers==4.46.3
tokenizers==0.20.4
peft==0.13.2
huggingface-hub==0.36.2
sentencepiece==0.2.1
protobuf==4.25.8
einops==0.6.1
timm>=0.9.12
safetensors>=0.4.3
numpy>=1.26
scipy>=1.11
matplotlib>=3.8
Pillow>=10
tqdm>=4.66
filelock>=3.12
```

`internvl_head_analysis/config.py`:
```python
"""Configuration constants and validator for isolated per-head InternVL2.5-2B analysis."""
from __future__ import annotations

from typing import Any, Dict

CAMERA_KEYS = ('Front', 'Front-Left', 'Front-Right', 'Back', 'Back-Left', 'Back-Right')
IMAGE_TOKEN_ID = 92546
IMG_END_TOKEN_ID = 92545
VISUAL_TOKENS = 1536
TOKENS_PER_CAMERA = 256
GRID_SIZE = 16

NUM_LAYERS = 24
NUM_HEADS = 16
NUM_KV_HEADS = 8
HEADS_PER_KV = 2

QUERIES = ('Q', 'P_last', 'P_mean')
SPLITS = ('with_coords', 'without_coords', 'random_test')
EPS = 1e-10
ZERO_MASS_TOL = 1e-12
SPATIAL_ENTROPY_THRESHOLD = 0.001
DEFAULT_SEED = 42

DEFAULT_CONFIG: Dict[str, Any] = {
    'layer_ids': list(range(NUM_LAYERS)),
    'n_with_coords': 300,
    'n_without_coords': 210,
    'n_random_test': 300,
    'n_spatial_entropy': 20,
    'batch_size': 4,
    'query_chunk_size': 16,
    'seed': DEFAULT_SEED,
    'eps': EPS,
    'spatial_threshold': SPATIAL_ENTROPY_THRESHOLD,
}


def validate_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a head-analysis config dictionary."""
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(raw or {})

    layer_ids = [int(x) for x in cfg['layer_ids']]
    if not layer_ids:
        raise ValueError('layer_ids must be non-empty')
    if len(set(layer_ids)) != len(layer_ids):
        raise ValueError('layer_ids must not contain duplicate indices')
    if any(x < 0 or x >= NUM_LAYERS for x in layer_ids):
        raise ValueError(f'layer_ids values must be in [0, {NUM_LAYERS - 1}]')
    cfg['layer_ids'] = layer_ids

    for key in ('n_with_coords', 'n_without_coords', 'n_random_test', 'n_spatial_entropy'):
        val = int(cfg[key])
        if val < 1:
            raise ValueError(f'{key} must be >= 1, got {val}')
        cfg[key] = val

    if cfg['n_spatial_entropy'] > cfg['n_with_coords']:
        raise ValueError(
            f"n_spatial_entropy ({cfg['n_spatial_entropy']}) cannot exceed n_with_coords ({cfg['n_with_coords']})"
        )

    for key in ('batch_size', 'query_chunk_size'):
        val = int(cfg[key])
        if val < 1:
            raise ValueError(f'{key} must be >= 1, got {val}')
        cfg[key] = val

    cfg['seed'] = int(cfg['seed'])
    cfg['eps'] = float(cfg['eps'])
    cfg['spatial_threshold'] = float(cfg['spatial_threshold'])
    if cfg['eps'] <= 0.0:
        raise ValueError('eps must be positive')
    if cfg['spatial_threshold'] < 0.0:
        raise ValueError('spatial_threshold must be non-negative')
    return cfg
```

`internvl_head_analysis/__init__.py`:
```python
"""Isolated per-head attention and localization analysis for InternVL2.5-2B."""
from .config import (
    CAMERA_KEYS,
    DEFAULT_CONFIG,
    EPS,
    NUM_HEADS,
    NUM_KV_HEADS,
    NUM_LAYERS,
    QUERIES,
    SPLITS,
    VISUAL_TOKENS,
    validate_config,
)

__all__ = [
    'CAMERA_KEYS',
    'DEFAULT_CONFIG',
    'EPS',
    'NUM_HEADS',
    'NUM_KV_HEADS',
    'NUM_LAYERS',
    'QUERIES',
    'SPLITS',
    'VISUAL_TOKENS',
    'validate_config',
]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: 2 PASSED.

- [ ] **Step 5: Commit**

```bash
git add internvl_head_analysis/__init__.py internvl_head_analysis/requirements.txt internvl_head_analysis/config.py tests/test_head_analysis.py
git commit -m "feat(head-analysis): add isolated package scaffold and config validator"
```

---

### Task 2: Deterministic Split Selection & Query Position Enrichment (`data.py`)

**Files:**
- Create: `internvl_head_analysis/data.py`
- Test: `tests/test_head_analysis.py`

- [ ] **Step 1: Write failing tests for split selection, `sample_id` integrity & query positions**

Append to `tests/test_head_analysis.py`:
```python
from internvl_head_analysis.data import enrich_query_positions, select_analysis_splits


class _DummyTokenizer:
    def convert_tokens_to_ids(self, tok):
        return {'</img>': 92545, '<IMG_CONTEXT>': 92546}[tok]

    def decode(self, ids):
        return {100: '\n', 101: 'hello', 92545: '</img>'}.get(ids[0], 'x')


def test_enrich_query_positions_extracts_exact_anchors():
    rows = [
        {
            'eval_id': 0,
            'input_ids': [1, 92546, 92546, 92545, 100, 101, 102],
            'image_positions': [1, 2],
        }
    ]
    enriched = enrich_query_positions(rows, _DummyTokenizer())
    r = enriched[0]
    assert r['img_end'] == 3
    assert r['prior_pos'] == 4
    assert r['last_pos'] == 6
    assert r['posterior_positions'] == [3, 4, 5, 6]


def test_select_analysis_splits_disjoint_camera_balanced_and_validates_ids():
    all_rows = [{'eval_id': i, 'sample_id': f'test-{i}', 'question': f'q{i}'} for i in range(100)]
    wc_rows = [
        {
            'eval_id': i,
            'sample_id': f'test-{i}',
            'targets': [{'camera': CAMERA_KEYS[i % 6], 'bbox': [10, 10, 100, 100], 'image_size': [1600, 900]}],
        }
        for i in range(36)
    ]
    wo_rows = [
        {
            'eval_id': 36 + i,
            'sample_id': f'test-{36 + i}',
            'targets': [{'camera': CAMERA_KEYS[i % 6], 'bbox': [10, 10, 100, 100], 'image_size': [1600, 900]}],
        }
        for i in range(12)
    ]
    splits = select_analysis_splits(
        all_rows,
        wc_rows,
        wo_rows,
        n_with_coords=18,
        n_without_coords=10,
        n_random_test=20,
        n_spatial_entropy=12,
        seed=42,
    )
    assert len(splits['with_coords']) == 18
    assert len(splits['without_coords']) == 10
    assert len(splits['random_test']) == 20
    assert len(splits['spatial_entropy']) == 12
    assert set(splits['spatial_entropy']).issubset(set(splits['with_coords']))
    assert set(splits['random_test']).isdisjoint(set(splits['with_coords']))
    assert set(splits['random_test']).isdisjoint(set(splits['without_coords']))

    wc_cam = {r['eval_id']: r['targets'][0]['camera'] for r in wc_rows}
    counts = {c: 0 for c in CAMERA_KEYS}
    for eid in splits['spatial_entropy']:
        counts[wc_cam[eid]] += 1
    assert all(v == 2 for v in counts.values())

    # Mismatched sample_id must raise ValueError
    bad_wc = [dict(wc_rows[0], sample_id='wrong-id')]
    with pytest.raises(ValueError, match='sample_id mismatch'):
        select_analysis_splits(all_rows, bad_wc, wo_rows, n_with_coords=1, n_without_coords=1, n_random_test=1, n_spatial_entropy=1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'internvl_head_analysis.data'`

- [ ] **Step 3: Implement `internvl_head_analysis/data.py`**

```python
"""Deterministic split selection and verified query-position enrichment."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .config import CAMERA_KEYS, DEFAULT_SEED, IMG_END_TOKEN_ID


def enrich_query_positions(rows: Sequence[dict], tokenizer) -> List[dict]:
    """Attach verified img_end (</img>), prior_pos ('\\n'), last_pos, and posterior_positions (img_end:)."""
    if tokenizer.convert_tokens_to_ids('</img>') != IMG_END_TOKEN_ID:
        raise ValueError('Unexpected </img> token ID')
    enriched: List[dict] = []
    for row in rows:
        ids = row['input_ids']
        img_positions = row['image_positions']
        if not img_positions:
            raise ValueError(f"Row {row.get('eval_id')}: empty image_positions")
        img_end = int(img_positions[-1]) + 1
        if img_end >= len(ids) or int(ids[img_end]) != IMG_END_TOKEN_ID:
            raise ValueError(f"Row {row.get('eval_id')}: expected </img> at {img_end}")
        prior_pos = img_end + 1
        if prior_pos >= len(ids) or tokenizer.decode([int(ids[prior_pos])]) != '\n':
            actual = tokenizer.decode([int(ids[prior_pos])]) if prior_pos < len(ids) else None
            raise ValueError(
                f"Row {row.get('eval_id')}: expected pure newline at img_end + 1 ({prior_pos}), got {actual!r}"
            )
        last_pos = len(ids) - 1
        posterior_positions = list(range(img_end, len(ids)))
        enriched.append(
            dict(
                row,
                img_end=img_end,
                prior_pos=prior_pos,
                last_pos=last_pos,
                posterior_positions=posterior_positions,
            )
        )
    return enriched


def _round_robin_by_camera(rows: Sequence[dict], count: int) -> List[int]:
    """Deterministically pick `count` eval_ids balanced across the 6 canonical cameras."""
    by_cam: Dict[str, List[int]] = {cam: [] for cam in CAMERA_KEYS}
    fallback: List[int] = []
    for row in sorted(rows, key=lambda r: int(r['eval_id'])):
        targets = row.get('targets') or []
        cam = targets[0].get('camera') if targets else None
        eid = int(row['eval_id'])
        if cam in by_cam:
            by_cam[cam].append(eid)
        else:
            fallback.append(eid)

    picked: List[int] = []
    cursors = {cam: 0 for cam in CAMERA_KEYS}
    while len(picked) < count:
        progressed = False
        for cam in CAMERA_KEYS:
            idx = cursors[cam]
            if idx < len(by_cam[cam]):
                picked.append(by_cam[cam][idx])
                cursors[cam] += 1
                progressed = True
                if len(picked) >= count:
                    break
        if not progressed:
            break
    if len(picked) < count and fallback:
        picked.extend(fallback[: count - len(picked)])
    return picked


def _validate_subset_alignment(subset_rows: Sequence[dict], sample_id_by_eval: Dict[int, str], name: str) -> List[dict]:
    valid: List[dict] = []
    for row in subset_rows:
        eid = int(row['eval_id'])
        if eid not in sample_id_by_eval:
            raise ValueError(f'{name}: eval_id {eid} missing from prepared test rows')
        if str(row.get('sample_id', '')) != sample_id_by_eval[eid]:
            raise ValueError(
                f"{name}: sample_id mismatch at eval_id={eid} ({row.get('sample_id')!r} != {sample_id_by_eval[eid]!r})"
            )
        valid.append(row)
    return valid


def select_analysis_splits(
    all_rows: Sequence[dict],
    with_coords_rows: Sequence[dict],
    without_coords_rows: Sequence[dict],
    *,
    n_with_coords: int = 300,
    n_without_coords: int = 210,
    n_random_test: int = 300,
    n_spatial_entropy: int = 20,
    seed: int = DEFAULT_SEED,
) -> Dict[str, List[int]]:
    """Select deterministic eval_id lists for with_coords, without_coords, random_test, and spatial_entropy."""
    sample_id_by_eval = {int(r['eval_id']): str(r['sample_id']) for r in all_rows}

    wc_filtered = _validate_subset_alignment(with_coords_rows, sample_id_by_eval, 'with_coords')
    wo_filtered = _validate_subset_alignment(without_coords_rows, sample_id_by_eval, 'without_coords')

    wc_target_n = min(int(n_with_coords), len(wc_filtered))
    wo_target_n = min(int(n_without_coords), len(wo_filtered))
    sp_target_n = min(int(n_spatial_entropy), wc_target_n)

    with_coords_ids = _round_robin_by_camera(wc_filtered, wc_target_n)
    wc_by_id = {int(r['eval_id']): r for r in wc_filtered}
    spatial_entropy_ids = _round_robin_by_camera([wc_by_id[eid] for eid in with_coords_ids], sp_target_n)

    wo_sorted = sorted(int(r['eval_id']) for r in wo_filtered)
    without_coords_ids = wo_sorted[:wo_target_n]

    excluded = {int(r['eval_id']) for r in wc_filtered} | {int(r['eval_id']) for r in wo_filtered}
    pool = sorted(set(sample_id_by_eval) - excluded)
    rnd_n = min(int(n_random_test), len(pool))
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    chosen_idx = rng.choice(len(pool), size=rnd_n, replace=False) if rnd_n > 0 else np.array([], dtype=int)
    random_test_ids = sorted(pool[int(i)] for i in chosen_idx)

    return {
        'with_coords': with_coords_ids,
        'without_coords': without_coords_ids,
        'random_test': random_test_ids,
        'spatial_entropy': spatial_entropy_ids,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: 4 PASSED.

- [ ] **Step 5: Commit**

```bash
git add internvl_head_analysis/data.py tests/test_head_analysis.py
git commit -m "feat(head-analysis): add split selection, sample_id validation and query enrichment"
```

---

### Task 3: Core Per-Head Metrics, Spatial Entropy, Localization & Head Ranking (`metrics.py`)

**Files:**
- Create: `internvl_head_analysis/metrics.py`
- Test: `tests/test_head_analysis.py`

- [ ] **Step 1: Write failing tests for all 4 metric groups, dead-head zero-mass guard, and ranking**

Append to `tests/test_head_analysis.py`:
```python
import math
import numpy as np

from internvl_head_analysis.metrics import (
    SplitAccumulator,
    build_bbox_masks,
    compute_spatial_entropy,
    rank_heads,
)


def test_build_bbox_masks_handles_normal_and_tiny_bboxes():
    normal_target = [{'camera': 'Front', 'bbox': [0.0, 0.0, 100.0, 56.25], 'image_size': [1600, 900]}]
    peak_mask, cell_mask, reachable, cell_count = build_bbox_masks(normal_target)
    assert reachable is True
    assert bool(peak_mask[0]) is True
    assert bool(cell_mask[0]) is True
    assert cell_count >= 1

    tiny_target = [{'camera': 'Front', 'bbox': [1.0, 1.0, 5.0, 5.0], 'image_size': [1600, 900]}]
    peak_mask2, cell_mask2, reachable2, cell_count2 = build_bbox_masks(tiny_target)
    assert reachable2 is False
    assert not peak_mask2.any()
    assert bool(cell_mask2[0]) is True
    assert cell_count2 == 1


def test_compute_spatial_entropy_single_two_clusters_and_flat():
    m1 = np.zeros(1536, dtype=np.float32)
    m1[0] = 0.6
    m1[1] = 0.4
    assert compute_spatial_entropy(m1) == pytest.approx(0.0, abs=1e-6)

    m2 = np.zeros(1536, dtype=np.float32)
    m2[0] = 0.5
    m2[256] = 0.5
    assert compute_spatial_entropy(m2) == pytest.approx(math.log(2.0), abs=1e-5)

    m_flat = np.full(1536, 1.0 / 1536.0, dtype=np.float32)
    assert math.isnan(compute_spatial_entropy(m_flat))


def test_split_accumulator_dead_head_guard_and_rank_heads():
    acc = SplitAccumulator(num_layers=2, num_heads=4, has_localization=True, track_spatial=True)
    targets_s0 = [{'camera': 'Front', 'bbox': [0.0, 0.0, 100.0, 56.25], 'image_size': [1600, 900]}]
    targets_s1 = [{'camera': 'Front-Left', 'bbox': [0.0, 0.0, 100.0, 56.25], 'image_size': [1600, 900]}]

    for target_tok, targets in ((0, targets_s0), (256, targets_s1)):
        raw_q = np.full((2, 4, 1536), 0.2 / 1536.0, dtype=np.float32)
        raw_p = np.full((2, 4, 1536), 0.2 / 1536.0, dtype=np.float32)
        # Head (0, 0): Localization head
        raw_p[0, 0, :] = 0.0
        raw_p[0, 0, target_tok] = 0.8
        # Head (1, 3): Sink head
        raw_q[1, 3, :] = 0.0
        raw_q[1, 3, 1535] = 0.9
        raw_p[1, 3, :] = 0.0
        raw_p[1, 3, 1535] = 0.9
        # Head (0, 2): Completely dead visual head (0.0 visual mass)
        raw_q[0, 2, :] = 0.0
        raw_p[0, 2, :] = 0.0

        acc.update(
            raw_visual={'Q': raw_q, 'P_last': raw_p, 'P_mean': raw_p},
            targets=targets,
            compute_spatial=True,
        )

    res = acc.finalize()
    # Localization head (0, 0)
    assert res['P_last']['peak_acc_reachable'][0, 0] == pytest.approx(1.0)
    assert res['P_last']['visual_mass_mean'][0, 0] == pytest.approx(0.8, abs=1e-5)
    assert res['P_last']['spatial_entropy_mean'][0, 0] == pytest.approx(0.0, abs=1e-5)
    assert res['P_last']['kl_from_q_mean'][0, 0] > 5.0

    # Sink head (1, 3)
    assert res['P_last']['positional_bias'][1, 3] == pytest.approx(1.0, abs=1e-5)
    assert res['P_last']['kl_from_q_mean'][1, 3] == pytest.approx(0.0, abs=1e-5)

    # Dead visual head (0, 2): MUST have token_entropy=1.0 and positional_bias=0.0 (NOT misclassified as sink!)
    assert res['P_last']['visual_mass_mean'][0, 2] == pytest.approx(0.0)
    assert res['P_last']['token_entropy_mean'][0, 2] == pytest.approx(1.0, abs=1e-4)
    assert res['P_last']['positional_bias'][0, 2] == pytest.approx(0.0, abs=1e-4)
    assert res['P_last']['zero_mass_count'][0, 2] == 2

    ranking = rank_heads(
        with_coords_summary=res,
        random_test_summary=res,
        layer_ids=[10, 11],
        query='P_last',
        top_k=2,
    )
    assert ranking['localization_heads'][0]['layer'] == 10
    assert ranking['localization_heads'][0]['head'] == 0
    assert ranking['bias_sink_heads'][0]['layer'] == 11
    assert ranking['bias_sink_heads'][0]['head'] == 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'internvl_head_analysis.metrics'`

- [ ] **Step 3: Implement `internvl_head_analysis/metrics.py`**

```python
"""CPU-only per-head attention metrics: Visual Mass, Entropy, Spatial Entropy, Positional Bias, KL, Localization."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import label as ndimage_label

from internvl_analysis.localization import _center, _geometry, _inside, bbox_contains_grid_center

from .config import (
    CAMERA_KEYS,
    EPS,
    GRID_SIZE,
    QUERIES,
    SPATIAL_ENTROPY_THRESHOLD,
    TOKENS_PER_CAMERA,
    VISUAL_TOKENS,
    ZERO_MASS_TOL,
)

_CAM_TO_IDX = {cam: idx for idx, cam in enumerate(CAMERA_KEYS)}
_STRUCT_8 = np.ones((3, 3), dtype=np.int32)
_LOG_VISUAL = math.log(float(VISUAL_TOKENS))
_UNIFORM_VAL = 1.0 / float(VISUAL_TOKENS)


def build_bbox_masks(targets: Sequence[dict]) -> Tuple[np.ndarray, np.ndarray, bool, int]:
    """Build (peak_center_mask, inclusive_cell_mask, is_reachable, cell_count) over 1,536 visual tokens."""
    peak_mask = np.zeros(VISUAL_TOKENS, dtype=bool)
    cell_mask = np.zeros(VISUAL_TOKENS, dtype=bool)
    reachable_any = False

    for target in targets:
        width, height, bbox = _geometry(target)
        x1, y1, x2, y2 = [float(v) for v in bbox]
        cam_idx = _CAM_TO_IDX[target['camera']]
        base = cam_idx * TOKENS_PER_CAMERA
        if bbox_contains_grid_center(target):
            reachable_any = True

        cell_w = width / float(GRID_SIZE)
        cell_h = height / float(GRID_SIZE)
        for local_i in range(TOKENS_PER_CAMERA):
            row, col = divmod(local_i, GRID_SIZE)
            if _inside(_center(local_i, width, height), bbox):
                peak_mask[base + local_i] = True
            cx1, cx2 = col * cell_w, (col + 1) * cell_w
            cy1, cy2 = row * cell_h, (row + 1) * cell_h
            if cx2 >= x1 and cx1 <= x2 and cy2 >= y1 and cy1 <= y2:
                cell_mask[base + local_i] = True

    return peak_mask, cell_mask, reachable_any, int(cell_mask.sum())


def compute_spatial_entropy(
    vis_norm_1536: np.ndarray,
    *,
    threshold: float = SPATIAL_ENTROPY_THRESHOLD,
) -> float:
    """CVPR 2025 (seilk/LocalizationHeads) Spatial Entropy over 6 separate 16x16 camera grids.

    Returns NaN when no token exceeds the threshold (flat/dead attention map).
    """
    s = np.asarray(vis_norm_1536, dtype=np.float64).reshape(len(CAMERA_KEYS), GRID_SIZE, GRID_SIZE)
    mean_val = float(s.mean())
    rectified = np.maximum(s - 2.0 * mean_val, 0.0)
    active = rectified > float(threshold)
    if not active.any():
        return float('nan')

    weights: List[float] = []
    for cam_i in range(len(CAMERA_KEYS)):
        cam_mask = active[cam_i]
        if not cam_mask.any():
            continue
        labeled, num_comp = ndimage_label(cam_mask, structure=_STRUCT_8)
        cam_s = s[cam_i]
        for comp_id in range(1, num_comp + 1):
            w = float(cam_s[labeled == comp_id].sum())
            if w > 0.0:
                weights.append(w)

    total = sum(weights)
    if total <= 0.0:
        return float('nan')
    probs = np.asarray(weights, dtype=np.float64) / total
    return float(-np.sum(probs * np.log(probs)))


def _normalize_visual(raw_visual: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (visual_mass [L, H], visual_norm [L, H, 1536], is_zero_mass [L, H]) in float64.

    Dead heads (visual_mass <= ZERO_MASS_TOL) fall back to uniform 1/1536 so they are never
    misclassified as ultra-sharp (entropy=0) or positional-sink (bias=1) heads.
    """
    arr = np.asarray(raw_visual, dtype=np.float64)
    mass = arr.sum(axis=-1)
    is_zero = mass <= ZERO_MASS_TOL
    safe_mass = np.where(is_zero, 1.0, mass)
    norm = arr / safe_mass[..., None]
    if is_zero.any():
        norm = np.where(is_zero[..., None], _UNIFORM_VAL, norm)
    return mass, norm, is_zero


def _token_entropy_norm(vis_norm: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Normalized Shannon entropy H(a) / ln(1536) in [0, 1] with shape [L, H]."""
    p = np.clip(vis_norm, 0.0, 1.0)
    ent = -np.sum(p * np.log(p + eps), axis=-1)
    return np.clip(ent / _LOG_VISUAL, 0.0, 1.0)


def _kl_divergence(p_norm: np.ndarray, q_norm: np.ndarray, eps: float = EPS) -> np.ndarray:
    """KL(P || Q) = sum(P * log((P + eps) / (Q + eps))) with shape [L, H]."""
    p = np.clip(p_norm, 0.0, 1.0)
    q = np.clip(q_norm, 0.0, 1.0)
    kl = np.sum(p * np.log((p + eps) / (q + eps)), axis=-1)
    return np.maximum(kl, 0.0)


class SplitAccumulator:
    """Streaming online accumulator for all 4 per-head metric groups on one dataset split."""

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        *,
        has_localization: bool = False,
        track_spatial: bool = False,
        eps: float = EPS,
        spatial_threshold: float = SPATIAL_ENTROPY_THRESHOLD,
    ):
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.has_localization = bool(has_localization)
        self.track_spatial = bool(track_spatial)
        self.eps = float(eps)
        self.spatial_threshold = float(spatial_threshold)

        shape = (self.num_layers, self.num_heads)
        self.count = 0
        self.reachable_count = 0
        self.spatial_sample_count = 0

        self._mass_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._mass_sq = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._zero_mass_count = {q: np.zeros(shape, dtype=np.int64) for q in QUERIES}
        self._ent_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._ent_sq = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._map_sum = {q: np.zeros((*shape, VISUAL_TOKENS), dtype=np.float64) for q in QUERIES}

        self._kl_sum = {q: np.zeros(shape, dtype=np.float64) for q in ('P_last', 'P_mean')}
        self._kl_sq = {q: np.zeros(shape, dtype=np.float64) for q in ('P_last', 'P_mean')}

        self._peak_hits_all = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._peak_hits_reach = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._in_bbox_norm_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._in_bbox_raw_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._bbox_lift_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}

        self._sp_sum = {q: np.zeros(shape, dtype=np.float64) for q in QUERIES}
        self._sp_valid = {q: np.zeros(shape, dtype=np.int64) for q in QUERIES}

    def update(
        self,
        raw_visual: Dict[str, np.ndarray],
        *,
        targets: Optional[Sequence[dict]] = None,
        compute_spatial: bool = False,
    ) -> None:
        """Accumulate metrics for a single sample with raw_visual[q] of shape [L, H, 1536]."""
        self.count += 1
        norms: Dict[str, np.ndarray] = {}
        raws: Dict[str, np.ndarray] = {}
        zero_masks: Dict[str, np.ndarray] = {}

        for q in QUERIES:
            raw_arr = np.asarray(raw_visual[q], dtype=np.float64)
            if raw_arr.shape != (self.num_layers, self.num_heads, VISUAL_TOKENS):
                raise ValueError(
                    f'Expected raw_visual[{q!r}] shape {(self.num_layers, self.num_heads, VISUAL_TOKENS)}, got {raw_arr.shape}'
                )
            mass, norm, is_zero = _normalize_visual(raw_arr)
            ent = _token_entropy_norm(norm, eps=self.eps)

            self._mass_sum[q] += mass
            self._mass_sq[q] += mass * mass
            self._zero_mass_count[q] += is_zero.astype(np.int64)
            self._ent_sum[q] += ent
            self._ent_sq[q] += ent * ent
            self._map_sum[q] += norm
            norms[q] = norm
            raws[q] = raw_arr
            zero_masks[q] = is_zero

        for q in ('P_last', 'P_mean'):
            kl = _kl_divergence(norms[q], norms['Q'], eps=self.eps)
            self._kl_sum[q] += kl
            self._kl_sq[q] += kl * kl

        if self.has_localization and targets:
            peak_mask, cell_mask, reachable, cell_count = build_bbox_masks(targets)
            if reachable:
                self.reachable_count += 1
            area_frac = float(cell_count) / float(VISUAL_TOKENS)
            for q in QUERIES:
                peaks = np.argmax(norms[q], axis=-1)
                hits = (peak_mask[peaks] & ~zero_masks[q]).astype(np.float64)
                self._peak_hits_all[q] += hits
                if reachable:
                    self._peak_hits_reach[q] += hits
                in_norm = norms[q][:, :, cell_mask].sum(axis=-1)
                in_raw = raws[q][:, :, cell_mask].sum(axis=-1)
                self._in_bbox_norm_sum[q] += in_norm
                self._in_bbox_raw_sum[q] += in_raw
                self._bbox_lift_sum[q] += in_norm / area_frac

        if self.track_spatial and compute_spatial:
            self.spatial_sample_count += 1
            for q in QUERIES:
                norm_q = norms[q]
                for li in range(self.num_layers):
                    for hi in range(self.num_heads):
                        val = compute_spatial_entropy(norm_q[li, hi], threshold=self.spatial_threshold)
                        if math.isfinite(val):
                            self._sp_sum[q][li, hi] += val
                            self._sp_valid[q][li, hi] += 1

    def finalize(self) -> Dict[str, object]:
        """Return finalized per-query metric arrays and split counts."""
        if self.count == 0:
            raise ValueError('Cannot finalize empty SplitAccumulator')
        n = float(self.count)
        out: Dict[str, object] = {
            'count': self.count,
            'reachable_count': self.reachable_count,
            'spatial_sample_count': self.spatial_sample_count,
        }
        for q in QUERIES:
            mass_mean = self._mass_sum[q] / n
            mass_var = np.maximum(self._mass_sq[q] / n - mass_mean * mass_mean, 0.0)
            ent_mean = self._ent_sum[q] / n
            ent_var = np.maximum(self._ent_sq[q] / n - ent_mean * ent_mean, 0.0)

            mean_map = self._map_sum[q] / n
            mean_map = mean_map / (mean_map.sum(axis=-1, keepdims=True) + self.eps)
            pos_bias = 1.0 - _token_entropy_norm(mean_map, eps=self.eps)

            entry: Dict[str, np.ndarray] = {
                'visual_mass_mean': mass_mean.astype(np.float32),
                'visual_mass_std': np.sqrt(mass_var).astype(np.float32),
                'zero_mass_count': self._zero_mass_count[q].astype(np.int32),
                'token_entropy_mean': ent_mean.astype(np.float32),
                'token_entropy_std': np.sqrt(ent_var).astype(np.float32),
                'positional_bias': pos_bias.astype(np.float32),
                'mean_map': mean_map.astype(np.float32),
            }
            if q in ('P_last', 'P_mean'):
                kl_mean = self._kl_sum[q] / n
                kl_var = np.maximum(self._kl_sq[q] / n - kl_mean * kl_mean, 0.0)
                entry['kl_from_q_mean'] = kl_mean.astype(np.float32)
                entry['kl_from_q_std'] = np.sqrt(kl_var).astype(np.float32)
            if self.has_localization:
                entry['peak_acc_all'] = (self._peak_hits_all[q] / n).astype(np.float32)
                if self.reachable_count > 0:
                    entry['peak_acc_reachable'] = (self._peak_hits_reach[q] / float(self.reachable_count)).astype(np.float32)
                else:
                    entry['peak_acc_reachable'] = np.full((self.num_layers, self.num_heads), np.nan, dtype=np.float32)
                entry['in_bbox_energy_norm'] = (self._in_bbox_norm_sum[q] / n).astype(np.float32)
                entry['in_bbox_energy_raw'] = (self._in_bbox_raw_sum[q] / n).astype(np.float32)
                entry['bbox_lift'] = (self._bbox_lift_sum[q] / n).astype(np.float32)
            if self.track_spatial and self.spatial_sample_count > 0:
                valid = self._sp_valid[q]
                sp_mean = np.where(valid > 0, self._sp_sum[q] / np.maximum(valid, 1), np.nan)
                entry['spatial_entropy_mean'] = sp_mean.astype(np.float32)
                entry['spatial_entropy_valid_count'] = valid.astype(np.int32)
            out[q] = entry
        return out


def _safe_float(val: float, default: float = 0.0) -> float:
    f = float(val)
    return f if math.isfinite(f) else default


def rank_heads(
    *,
    with_coords_summary: Dict[str, object],
    random_test_summary: Dict[str, object],
    layer_ids: Sequence[int],
    query: str = 'P_last',
    top_k: int = 10,
) -> Dict[str, object]:
    """Rank Localization Heads vs Positional-Bias / Sink Heads across all measured (layer, head) pairs."""
    wc = with_coords_summary[query]
    rnd = random_test_summary[query]
    num_layers, num_heads = wc['visual_mass_mean'].shape

    records: List[Dict[str, float]] = []
    for li in range(num_layers):
        layer_id = int(layer_ids[li])
        for hi in range(num_heads):
            peak = _safe_float(wc['peak_acc_reachable'][li, hi], 0.0)
            lift = _safe_float(wc['bbox_lift'][li, hi], 0.0)
            in_norm = _safe_float(wc['in_bbox_energy_norm'][li, hi], 0.0)
            mass = _safe_float(wc['visual_mass_mean'][li, hi], 0.0)
            pos_bias = _safe_float(rnd['positional_bias'][li, hi], 0.0)
            kl = _safe_float(rnd['kl_from_q_mean'][li, hi], 0.0) if 'kl_from_q_mean' in rnd else 0.0
            sp_ent = float(wc['spatial_entropy_mean'][li, hi]) if 'spatial_entropy_mean' in wc else float('nan')

            loc_score = (peak + 0.25 * math.log1p(max(lift, 0.0))) * (1.0 - pos_bias)
            sink_score = pos_bias / (1.0 + max(kl, 0.0))

            records.append(
                {
                    'layer': layer_id,
                    'layer_axis': li,
                    'head': hi,
                    'kv_group': hi // 2,
                    'peak_acc_reachable': peak,
                    'bbox_lift': lift,
                    'in_bbox_energy_norm': in_norm,
                    'visual_mass': mass,
                    'positional_bias': pos_bias,
                    'kl_from_q': kl,
                    'spatial_entropy': sp_ent,
                    'loc_score': loc_score,
                    'sink_score': sink_score,
                }
            )

    loc_ranked = sorted(records, key=lambda r: (r['loc_score'], r['peak_acc_reachable'], r['bbox_lift']), reverse=True)
    sink_ranked = sorted(records, key=lambda r: (r['sink_score'], r['positional_bias'], -r['kl_from_q']), reverse=True)
    return {
        'query': query,
        'localization_heads': loc_ranked[:top_k],
        'bias_sink_heads': sink_ranked[:top_k],
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: 7 PASSED.

- [ ] **Step 5: Commit**

```bash
git add internvl_head_analysis/metrics.py tests/test_head_analysis.py
git commit -m "feat(head-analysis): implement per-head metrics, dead-head guard, spatial entropy and ranking"
```

---

### Task 4: Per-Head FP32 Attention Collector (`collector.py`)

**Files:**
- Create: `internvl_head_analysis/collector.py`
- Test: `tests/test_head_analysis.py`

- [ ] **Step 1: Write failing tests for `PerHeadAttentionObserver` import & torch forward**

Append to `tests/test_head_analysis.py`:
```python
import importlib.util
from internvl_head_analysis import collector as head_collector


def test_collector_module_imports_cleanly_without_eager_torch():
    assert hasattr(head_collector, 'PerHeadAttentionObserver')
    assert hasattr(head_collector, 'collect_per_head_attention')


@pytest.mark.skipif(importlib.util.find_spec('torch') is None, reason='torch not installed in local CPU venv')
def test_per_head_attention_observer_preserves_all_heads():
    import torch

    class _FakeRotary(torch.nn.Module):
        def forward(self, x, seq_len=None):
            t = seq_len or x.shape[-2]
            return torch.ones((1, 1, t, x.shape[-1])), torch.zeros((1, 1, t, x.shape[-1]))

    class _FakeAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_key_value_groups = 2
            self.num_key_value_heads = 2
            self.head_dim = 4
            self.max_position_embeddings = 32
            self.wqkv = torch.nn.Linear(16, 2 * (2 + 2) * 4, bias=False)
            self.rotary_emb = _FakeRotary()

        def forward(self, hidden_states, position_ids=None, past_key_value=None):
            _ = self.wqkv(hidden_states)
            return hidden_states

    def _apply_rotary(q, k, cos, sin, position_ids=None):
        return q, k

    def _repeat_kv(k, g):
        return k.repeat_interleave(g, dim=1)

    class _FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attention = _FakeAttn()

        def forward(self, x, position_ids=None):
            return self.attention(x, position_ids=position_ids)

    class _FakeInner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_FakeLayer(), _FakeLayer()])

        def forward(self, inputs_embeds=None, attention_mask=None, position_ids=None, **kwargs):
            x = inputs_embeds
            for layer in self.layers:
                x = layer(x, position_ids=position_ids)
            return x

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _FakeInner()

    model = _FakeModel()
    batch = {
        'inputs_embeds': torch.randn(1, 8, 16),
        'attention_mask': torch.ones(1, 8, dtype=torch.long),
        'position_ids': torch.arange(8)[None],
    }
    out = head_collector.collect_per_head_attention(
        model,
        batch,
        image_positions=[[1, 2, 3]],
        prior_positions=[[5]],
        last_positions=[[7]],
        posterior_positions=[[4, 5, 6, 7]],
        layer_ids=[0, 1],
        rotary_ops=(_apply_rotary, _repeat_kv),
    )
    for key in ('Q', 'P_last', 'P_mean'):
        assert out[key].shape == (1, 2, 4, 3)
        assert torch.isfinite(out[key]).all()
        assert (out[key] >= 0).all()
        assert (out[key].sum(-1) <= 1.0001).all()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement `internvl_head_analysis/collector.py`**

```python
"""Isolated FP32 post-RoPE per-head attention collector for InternLM2 (no head averaging)."""
from __future__ import annotations

import importlib
import inspect
from typing import Dict, Optional, Sequence, Tuple


def _decoder_args(batch: dict) -> dict:
    values = {k: batch[k] for k in ('attention_mask', 'inputs_embeds') if k in batch}
    if 'inputs_embeds' not in values:
        values['input_ids'] = batch['input_ids']
    positions = batch.get('position_ids', batch.get('prompt_positions'))
    if positions is not None:
        values['position_ids'] = positions
    return dict(**values, use_cache=False, output_attentions=False, return_dict=True)


def _validate_rows(rows: Sequence[Sequence[int]], mask, name: str):
    import torch

    if len(rows) != mask.shape[0]:
        raise ValueError(f'{name} batch mismatch')
    result = []
    for i, positions in enumerate(rows):
        p = torch.as_tensor(list(positions), dtype=torch.long, device=mask.device).reshape(-1)
        if p.numel() and ((p < 0).any() or (p >= mask.shape[1]).any()):
            raise ValueError(f'{name} outside sequence')
        if p.numel() and not mask[i, p].all():
            raise ValueError(f'{name} selects padding')
        if p.unique().numel() != p.numel():
            raise ValueError(f'{name} contains duplicate positions')
        result.append(p)
    return result


class PerHeadAttentionObserver:
    """Context manager extracting exact FP32 per-head visual attention [B, L, H, V] for Q, P_last, P_mean."""

    def __init__(
        self,
        model,
        batch: dict,
        *,
        image_positions: Sequence[Sequence[int]],
        prior_positions: Sequence[Sequence[int]],
        last_positions: Sequence[Sequence[int]],
        posterior_positions: Sequence[Sequence[int]],
        layer_ids: Optional[Sequence[int]] = None,
        query_chunk_size: int = 16,
        rotary_ops: Optional[Tuple] = None,
    ):
        import torch

        if query_chunk_size < 1:
            raise ValueError('query_chunk_size must be positive')
        self.model = model
        self.llm = model.language_model.model if hasattr(model, 'language_model') else model.model
        self.batch = batch
        self.mask = batch['attention_mask'].bool()
        self.images = _validate_rows(image_positions, self.mask, 'image_positions')
        if len({p.numel() for p in self.images}) != 1:
            raise ValueError('visual token counts must match across batch')
        self.num_visual = self.images[0].numel()

        total_layers = len(self.llm.layers)
        self.layers = tuple(range(total_layers)) if layer_ids is None else tuple(int(i) for i in layer_ids)
        if len(set(self.layers)) != len(self.layers) or any(i < 0 or i >= total_layers for i in self.layers):
            raise ValueError('invalid layer_ids')

        self.queries = {
            'Q': _validate_rows(prior_positions, self.mask, 'prior_positions'),
            'P_last': _validate_rows(last_positions, self.mask, 'last_positions'),
            'P_mean': _validate_rows(posterior_positions, self.mask, 'posterior_positions'),
        }
        self.chunk = int(query_chunk_size)
        self.rotary_ops = rotary_ops
        self.handles = []
        self.state: Dict[int, dict] = {}
        self.seen = set()

        first_attn = self.llm.layers[self.layers[0]].attention
        self.num_heads = int(first_attn.num_key_value_heads * first_attn.num_key_value_groups)
        shape = (self.mask.shape[0], len(self.layers), self.num_heads, self.num_visual)
        self.results = {name: torch.zeros(shape, dtype=torch.float32) for name in self.queries}

    def __enter__(self):
        try:
            for axis, index in enumerate(self.layers):
                attn = self.llm.layers[index].attention

                def pre(module, args, kwargs, index=index):
                    bound = inspect.signature(module.forward).bind_partial(*args, **kwargs).arguments
                    self.state[index] = {name: bound.get(name) for name in ('position_ids', 'past_key_value')}

                def projected(module, args, output, attn=attn, index=index, axis=axis):
                    self._capture(attn, index, axis, output)

                self.handles.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
                self.handles.append(attn.wqkv.register_forward_hook(projected))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.state.clear()

    def _capture(self, attn, index: int, axis: int, packed):
        import torch

        state = self.state.pop(index)
        if state.get('past_key_value') is not None:
            raise ValueError('PerHeadAttentionObserver requires no KV cache')

        b, t, _ = packed.shape
        g = int(attn.num_key_value_groups)
        d = int(attn.head_dim)
        h_kv = int(attn.num_key_value_heads)
        h_q = h_kv * g

        packed = packed.view(b, t, h_kv, g + 2, d)
        q = packed[..., :g, :].reshape(b, t, h_q, d).transpose(1, 2)
        k = packed[..., -2, :].transpose(1, 2)

        if self.rotary_ops is not None:
            apply_rotary, repeat_kv = self.rotary_ops
        else:
            mod = importlib.import_module(type(attn).__module__)
            apply_rotary = mod.apply_rotary_pos_emb
            repeat_kv = mod.repeat_kv

        positions = state.get('position_ids')
        if positions is None:
            positions = torch.arange(t, device=q.device)[None]
        seq_len = max(t, getattr(attn, '_rope_seq_len', attn.max_position_embeddings)) if hasattr(attn, '_native_forward') else t
        cos, sin = attn.rotary_emb(k, seq_len=seq_len)
        q, k = apply_rotary(q, k, cos, sin, positions)
        k_full = repeat_kv(k, g).float()
        key_indices = torch.arange(t, device=q.device)
        scale = d ** -0.5

        layer_out = {
            name: torch.zeros((b, h_q, self.num_visual), dtype=torch.float32, device=q.device)
            for name in self.queries
        }

        for row in range(b):
            image_idx = self.images[row]
            q_row = q[row].float()
            k_row_t = k_full[row].transpose(-2, -1)
            mask_row = self.mask[row]

            for name, q_rows in self.queries.items():
                selected = q_rows[row]
                if selected.numel() == 0:
                    continue
                total = torch.zeros((h_q, self.num_visual), dtype=torch.float32, device=q.device)
                for start in range(0, selected.numel(), self.chunk):
                    qp = selected[start:start + self.chunk]
                    scores = (q_row[:, qp] @ k_row_t) * scale  # [H, chunk, T]
                    allowed = mask_row[None, :] & (key_indices[None, :] <= qp[:, None])
                    probs = scores.masked_fill(~allowed[None], float('-inf')).softmax(dim=-1)
                    total += probs[:, :, image_idx].sum(dim=1)  # [H, V]
                layer_out[name][row] = total / float(selected.numel())

        for name, val in layer_out.items():
            self.results[name][:, axis] = val.cpu()
        self.seen.add(index)

    def output(self) -> Dict[str, object]:
        import torch

        if self.seen != set(self.layers):
            raise RuntimeError('not all requested attention layers executed')
        for name, val in self.results.items():
            if not torch.isfinite(val).all() or (val < 0).any() or (val.sum(-1) > 1.0001).any():
                raise ValueError(f'invalid reconstructed per-head attention for {name}')
        return {**self.results, 'layer_ids': list(self.layers)}


def collect_per_head_attention(
    model,
    batch: dict,
    *,
    image_positions: Sequence[Sequence[int]],
    prior_positions: Sequence[Sequence[int]],
    last_positions: Sequence[Sequence[int]],
    posterior_positions: Sequence[Sequence[int]],
    layer_ids: Optional[Sequence[int]] = None,
    query_chunk_size: int = 16,
    rotary_ops: Optional[Tuple] = None,
) -> Dict[str, object]:
    """Run one prefill forward pass and return exact FP32 [B, L, H, V] visual attention for Q, P_last, P_mean."""
    import torch

    llm = model.language_model.model if hasattr(model, 'language_model') else model.model
    with torch.inference_mode():
        with PerHeadAttentionObserver(
            model,
            batch,
            image_positions=image_positions,
            prior_positions=prior_positions,
            last_positions=last_positions,
            posterior_positions=posterior_positions,
            layer_ids=layer_ids,
            query_chunk_size=query_chunk_size,
            rotary_ops=rotary_ops,
        ) as observer:
            llm(**_decoder_args(batch))
    return observer.output()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: 8 PASSED (1 skipped on CPU without torch).

- [ ] **Step 5: Commit**

```bash
git add internvl_head_analysis/collector.py tests/test_head_analysis.py
git commit -m "feat(head-analysis): add FP32 per-head attention collector preserving all 16 heads"
```

---

### Task 5: 9 Summary Figures & Interactive Per-Head Visualizers (`plotting.py`)

**Files:**
- Create: `internvl_head_analysis/plotting.py`
- Test: `tests/test_head_analysis.py`

- [ ] **Step 1: Write failing headless plotting tests**

Append to `tests/test_head_analysis.py`:
```python
from pathlib import Path
from PIL import Image

from internvl_head_analysis.plotting import (
    generate_all_summary_figures,
    plot_layer_16_heads_grid,
    plot_top_vs_bias_heads,
)


def _dummy_split_summary(num_layers=4, num_heads=16, has_loc=True, has_sp=True):
    rng = np.random.Generator(np.random.PCG64(7))
    out = {'count': 20, 'reachable_count': 18, 'spatial_sample_count': 20 if has_sp else 0}
    for q in QUERIES:
        entry = {
            'visual_mass_mean': rng.uniform(0.05, 0.8, (num_layers, num_heads)).astype(np.float32),
            'visual_mass_std': rng.uniform(0.01, 0.1, (num_layers, num_heads)).astype(np.float32),
            'zero_mass_count': np.zeros((num_layers, num_heads), dtype=np.int32),
            'token_entropy_mean': rng.uniform(0.2, 0.9, (num_layers, num_heads)).astype(np.float32),
            'token_entropy_std': rng.uniform(0.01, 0.1, (num_layers, num_heads)).astype(np.float32),
            'positional_bias': rng.uniform(0.05, 0.9, (num_layers, num_heads)).astype(np.float32),
            'mean_map': np.full((num_layers, num_heads, 1536), 1.0 / 1536.0, dtype=np.float32),
        }
        if q in ('P_last', 'P_mean'):
            entry['kl_from_q_mean'] = rng.uniform(0.1, 3.0, (num_layers, num_heads)).astype(np.float32)
            entry['kl_from_q_std'] = rng.uniform(0.05, 0.5, (num_layers, num_heads)).astype(np.float32)
        if has_loc:
            entry['peak_acc_all'] = rng.uniform(0.0, 0.6, (num_layers, num_heads)).astype(np.float32)
            entry['peak_acc_reachable'] = rng.uniform(0.0, 0.65, (num_layers, num_heads)).astype(np.float32)
            entry['in_bbox_energy_norm'] = rng.uniform(0.01, 0.4, (num_layers, num_heads)).astype(np.float32)
            entry['in_bbox_energy_raw'] = rng.uniform(0.005, 0.2, (num_layers, num_heads)).astype(np.float32)
            entry['bbox_lift'] = rng.uniform(0.5, 25.0, (num_layers, num_heads)).astype(np.float32)
        if has_sp:
            entry['spatial_entropy_mean'] = rng.uniform(0.0, 2.5, (num_layers, num_heads)).astype(np.float32)
            entry['spatial_entropy_valid_count'] = np.full((num_layers, num_heads), 20, dtype=np.int32)
        out[q] = entry
    return out


def test_summary_and_interactive_plots_render_pngs(tmp_path: Path):
    wc = _dummy_split_summary(num_layers=4, has_loc=True, has_sp=True)
    wo = _dummy_split_summary(num_layers=4, has_loc=True, has_sp=False)
    rnd = _dummy_split_summary(num_layers=4, has_loc=False, has_sp=False)
    layer_ids = [10, 11, 12, 13]
    ranking = {
        'P_last': rank_heads(with_coords_summary=wc, random_test_summary=rnd, layer_ids=layer_ids, query='P_last', top_k=6),
        'P_mean': rank_heads(with_coords_summary=wc, random_test_summary=rnd, layer_ids=layer_ids, query='P_mean', top_k=6),
    }

    paths = generate_all_summary_figures(
        splits_summary={'with_coords': wc, 'without_coords': wo, 'random_test': rnd},
        ranking=ranking,
        layer_ids=layer_ids,
        output_dir=tmp_path / 'figures',
    )
    assert len(paths) == 9
    for p in paths:
        assert p.is_file() and p.stat().st_size > 1000

    images = {cam: Image.new('RGB', (64, 64), color=(120, 140, 160)) for cam in CAMERA_KEYS}
    sample_result = {
        'sample_index': 7,
        'sample_id': 'test-7',
        'question': 'What is the visual description of <c5,CAM_FRONT_RIGHT,1218.3,476.7>?',
        'images': images,
        'targets': [{'camera': 'Front-Right', 'bbox': [10.0, 10.0, 40.0, 40.0], 'image_size': [64, 64], 'description': 'White sedan.'}],
        'layer_ids': layer_ids,
        'P_last': np.full((4, 16, 1536), 0.3 / 1536.0, dtype=np.float32),
        'P_mean': np.full((4, 16, 1536), 0.3 / 1536.0, dtype=np.float32),
        'Q': np.full((4, 16, 1536), 0.3 / 1536.0, dtype=np.float32),
    }
    p_grid = tmp_path / 'grid16.png'
    plot_layer_16_heads_grid(sample_result, layer_id=11, query='P_last', tile_size=40, save_path=p_grid, show=False)
    assert p_grid.is_file() and p_grid.stat().st_size > 1000

    p_top = tmp_path / 'top_vs_bias.png'
    plot_top_vs_bias_heads(sample_result, ranking['P_last'], query='P_last', top_k=4, tile_size=40, save_path=p_top, show=False)
    assert p_top.is_file() and p_top.stat().st_size > 1000
```

- [ ] **Step 2: Run test to verify it fails**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'internvl_head_analysis.plotting'`

- [ ] **Step 3: Implement `internvl_head_analysis/plotting.py` (NO global `matplotlib.use('Agg')`!)**

```python
"""Summary (Layer x 16 Head) heatmaps, taxonomy & consistency plots, and interactive per-head visualizers."""
from __future__ import annotations

import math
from pathlib import Path
import textwrap
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np

from internvl_priortr_vis.plotting import build_2x3_composite, plot_raw_sample

from .config import EPS, NUM_HEADS, VISUAL_TOKENS
from .metrics import build_bbox_masks, compute_spatial_entropy


def _draw_head_heatmap(
    ax,
    matrix: np.ndarray,
    layer_ids: Sequence[int],
    title: str,
    *,
    cmap: str = 'viridis',
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    fmt: str = '.2f',
    annotate: bool = True,
):
    """Draw a (L x 16) Layer-by-Head heatmap with GQA KV-pair dividers every 2 heads."""
    mat = np.asarray(matrix, dtype=np.float32)
    im = ax.imshow(mat, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, origin='upper')
    ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel('Attention Head (GQA KV pairs: 0-1, 2-3, ..., 14-15)', fontsize=9)
    ax.set_ylabel('LLM Layer', fontsize=9)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([f'H{h}' for h in range(mat.shape[1])], fontsize=7.5)
    ax.set_yticks(range(len(layer_ids)))
    ax.set_yticklabels([f'L{l:02d}' for l in layer_ids], fontsize=7.5)

    for boundary in range(2, mat.shape[1], 2):
        ax.axvline(boundary - 0.5, color='white', linestyle='--', linewidth=0.7, alpha=0.65)

    if annotate and mat.shape[0] <= 24:
        finite = mat[np.isfinite(mat)]
        mid = float(np.median(finite)) if finite.size else 0.5
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                val = mat[r, c]
                if not math.isfinite(float(val)):
                    continue
                color = 'white' if val < mid else 'black'
                ax.text(c, r, format(float(val), fmt), ha='center', va='center', fontsize=5.8, color=color)
    plt.colorbar(im, ax=ax, fraction=0.032, pad=0.02)


def _save_fig(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return path


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return float('nan')
    x, y = x[valid], y[valid]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def generate_all_summary_figures(
    *,
    splits_summary: Dict[str, Dict[str, object]],
    ranking: Dict[str, Dict[str, object]],
    layer_ids: Sequence[int],
    output_dir: Path,
) -> List[Path]:
    """Generate all 9 summary PNG figures (Way 1: side-by-side P_last | P_mean + Q where relevant)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    wc = splits_summary['with_coords']
    wo = splits_summary['without_coords']
    rnd = splits_summary['random_test']
    row_h = max(4.5, 0.34 * len(layer_ids))
    saved: List[Path] = []

    # 1. Visual Mass (Q | P_last | P_mean)
    fig, axes = plt.subplots(1, 3, figsize=(21, row_h), squeeze=False)
    for idx, q in enumerate(('Q', 'P_last', 'P_mean')):
        _draw_head_heatmap(axes[0, idx], wc[q]['visual_mass_mean'], layer_ids, f'Visual Mass — {q} (with_coords)', cmap='magma', vmin=0.0, vmax=1.0)
    fig.suptitle('Group 1: Visual Attention Mass S^(l,h) = sum(A_vis)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '01_visual_mass.png'))

    # 2. Token Entropy (Q | P_last | P_mean)
    fig, axes = plt.subplots(1, 3, figsize=(21, row_h), squeeze=False)
    for idx, q in enumerate(('Q', 'P_last', 'P_mean')):
        _draw_head_heatmap(axes[0, idx], wc[q]['token_entropy_mean'], layer_ids, f'Token Entropy (norm) — {q}', cmap='viridis', vmin=0.0, vmax=1.0)
    fig.suptitle('Group 2a: Normalized Token Entropy H(a) / ln(1536) (Lower = Sharper)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '02_token_entropy.png'))

    # 3. Cross-Sample Positional Bias (Q | P_last | P_mean) on random_test
    fig, axes = plt.subplots(1, 3, figsize=(21, row_h), squeeze=False)
    for idx, q in enumerate(('Q', 'P_last', 'P_mean')):
        _draw_head_heatmap(axes[0, idx], rnd[q]['positional_bias'], layer_ids, f'Positional Bias — {q} (random_test)', cmap='inferno', vmin=0.0, vmax=1.0)
    fig.suptitle('Group 3a: Cross-Sample Positional Bias = 1 - H(mean_map)/ln(1536) (Higher = Fixed Sink)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '03_positional_bias.png'))

    # 4. KL(P || Q) — 2x2 grid (with_coords & random_test) x (P_last | P_mean)
    fig, axes = plt.subplots(2, 2, figsize=(16, 1.85 * row_h), squeeze=False)
    kl_max = max(
        float(np.nanpercentile(wc['P_last']['kl_from_q_mean'], 99)),
        float(np.nanpercentile(wc['P_mean']['kl_from_q_mean'], 99)),
        1e-3,
    )
    for r_i, (sname, sdata) in enumerate((('with_coords', wc), ('random_test', rnd))):
        for c_i, q in enumerate(('P_last', 'P_mean')):
            _draw_head_heatmap(axes[r_i, c_i], sdata[q]['kl_from_q_mean'], layer_ids, f'KL({q} || Q) — {sname}', cmap='plasma', vmin=0.0, vmax=kl_max, fmt='.1f')
    fig.suptitle('Group 3b: Question-Driven Shift KL(P || Q) (Higher = More Question-Adaptive)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '04_kl_divergence.png'))

    # 5. Localization (with_coords)
    fig, axes = plt.subplots(3, 2, figsize=(16, 2.7 * row_h), squeeze=False)
    lift_max = max(
        float(np.nanpercentile(wc['P_last']['bbox_lift'], 99)),
        float(np.nanpercentile(wc['P_mean']['bbox_lift'], 99)),
        2.0,
    )
    specs = (
        ('peak_acc_reachable', 'PeakAcc (reachable)', 'YlGn', 0.0, 1.0, '.2f'),
        ('in_bbox_energy_norm', 'In-BBox Energy (visual-norm)', 'YlGnBu', 0.0, None, '.2f'),
        ('bbox_lift', 'BBox Lift (vs random=1.0)', 'RdYlGn', 0.0, lift_max, '.1f'),
    )
    for r_i, (mkey, mlabel, cmap, vmin, vmax, fmt) in enumerate(specs):
        for c_i, q in enumerate(('P_last', 'P_mean')):
            _draw_head_heatmap(axes[r_i, c_i], wc[q][mkey], layer_ids, f'{mlabel} — {q}', cmap=cmap, vmin=vmin, vmax=vmax, fmt=fmt)
    fig.suptitle(f"Group 4a: Per-Head Localization on with_coords (n={wc['count']}, reachable={wc['reachable_count']})", fontsize=13, fontweight='bold', y=1.005)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '05_localization_with_coords.png'))

    # 6. Localization (without_coords, multi-target union)
    fig, axes = plt.subplots(3, 2, figsize=(16, 2.7 * row_h), squeeze=False)
    wo_lift_max = max(
        float(np.nanpercentile(wo['P_last']['bbox_lift'], 99)),
        float(np.nanpercentile(wo['P_mean']['bbox_lift'], 99)),
        2.0,
    )
    wo_specs = (
        ('peak_acc_all', 'PeakAcc (multi-target union)', 'YlGn', 0.0, 1.0, '.2f'),
        ('in_bbox_energy_norm', 'In-BBox Energy (union, norm)', 'YlGnBu', 0.0, None, '.2f'),
        ('bbox_lift', 'BBox Lift (union, random=1.0)', 'RdYlGn', 0.0, wo_lift_max, '.1f'),
    )
    for r_i, (mkey, mlabel, cmap, vmin, vmax, fmt) in enumerate(wo_specs):
        for c_i, q in enumerate(('P_last', 'P_mean')):
            _draw_head_heatmap(axes[r_i, c_i], wo[q][mkey], layer_ids, f'{mlabel} — {q}', cmap=cmap, vmin=vmin, vmax=vmax, fmt=fmt)
    fig.suptitle(f"Group 4b: Per-Head Localization on without_coords (n={wo['count']}, multi-target union)", fontsize=13, fontweight='bold', y=1.005)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '06_localization_without_coords.png'))

    # 7. Spatial Entropy (CVPR 2025)
    fig, axes = plt.subplots(1, 2, figsize=(16, row_h), squeeze=False)
    for idx, q in enumerate(('P_last', 'P_mean')):
        _draw_head_heatmap(axes[0, idx], wc[q]['spatial_entropy_mean'], layer_ids, f'Spatial Entropy (CVPR 2025) — {q}', cmap='viridis_r', vmin=0.0, vmax=None, fmt='.2f')
    fig.suptitle(f"Group 2b: Spatial Entropy on {wc['spatial_sample_count']} Single-Object Samples (Lower = Tighter Cluster)", fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '07_spatial_entropy.png'))

    # 8. Head Taxonomy Scatter
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.8), squeeze=False)
    for idx, q in enumerate(('P_last', 'P_mean')):
        ax = axes[0, idx]
        x = rnd[q]['positional_bias'].reshape(-1)
        y = wc[q]['bbox_lift'].reshape(-1)
        mass = wc[q]['visual_mass_mean'].reshape(-1)
        layers_flat = np.repeat(np.asarray(layer_ids, dtype=np.float32), NUM_HEADS)
        sc = ax.scatter(x, y, s=30 + 260 * np.clip(mass, 0.0, 1.0), c=layers_flat, cmap='coolwarm', alpha=0.82, edgecolors='black', linewidths=0.4)
        ax.axhline(1.0, color='gray', linestyle=':', linewidth=1.0)
        ax.set_xlabel('Cross-Sample Positional Bias (random_test)', fontsize=10)
        ax.set_ylabel('BBox Lift (with_coords)', fontsize=10)
        ax.set_title(f'Head Taxonomy — {q}', fontsize=11, fontweight='bold')
        ax.grid(alpha=0.25)

        for entry in ranking[q]['localization_heads'][:5]:
            ax.annotate(f"L{entry['layer']}H{entry['head']}", (entry['positional_bias'], entry['bbox_lift']), fontsize=7.5, fontweight='bold', color='#0B6E4F', xytext=(4, 4), textcoords='offset points')
        for entry in ranking[q]['bias_sink_heads'][:5]:
            ax.annotate(f"L{entry['layer']}H{entry['head']}", (entry['positional_bias'], entry['bbox_lift']), fontsize=7.5, fontweight='bold', color='#B22222', xytext=(-28, 4), textcoords='offset points')
        plt.colorbar(sc, ax=ax, label='LLM Layer')
    fig.suptitle('Head Taxonomy: Localization Heads (Top-Left) vs Positional-Bias / Sink Heads (Bottom-Right)', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '08_head_taxonomy_scatter.png'))

    # 9. Cross-Split Consistency (with_coords vs random_test & without_coords for P_last)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), squeeze=False)
    for idx, (mkey, mlabel) in enumerate(
        (
            ('visual_mass_mean', 'Visual Mass'),
            ('token_entropy_mean', 'Token Entropy'),
            ('positional_bias', 'Positional Bias'),
        )
    ):
        ax = axes[0, idx]
        a = wc['P_last'][mkey].reshape(-1)
        b = rnd['P_last'][mkey].reshape(-1)
        c = wo['P_last'][mkey].reshape(-1)
        r_rnd = _pearson_r(a, b)
        r_wo = _pearson_r(a, c)
        ax.scatter(a, b, s=18, alpha=0.65, label=f'random_test (r={r_rnd:.3f})', color='#1f77b4')
        ax.scatter(a, c, s=18, alpha=0.55, label=f'without_coords (r={r_wo:.3f})', color='#ff7f0e', marker='^')
        ax.plot([0, 1], [0, 1], 'k--', linewidth=0.9, alpha=0.5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(f'{mlabel} (with_coords)')
        ax.set_ylabel(f'{mlabel} (other splits)')
        ax.set_title(f'{mlabel} Consistency (P_last)', fontweight='bold')
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.25)
    fig.suptitle('Cross-Split Head Consistency (with_coords vs without_coords & random_test)', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    saved.append(_save_fig(fig, out / '09_cross_split_consistency.png'))

    return saved


def _per_head_badges(raw_1536: np.ndarray, targets: Sequence[dict]) -> str:
    arr = np.asarray(raw_1536, dtype=np.float64)
    mass = float(arr.sum())
    norm = arr / (mass + EPS) if mass > 1e-12 else np.full(VISUAL_TOKENS, 1.0 / VISUAL_TOKENS, dtype=np.float64)
    sp_h = compute_spatial_entropy(norm)
    sp_str = f'{sp_h:.2f}' if math.isfinite(sp_h) else 'flat'
    if not targets:
        return f'M={mass:.2f} | SpH={sp_str}'
    peak_mask, cell_mask, _reach, cell_count = build_bbox_masks(targets)
    hit = bool(mass > 1e-12 and peak_mask[int(np.argmax(norm))])
    in_norm = float(norm[cell_mask].sum())
    lift = in_norm / (float(cell_count) / float(VISUAL_TOKENS))
    mark = 'OK' if hit else 'MISS'
    return f'M={mass:.2f} | {mark} | {lift:.1f}x | SpH={sp_str}'


def plot_layer_16_heads_grid(
    sample_result: Dict[str, object],
    *,
    layer_id: int,
    query: str = 'P_last',
    tile_size: int = 120,
    cmap_name: str = 'jet',
    alpha: float = 0.55,
    save_path: Optional[Path] = None,
    show: bool = True,
):
    """Render a 4x4 grid of all 16 heads for one chosen layer on one sample."""
    layer_ids = [int(i) for i in sample_result['layer_ids']]
    if int(layer_id) not in layer_ids:
        raise ValueError(f'layer_id={layer_id} not in measured layers {layer_ids}')
    axis = layer_ids.index(int(layer_id))
    maps = sample_result[query][axis]
    targets = sample_result.get('targets') or ()

    fig, axes = plt.subplots(4, 4, figsize=(18, 12.5), squeeze=False)
    for h in range(NUM_HEADS):
        r, c = divmod(h, 4)
        ax = axes[r, c]
        comp = build_2x3_composite(sample_result['images'], scores_1536=maps[h], tile_size=tile_size, cmap_name=cmap_name, alpha=alpha)
        ax.imshow(comp)
        ax.set_xticks([])
        ax.set_yticks([])
        badge = _per_head_badges(maps[h], targets)
        is_hit = '| OK |' in badge
        for spine in ax.spines.values():
            spine.set_edgecolor('#00AA44' if is_hit else '#CCCCCC')
            spine.set_linewidth(2.5 if is_hit else 0.8)
        ax.set_title(f'H{h:02d} (KV{h // 2}) | {badge}', fontsize=8.2, fontweight='bold' if is_hit else 'normal', pad=4)

    q_short = textwrap.shorten(str(sample_result['question']), width=115, placeholder='...')
    fig.suptitle(
        f"Sample #{sample_result['sample_index']} ({sample_result['sample_id']}) | Layer {layer_id} — All 16 Heads ({query})\nQ: {q_short}",
        fontsize=12,
        fontweight='bold',
        y=1.005,
    )
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches='tight', facecolor='white')
    if show:
        plt.show()
    plt.close(fig)
    return None


def plot_top_vs_bias_heads(
    sample_result: Dict[str, object],
    ranking_for_query: Dict[str, object],
    *,
    query: str = 'P_last',
    top_k: int = 4,
    tile_size: int = 160,
    cmap_name: str = 'jet',
    alpha: float = 0.55,
    save_path: Optional[Path] = None,
    show: bool = True,
):
    """Render an enlarged 2xK comparison: Top-K Localization Heads vs Top-K Bias/Sink Heads."""
    layer_ids = [int(i) for i in sample_result['layer_ids']]
    targets = sample_result.get('targets') or ()
    loc_all = ranking_for_query['localization_heads']
    sink_all = ranking_for_query['bias_sink_heads']
    k = max(1, min(int(top_k), len(loc_all), len(sink_all)))

    fig, axes = plt.subplots(2, k, figsize=(4.6 * k, 7.6), squeeze=False)
    for row_idx, (group_name, head_list, border_color) in enumerate(
        (
            ('Top Localization Heads', loc_all[:k], '#0B6E4F'),
            ('Top Positional-Bias / Sink Heads', sink_all[:k], '#B22222'),
        )
    ):
        for col_idx, entry in enumerate(head_list):
            ax = axes[row_idx, col_idx]
            axis = layer_ids.index(int(entry['layer']))
            h = int(entry['head'])
            raw_map = sample_result[query][axis, h]
            comp = build_2x3_composite(sample_result['images'], scores_1536=raw_map, tile_size=tile_size, cmap_name=cmap_name, alpha=alpha)
            ax.imshow(comp)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2.2)
            badge = _per_head_badges(raw_map, targets)
            ax.set_title(f"L{entry['layer']:02d}H{h:02d} (KV{h // 2})\n{badge}", fontsize=8.8, fontweight='bold', color=border_color, pad=5)
            if col_idx == 0:
                ax.set_ylabel(group_name, fontsize=10, fontweight='bold', color=border_color, labelpad=8)

    q_short = textwrap.shorten(str(sample_result['question']), width=115, placeholder='...')
    fig.suptitle(
        f"Sample #{sample_result['sample_index']} ({sample_result['sample_id']}) | Top-{k} Localization vs Bias/Sink Heads ({query})\nQ: {q_short}",
        fontsize=12,
        fontweight='bold',
        y=1.01,
    )
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches='tight', facecolor='white')
    if show:
        plt.show()
    plt.close(fig)
    return None


def plot_sample_overview(sample_result: Dict[str, object], *, tile_size: int = 240, show: bool = True):
    """Display the 2x3 raw camera grid with GT target bbox."""
    return plot_raw_sample(sample_result, tile_size=tile_size, show=show)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: 9 PASSED (1 skipped on CPU without torch).

- [ ] **Step 5: Commit**

```bash
git add internvl_head_analysis/plotting.py tests/test_head_analysis.py
git commit -m "feat(head-analysis): add 9 summary figures and interactive per-head visualizers"
```

---

### Task 6: Single-GPU Runner, ZIP Packaging & Interactive `HeadAnalysisSession` (`runtime.py`)

**Files:**
- Create: `internvl_head_analysis/runtime.py`
- Test: `tests/test_head_analysis.py`

- [ ] **Step 1: Write failing end-to-end mock test for `execute_head_analysis`**

Append to `tests/test_head_analysis.py`:
```python
import json
import zipfile

from internvl_head_analysis.runtime import execute_head_analysis


def test_execute_head_analysis_exports_json_npz_figures_and_zip(tmp_path: Path):
    rows = [
        {
            'eval_id': i,
            'sample_id': f'test-{i}',
            'question': f'Question {i}',
            'input_ids': [1, 92546, 92545, 100, 101],
            'image_positions': list(range(1536)),
            'img_end': 1536,
            'prior_pos': 1537,
            'last_pos': 1539,
            'posterior_positions': [1536, 1537, 1538, 1539],
            'feature_index': 0,
        }
        for i in range(12)
    ]
    targets_by_id = {
        i: [{'camera': CAMERA_KEYS[i % 6], 'bbox': [0.0, 0.0, 150.0, 90.0], 'image_size': [1600, 900]}]
        for i in range(8)
    }
    splits = {
        'with_coords': [0, 1, 2, 3],
        'without_coords': [4, 5, 6, 7],
        'random_test': [8, 9, 10, 11],
        'spatial_entropy': [0, 1],
    }

    def fake_fuse(model, batch_rows, projected):
        return {'attention_mask': np.ones((len(batch_rows), 1540), dtype=np.int64)}

    def fake_collect(model, fused, *, image_positions, prior_positions, last_positions, posterior_positions, layer_ids, query_chunk_size):
        bsz = len(image_positions)
        nl = len(layer_ids)
        base = np.full((bsz, nl, 16, 1536), 0.25 / 1536.0, dtype=np.float32)
        base[:, 0, 0, :] = 0.0
        base[:, 0, 0, 0] = 0.75
        return {'Q': base.copy(), 'P_last': base.copy(), 'P_mean': base.copy(), 'layer_ids': list(layer_ids)}

    out_dir = tmp_path / 'head_out'
    result = execute_head_analysis(
        rows=rows,
        splits=splits,
        targets_by_id=targets_by_id,
        layer_ids=[10, 11],
        output_dir=out_dir,
        model=None,
        reader=[np.zeros((6, 256, 2048), dtype=np.float16)],
        batch_size=2,
        run_metadata={'adapter_repo': '', 'seed': 42},
        operations={'fuse': fake_fuse, 'collect': fake_collect},
    )

    for fname in ('run_config.json', 'selected_splits.json', 'head_metrics.json', 'head_ranking.json', 'head_arrays.npz', 'head_analysis_results.zip'):
        assert (out_dir / fname).is_file()

    metrics_json = json.loads((out_dir / 'head_metrics.json').read_text(encoding='utf-8'))
    assert metrics_json['layer_ids'] == [10, 11]
    assert metrics_json['splits']['with_coords']['count'] == 4
    assert metrics_json['splits']['with_coords']['spatial_sample_count'] == 2

    with zipfile.ZipFile(out_dir / 'head_analysis_results.zip', 'r') as zf:
        names = set(zf.namelist())
        assert 'run_config.json' in names
        assert 'head_metrics.json' in names
        assert 'head_ranking.json' in names
        assert 'head_arrays.npz' in names
        assert 'figures/01_visual_mass.png' in names
        assert 'figures/09_cross_split_consistency.png' in names
    assert result['zip_path'] == str(out_dir / 'head_analysis_results.zip')
```

- [ ] **Step 2: Run test to verify it fails**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'internvl_head_analysis.runtime'`

- [ ] **Step 3: Implement `internvl_head_analysis/runtime.py`**

```python
"""Single-GPU runner, artifact/ZIP exporter, and interactive HeadAnalysisSession."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import zipfile

import numpy as np
from tqdm.auto import tqdm

from .config import (
    DEFAULT_CONFIG,
    EPS,
    NUM_HEADS,
    QUERIES,
    SPATIAL_ENTROPY_THRESHOLD,
    SPLITS,
    validate_config,
)
from .data import enrich_query_positions, select_analysis_splits
from .metrics import SplitAccumulator, rank_heads
from .plotting import generate_all_summary_figures


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _json_safe(obj):
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _pack_zip(output_dir: Path, zip_path: Path) -> Path:
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in ('run_config.json', 'selected_splits.json', 'head_metrics.json', 'head_ranking.json', 'head_arrays.npz'):
            p = output_dir / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        fig_dir = output_dir / 'figures'
        if fig_dir.is_dir():
            for png in sorted(fig_dir.glob('*.png')):
                zf.write(png, arcname=f'figures/{png.name}')
    return zip_path


def execute_head_analysis(
    *,
    rows: Sequence[dict],
    splits: Dict[str, List[int]],
    targets_by_id: Dict[int, List[dict]],
    layer_ids: Sequence[int],
    output_dir: Path,
    model,
    reader,
    batch_size: int = 4,
    query_chunk_size: int = 16,
    eps: float = EPS,
    spatial_threshold: float = SPATIAL_ENTROPY_THRESHOLD,
    run_metadata: Optional[Dict[str, object]] = None,
    operations: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Run one prefill forward pass per unique sample across all splits, export JSON/NPZ/PNGs/ZIP."""
    if operations is None:
        from internvl_benchmark.adapter import fuse_and_compact
        from .collector import collect_per_head_attention

        ops = {'fuse': fuse_and_compact, 'collect': collect_per_head_attention}
    else:
        ops = dict(operations)

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    layer_list = [int(i) for i in layer_ids]
    num_layers = len(layer_list)

    split_sets = {name: set(splits[name]) for name in SPLITS}
    spatial_set = set(splits['spatial_entropy'])
    unique_ids = sorted(set().union(*split_sets.values()))
    row_by_id = {int(r['eval_id']): r for r in rows}

    accumulators = {
        'with_coords': SplitAccumulator(num_layers, NUM_HEADS, has_localization=True, track_spatial=True, eps=eps, spatial_threshold=spatial_threshold),
        'without_coords': SplitAccumulator(num_layers, NUM_HEADS, has_localization=True, track_spatial=False, eps=eps, spatial_threshold=spatial_threshold),
        'random_test': SplitAccumulator(num_layers, NUM_HEADS, has_localization=False, track_spatial=False, eps=eps, spatial_threshold=spatial_threshold),
    }

    for start in tqdm(range(0, len(unique_ids), batch_size), desc='Per-head prefill', unit='batch'):
        batch_eids = unique_ids[start:start + batch_size]
        batch_rows = [row_by_id[eid] for eid in batch_eids]
        projected = [reader[r['feature_index']] for r in batch_rows]

        fused = ops['fuse'](model, batch_rows, projected)
        width = int(fused['attention_mask'].shape[1])

        image_positions = []
        prior_positions = []
        last_positions = []
        posterior_positions = []
        for row in batch_rows:
            length = len(row['input_ids'])
            offset = width - length
            image_positions.append([offset + int(p) for p in row['image_positions']])
            prior_positions.append([offset + int(row['prior_pos'])])
            last_positions.append([offset + int(row['last_pos'])])
            posterior_positions.append([offset + int(p) for p in row['posterior_positions']])

        attn_out = ops['collect'](
            model,
            fused,
            image_positions=image_positions,
            prior_positions=prior_positions,
            last_positions=last_positions,
            posterior_positions=posterior_positions,
            layer_ids=layer_list,
            query_chunk_size=query_chunk_size,
        )
        batch_np = {q: _to_numpy(attn_out[q]).astype(np.float32, copy=False) for q in QUERIES}

        for b_i, eid in enumerate(batch_eids):
            sample_raw = {q: batch_np[q][b_i] for q in QUERIES}
            targets = targets_by_id.get(eid)
            for sname in SPLITS:
                if eid in split_sets[sname]:
                    accumulators[sname].update(
                        sample_raw,
                        targets=targets if sname in ('with_coords', 'without_coords') else None,
                        compute_spatial=(sname == 'with_coords' and eid in spatial_set),
                    )

    splits_summary = {sname: accumulators[sname].finalize() for sname in SPLITS}
    ranking = {
        q: rank_heads(
            with_coords_summary=splits_summary['with_coords'],
            random_test_summary=splits_summary['random_test'],
            layer_ids=layer_list,
            query=q,
            top_k=12,
        )
        for q in ('P_last', 'P_mean')
    }

    json_payload = {
        'schema': 'internvl-head-analysis-v1',
        'layer_ids': layer_list,
        'num_heads': NUM_HEADS,
        'unique_samples_evaluated': len(unique_ids),
        'splits': {},
    }
    npz_arrays: Dict[str, np.ndarray] = {'layer_ids': np.asarray(layer_list, dtype=np.int32)}
    for sname in SPLITS:
        sdata = splits_summary[sname]
        json_split = {
            'count': int(sdata['count']),
            'reachable_count': int(sdata['reachable_count']),
            'spatial_sample_count': int(sdata['spatial_sample_count']),
        }
        for q in QUERIES:
            json_split[q] = {}
            for mkey, arr in sdata[q].items():
                npz_arrays[f'{sname}__{q}__{mkey}'] = np.asarray(arr)
                if mkey != 'mean_map':
                    json_split[q][mkey] = _json_safe(arr)
        json_payload['splits'][sname] = json_split

    run_cfg = dict(
        schema='internvl-head-analysis-v1',
        layer_ids=layer_list,
        batch_size=int(batch_size),
        query_chunk_size=int(query_chunk_size),
        eps=float(eps),
        spatial_threshold=float(spatial_threshold),
        split_counts={k: len(v) for k, v in splits.items()},
        unique_samples=len(unique_ids),
        metadata=run_metadata or {},
    )
    (out_dir / 'run_config.json').write_text(json.dumps(_json_safe(run_cfg), indent=2), encoding='utf-8')
    (out_dir / 'selected_splits.json').write_text(json.dumps(splits, indent=2), encoding='utf-8')
    (out_dir / 'head_metrics.json').write_text(json.dumps(json_payload, indent=2), encoding='utf-8')
    (out_dir / 'head_ranking.json').write_text(json.dumps(_json_safe(ranking), indent=2), encoding='utf-8')
    np.savez_compressed(out_dir / 'head_arrays.npz', **npz_arrays)

    fig_paths = generate_all_summary_figures(
        splits_summary=splits_summary,
        ranking=ranking,
        layer_ids=layer_list,
        output_dir=out_dir / 'figures',
    )
    zip_path = _pack_zip(out_dir, out_dir / 'head_analysis_results.zip')

    return {
        'output_dir': str(out_dir),
        'zip_path': str(zip_path),
        'figure_paths': [str(p) for p in fig_paths],
        'splits_summary': splits_summary,
        'ranking': ranking,
        'layer_ids': layer_list,
    }


class HeadAnalysisSession:
    """High-level Kaggle session: loads model/cache once, runs full analysis, and supports interactive sample inspection."""

    def __init__(
        self,
        *,
        output_dir: str,
        adapter_repo: str = '',
        adapter_revision: str = 'main',
        projected_cache_input: str = '',
        base_input: str = '',
        prepared_input: str = '',
        image_input: str = '',
        localization_dir: str = '',
        config: Optional[Dict[str, object]] = None,
    ):
        import torch
        from transformers import AutoTokenizer
        from internvl_analysis.cache import validate_analysis_cache
        from internvl_analysis.checkpoint import load_merged, prepare_model, resolve_adapter
        from internvl_analysis.inputs import prepare_test_inputs
        from internvl_analysis.runtime import find_cache
        from internvl_benchmark.adapter import build_adapter, load_llm
        from internvl_benchmark.artifacts import resolve_artifacts
        from internvl_benchmark.cache import open_cache
        from internvl_benchmark.store import identity, read_jsonl
        from internvl_priortr_vis.priortr import ImageResolver

        self.cfg = validate_config(config or dict(DEFAULT_CONFIG))
        self.adapter_repo = adapter_repo
        self.adapter_revision = adapter_revision
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        cache_dir = find_cache(projected_cache_input)
        artifacts = resolve_artifacts(self.output_dir / 'sources', checkpoint=base_input, prepared_input=prepared_input)
        cache_receipt = validate_analysis_cache(cache_dir, model_identity=artifacts['model_identity'])

        if adapter_repo:
            adapter = resolve_adapter(adapter_repo, adapter_revision)
            merged_root = self.output_dir.parent / 'shared_models' / identity(
                dict(base=artifacts['model_identity'], adapter=adapter['hashes'], commit=adapter['revision'])
            )
            merged = prepare_model(artifacts['model_dir'], adapter_repo, adapter_revision, merged_root, adapter_input=adapter['path'])
            self.model = load_merged(merged['native_dir'], self.device)
        else:
            self.model = build_adapter(load_llm(artifacts['model_dir'], self.device)).requires_grad_(False)

        self.reader = open_cache(cache_receipt)
        tokenizer = AutoTokenizer.from_pretrained(artifacts['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True)
        raw_rows = prepare_test_inputs(artifacts, cache_receipt)
        self.rows = enrich_query_positions(raw_rows, tokenizer)
        self.row_by_id = {int(r['eval_id']): r for r in self.rows}

        loc_root = Path(localization_dir) if localization_dir else (Path(__file__).resolve().parents[1] / 'data' / 'drivelm_attention_v1')
        self.wc_rows = read_jsonl(loc_root / 'localization_with_coordinates.jsonl')
        self.wo_rows = read_jsonl(loc_root / 'localization_without_coordinates.jsonl')
        self.targets_by_id: Dict[int, List[dict]] = {}
        for r in self.wc_rows + self.wo_rows:
            self.targets_by_id[int(r['eval_id'])] = list(r.get('targets') or [])

        self.splits = select_analysis_splits(
            self.rows,
            self.wc_rows,
            self.wo_rows,
            n_with_coords=self.cfg['n_with_coords'],
            n_without_coords=self.cfg['n_without_coords'],
            n_random_test=self.cfg['n_random_test'],
            n_spatial_entropy=self.cfg['n_spatial_entropy'],
            seed=self.cfg['seed'],
        )
        self.image_resolver = ImageResolver(image_input)
        self.last_result: Optional[Dict[str, object]] = None

    def run(self) -> Dict[str, object]:
        self.last_result = execute_head_analysis(
            rows=self.rows,
            splits=self.splits,
            targets_by_id=self.targets_by_id,
            layer_ids=self.cfg['layer_ids'],
            output_dir=self.output_dir,
            model=self.model,
            reader=self.reader,
            batch_size=self.cfg['batch_size'],
            query_chunk_size=self.cfg['query_chunk_size'],
            eps=self.cfg['eps'],
            spatial_threshold=self.cfg['spatial_threshold'],
            run_metadata={
                'adapter_repo': self.adapter_repo,
                'adapter_revision': self.adapter_revision,
                'seed': self.cfg['seed'],
            },
        )
        return self.last_result

    def inspect_sample(self, sample_index: int) -> Dict[str, object]:
        """Extract all-layer per-head attention [L, 16, 1536] and 6 RGB images for one sample_index."""
        from internvl_benchmark.adapter import fuse_and_compact
        from .collector import collect_per_head_attention

        row = self.row_by_id[int(sample_index)]
        projected = [self.reader[row['feature_index']]]
        fused = fuse_and_compact(self.model, [row], projected)
        width = int(fused['attention_mask'].shape[1])
        offset = width - len(row['input_ids'])

        attn_out = collect_per_head_attention(
            self.model,
            fused,
            image_positions=[[offset + int(p) for p in row['image_positions']]],
            prior_positions=[[offset + int(row['prior_pos'])]],
            last_positions=[[offset + int(row['last_pos'])]],
            posterior_positions=[[offset + int(p) for p in row['posterior_positions']]],
            layer_ids=self.cfg['layer_ids'],
            query_chunk_size=self.cfg['query_chunk_size'],
        )
        images = self.image_resolver.load_six_cameras(row['camera_paths'])
        return {
            'sample_index': int(sample_index),
            'sample_id': str(row['sample_id']),
            'question': row['question'],
            'answer': row.get('answer', ''),
            'images': images,
            'targets': self.targets_by_id.get(int(sample_index), []),
            'layer_ids': list(self.cfg['layer_ids']),
            'Q': _to_numpy(attn_out['Q'])[0],
            'P_last': _to_numpy(attn_out['P_last'])[0],
            'P_mean': _to_numpy(attn_out['P_mean'])[0],
        }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v`
Expected: 10 PASSED (1 skipped on CPU without torch).

- [ ] **Step 5: Commit**

```bash
git add internvl_head_analysis/runtime.py tests/test_head_analysis.py
git commit -m "feat(head-analysis): add single-GPU runner, ZIP packager and HeadAnalysisSession"
```

---

### Task 7: Kaggle Notebook (`notebooks/kaggle_internvl_head_analysis.ipynb`) & Final Verification

**Files:**
- Create: `notebooks/kaggle_internvl_head_analysis.ipynb`

- [ ] **Step 1: Create `notebooks/kaggle_internvl_head_analysis.ipynb` (5 clean cells matching repo Kaggle conventions)**

1. **Cell 1 (Source Sync & CUDA-Safe Install):** Clones/pulls `https://github.com/huyvanzzz/Log_Metrics.git` (`internvl2-5-2b-benchmark`), locks Kaggle CUDA `torch`/`torchvision` versions via a temporary constraints file, runs `pip install -q -c <constraints> --only-binary=tokenizers -r internvl_head_analysis/requirements.txt`, verifies `transformers==4.46.3`, `tokenizers==0.20.4`, `sentencepiece`, and adds repo root to `sys.path`.
2. **Cell 2 (User Config + `HF_TOKEN` Secret):**
   - `ADAPTER_REPO = ''` (user enters HF LoRA repo or leaves `''` for base), `ADAPTER_REVISION = 'main'`
   - `PROJECTED_CACHE_INPUT = ''` (auto-discovers `/kaggle/input/*`)
   - `BASE_INPUT = ''`, `PREPARED_INPUT = ''`, `IMAGE_INPUT = ''` (HF fallback for single-sample 6 JPGs if empty)
   - `OUTPUT_DIR = '/kaggle/working/internvl_head_analysis'`
   - `LAYER_IDS = list(range(24))`
   - `N_WITH_COORDS = 300`, `N_WITHOUT_COORDS = 210`, `N_RANDOM_TEST = 300`, `N_SPATIAL_ENTROPY = 20`
   - `BATCH_SIZE = 4`, `QUERY_CHUNK_SIZE = 16`, `SEED = 42`
   - Auto-loads `HF_TOKEN` from `kaggle_secrets.UserSecretsClient` if present.
3. **Cell 3 (Run Full 24-Layer Per-Head Measurement + Export ZIP):** Instantiates `HeadAnalysisSession(...)`, runs `result = session.run()`, prints summary counts, output directory, and `head_analysis_results.zip` path & size.
4. **Cell 4 (Top-10 Tables & Inline Summary Figures):** Prints formatted Top-10 Localization Heads vs Top-10 Positional-Bias / Sink Heads for both `P_last` and `P_mean`, and displays all 9 generated PNGs (`01`..`09`) inline.
5. **Cell 5 (Interactive Single-Sample Per-Head Visual Inspection):** Prints 12 balanced candidate `SAMPLE_INDEX`es from `session.splits['spatial_entropy']`; user edits `SAMPLE_INDEX`, `INSPECT_LAYER = 15`, `INSPECT_QUERY = 'P_last'` to render:
   - `plot_sample_overview(sample_res)` (raw `2×3` + GT bbox)
   - `plot_layer_16_heads_grid(sample_res, layer_id=INSPECT_LAYER, query=INSPECT_QUERY)` (`4×4` grid of all 16 heads)
   - `plot_top_vs_bias_heads(sample_res, result['ranking'][INSPECT_QUERY], query=INSPECT_QUERY, top_k=4)` (`2×4` enlarged Top-4 Localization vs Top-4 Bias/Sink heads).

- [ ] **Step 2: Validate notebook JSON, run full unit tests, and verify zero edits to old files**

Run:
```powershell
D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -c "import json; nb = json.load(open('notebooks/kaggle_internvl_head_analysis.ipynb', encoding='utf-8')); assert len(nb['cells']) >= 5; print('Notebook cells:', len(nb['cells']))"
D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_head_analysis.py -v
git status --short
```
Expected: Notebook JSON valid, all CPU unit tests PASS, and `git status --short` shows **ZERO modified existing files**.

- [ ] **Step 3: Commit**

```bash
git add notebooks/kaggle_internvl_head_analysis.ipynb
git commit -m "feat(head-analysis): add Kaggle per-head analysis and interactive inspection notebook"
```
