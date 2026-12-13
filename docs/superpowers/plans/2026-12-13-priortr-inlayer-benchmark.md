# Offline In-Layer PriorTR (`priortr_s` vs `posterior_p`) Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an isolated offline **in-layer** Top-K benchmark package (`internvl_priortr_inlayer/`) and Kaggle T4 x2 notebook (`notebooks/kaggle_internvl_priortr_inlayer_benchmark.ipynb`) that prunes visual tokens **right after Layer `L` (before Layer `L + 1`)** using saved `priortr_s.npy` (GPU 0) and `posterior_p.npy` (GPU 1) in parallel across the exact same `LAYER_IDS` list.

**Architecture:** Reuse read-only building blocks from existing packages without modifying any existing file: `internvl_online_pruning.engine` (`LayerBuffers`, `_compact`, `_bias`) for layer-local physical KV compaction with preserved RoPE positions, `internvl_priortr_benchmark.data` (`find_score_export`, `open_score_export`, `topk_indices_signed`, `align_rows`, `read_selection`) for signed/nonnegative `float16` score reading, `internvl_priortr_benchmark.runtime` (`_model_for_export`) for automatic LoRA/base provenance matching, and `internvl_benchmark.scoring` (`metric_preflight`, `score_rows`) for corpus BLEU-4/ROUGE-L/CIDEr/METEOR scoring. GPU 0 runs `priortr_s` across every `L` in `LAYER_IDS` and GPU 1 runs `posterior_p` across the exact same `LAYER_IDS`, writing to disjoint per-`(metric, layer)` config folders.

**Tech Stack:** Python 3.10+, PyTorch (FP16 SDPA, Kaggle CUDA), `transformers==4.46.3`, `tokenizers==0.20.4`, `numpy`, `filelock`, `tqdm`, `pycocoevalcap==1.2`, OpenJDK 17 (METEOR), `pytest`.

## Global Constraints
- **ZERO edits to any existing file** (`internvl_online_pruning/`, `internvl_priortr_benchmark/`, `internvl_priortr_scores/`, `internvl_topk_benchmark/`, `internvl_analysis/`, `internvl_benchmark/`, `internvl_lora/`, existing notebooks, existing tests). All reuse is read-only import.
- **Pruning point convention (0-indexed `0..22`):** For a requested layer `L`, decoder layers `0 .. L` run with all **1,536** visual tokens; right before layer `L + 1`, visual tokens are physically pruned to Top-K (`default 64`, configurable `1..1536`) preserving original RoPE `position_ids`; layers `L + 1 .. 23` run prefill and decode with compacted `K` visual tokens. `L = 23` is rejected because there is no `L + 1` layer after it.
- **2-GPU assignment:** `LAYER_IDS` is **NOT** split across GPUs. **GPU 0** always owns `priortr_s` for all `LAYER_IDS`; **GPU 1** always owns `posterior_p` for all `LAYER_IDS`. No `attention.npy` from old runs is included.
- **Generation & scoring parity:** Greedy natural-EOS generation (`do_sample=False`, `num_beams=1`, `max_new_tokens=512`, `eos_token_id=92542`, `pad_token_id=2`) over all 16,817 test questions; corpus BLEU-4, ROUGE-L, CIDEr, METEOR.
- **Local test runner (Windows host):** Use the scratch venv Python (`D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest ... -p no:cacheprovider`) for CPU tests (`numpy`, `pytest`, `filelock`, `tqdm`), and `python -c` for AST/JSON checks.

---

## File Structure

| Action | Path | Responsibility |
|---|---|---|
| Create | `internvl_priortr_inlayer/__init__.py` | Package docstring (no side-effect imports) |
| Create | `internvl_priortr_inlayer/requirements.txt` | Pinned Kaggle deps (`-r ../internvl_analysis/requirements.txt` + `pycocoevalcap==1.2`) |
| Create | `internvl_priortr_inlayer/config.py` | Constants (`METRICS`, `TOP_K=64`, `SCHEMA`), `config_name`, `validate_options` (`0 <= L <= 22`), `build_dual_schedule` |
| Create | `internvl_priortr_inlayer/data.py` | `open_dual_exports` (`priortr_s` + `posterior_p`), `save_metric_selection`, `read_metric_selection` |
| Create | `internvl_priortr_inlayer/state.py` | Atomic per-batch `BatchStore(root, run, metric, layer)`, `read_run`, `initialize`, `safe_path` |
| Create | `internvl_priortr_inlayer/engine.py` | `InLayerPruningSession` (offline precomputed indices pruned before `L + 1`), `generate_batch`, `numerical_preflight` |
| Create | `internvl_priortr_inlayer/worker.py` | Per-GPU worker (`rank 0` = `priortr_s`, `rank 1` = `posterior_p`), `execute_layer`, `run_worker` |
| Create | `internvl_priortr_inlayer/runtime.py` | `resolve_mode`, `prepare_run`, `launch_workers`, `wait_workers` |
| Create | `internvl_priortr_inlayer/reporting.py` | `finalize_results`, `score_results` (side-by-side `(layer, metric)` table), `bundle_results` |
| Create | `notebooks/kaggle_internvl_priortr_inlayer_benchmark.ipynb` | 8-cell Kaggle T4 x2 notebook (Save & Run All compatible) |
| Create | `tests/test_priortr_inlayer.py` | CPU-only TDD tests covering config, dual-export, state, engine, worker/reporting end-to-end with resume, and notebook validation |

---

### Task 1: Package Scaffolding, Config & Dual-GPU Schedule

**Files:**
- Create: `internvl_priortr_inlayer/__init__.py`
- Create: `internvl_priortr_inlayer/requirements.txt`
- Create: `internvl_priortr_inlayer/config.py`
- Test: `tests/test_priortr_inlayer.py`

**Interfaces:**
- Consumes: `internvl_topk_benchmark.config.GENERATION`
- Produces:
  - `COUNT = 16817`, `VISUAL = 1536`, `LAYERS = 24`, `MAX_PRUNE_LAYER = 22`, `TOP_K = 64`
  - `METRICS = ('priortr_s', 'posterior_p')` (index 0 -> GPU 0, index 1 -> GPU 1)
  - `SCHEMA = 'internvl-offline-priortr-inlayer-v1'`
  - `config_name(metric: str, layer: int, k: int) -> str`
  - `validate_options(layers, k, batch_size) -> tuple[list[int], int, int]`
  - `build_dual_schedule(pending_by_metric: dict[str, list[int]]) -> dict` returning `{'mode': 'dual_metric_inlayer' | 'empty', 'assignments': list[dict]}` where each entry is `{'rank': int, 'metric': str, 'layers': list[int]}`.

- [ ] **Step 1: Write the failing test in `tests/test_priortr_inlayer.py`**

```python
"""CPU-only tests for the isolated internvl_priortr_inlayer package."""
import pytest

from internvl_priortr_inlayer.config import (
    METRICS,
    build_dual_schedule,
    config_name,
    validate_options,
)


def test_validate_options_enforces_inlayer_bounds():
    assert validate_options([0, 10, 22], 64, 8) == ([0, 10, 22], 64, 8)
    for bad in ([], [23], [24], [-1], [2, 2], [True], ['10']):
        with pytest.raises(ValueError):
            validate_options(bad, 64, 8)
    for bad_k in (0, 1537, 64.0, True):
        with pytest.raises(ValueError):
            validate_options([2], bad_k, 8)
    with pytest.raises(ValueError):
        validate_options([2], 64, 0)
    assert config_name('priortr_s', 10, 64) == 'priortr_s_layer_10_top_0064'
    assert config_name('posterior_p', 2, 32) == 'posterior_p_layer_02_top_0032'


def test_build_dual_schedule_assigns_full_layers_per_metric():
    sched = build_dual_schedule({'priortr_s': [2, 10, 16], 'posterior_p': [2, 10, 16]})
    assert sched['mode'] == 'dual_metric_inlayer'
    assert sched['assignments'] == [
        {'rank': 0, 'metric': 'priortr_s', 'layers': [2, 10, 16]},
        {'rank': 1, 'metric': 'posterior_p', 'layers': [2, 10, 16]},
    ]
    # Single metric remaining on resume still preserves metric ownership
    partial = build_dual_schedule({'priortr_s': [], 'posterior_p': [16]})
    assert partial['assignments'] == [{'rank': 1, 'metric': 'posterior_p', 'layers': [16]}]
    assert build_dual_schedule({'priortr_s': [], 'posterior_p': []}) == {'mode': 'empty', 'assignments': []}
    assert METRICS == ('priortr_s', 'posterior_p')
```

- [ ] **Step 2: Run test to verify it fails**

Run: `& 'D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe' -m pytest tests/test_priortr_inlayer.py -v -p no:cacheprovider`
Expected: FAIL with `ModuleNotFoundError: No module named 'internvl_priortr_inlayer'`

- [ ] **Step 3: Create `internvl_priortr_inlayer/__init__.py`, `requirements.txt`, and `config.py`**

```python
# internvl_priortr_inlayer/__init__.py
"""Offline in-layer Top-K benchmark comparing priortr_s (GPU 0) vs posterior_p (GPU 1). No training."""
```

```text
# internvl_priortr_inlayer/requirements.txt
# Inference/merge/scoring utilities only. Keep Kaggle CUDA Torch and torchvision.
-r ../internvl_analysis/requirements.txt
pycocoevalcap==1.2
```

```python
# internvl_priortr_inlayer/config.py
"""Settings for the offline in-layer PriorTR (priortr_s vs posterior_p) Top-K benchmark."""
from internvl_topk_benchmark.config import GENERATION  # noqa: F401  (re-exported, read-only reuse)

COUNT = 16817
VISUAL = 1536
LAYERS = 24
MAX_PRUNE_LAYER = LAYERS - 2  # 22: prune after layer L (before L+1); layer 23 has no L+1
TOP_K = 64
METRICS = ('priortr_s', 'posterior_p')  # GPU 0 -> priortr_s, GPU 1 -> posterior_p
SCHEMA = 'internvl-offline-priortr-inlayer-v1'


def config_name(metric, layer, k):
    if metric not in METRICS:
        raise ValueError(f'Unknown metric {metric!r}; expected one of {METRICS}')
    return f'{metric}_layer_{layer:02d}_top_{k:04d}'


def validate_options(layers, k, batch_size):
    if (not isinstance(layers, (list, tuple)) or not layers
            or any(type(x) is not int or not 0 <= x <= MAX_PRUNE_LAYER for x in layers)
            or len(set(layers)) != len(layers)):
        raise ValueError(f'LAYER_IDS must contain unique integer indices 0-{MAX_PRUNE_LAYER} (prunes before L+1)')
    if type(k) is not int or not 1 <= k <= VISUAL:
        raise ValueError(f'TOP_K must be an integer 1-{VISUAL}')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('BATCH_SIZE must be a positive integer')
    return list(layers), k, batch_size


def build_dual_schedule(pending_by_metric):
    """GPU 0 runs all pending layers for priortr_s; GPU 1 runs all pending layers for posterior_p."""
    assignments = []
    for rank, metric in enumerate(METRICS):
        layers = list(pending_by_metric.get(metric, ()))
        if layers:
            assignments.append(dict(rank=rank, metric=metric, layers=layers))
    if not assignments:
        return dict(mode='empty', assignments=[])
    return dict(mode='dual_metric_inlayer', assignments=assignments)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `& 'D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe' -m pytest tests/test_priortr_inlayer.py -v -p no:cacheprovider`
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add internvl_priortr_inlayer/__init__.py internvl_priortr_inlayer/requirements.txt internvl_priortr_inlayer/config.py tests/test_priortr_inlayer.py
git commit -m "feat(priortr_inlayer): add config and dual-metric GPU schedule"
```

---

### Task 2: Dual Score Export Loader (`priortr_s` + `posterior_p`) & Per-Metric Selections

**Files:**
- Create: `internvl_priortr_inlayer/data.py`
- Modify: `tests/test_priortr_inlayer.py` (append tests)

**Interfaces:**
- Consumes: `internvl_priortr_benchmark.data.{find_score_export, open_score_export, topk_indices_signed, align_rows, read_selection}`, `internvl_priortr_inlayer.config.{COUNT, METRICS, config_name}`
- Produces:
  - `open_dual_exports(score_input='', *, expected_count=COUNT, extract_root=None, progress=False) -> dict[str, ScoreExport]` (keys `'priortr_s'`, `'posterior_p'`)
  - `save_metric_selection(root, export, layer, k, block_size=256) -> dict` (writes `configs/{metric}_layer_{layer:02d}_top_{k:04d}/selection.npy` + `selection.json`)
  - `read_metric_selection(root, metric, layer, count, k) -> np.memmap`

- [ ] **Step 1: Append failing tests to `tests/test_priortr_inlayer.py`**

```python
import zipfile
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_priortr_inlayer import data as inlayer_data
from internvl_priortr_inlayer.config import LAYERS, VISUAL


def _make_dual_export(folder, count=6, seed=5):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    s_arr = rng.normal(0, 1, size=(count, LAYERS, VISUAL)).astype(np.float16)
    p_arr = rng.uniform(0.001, 1.0, size=(count, LAYERS, VISUAL)).astype(np.float16)
    np.save(folder / 'priortr_s.npy', s_arr)
    np.save(folder / 'posterior_p.npy', p_arr)
    manifest = dict(
        schema='internvl-priortr-scores-v1',
        fingerprint='fp-dual',
        count=count,
        shape=[count, LAYERS, VISUAL],
        dtype='float16',
        eps=1e-10,
        files={'priortr_s': 'priortr_s.npy', 'posterior_p': 'posterior_p.npy'},
        sha256={
            'export/priortr_s.npy': digest(folder / 'priortr_s.npy'),
            'export/posterior_p.npy': digest(folder / 'posterior_p.npy'),
        },
        sample_ids=[f's-{i}' for i in range(count)],
        metadata=dict(measurement=dict(model=dict(base={'model_id': 'b'}, adapter=None)), source_provenance={}),
    )
    atomic_json(folder / 'manifest.json', manifest)
    return s_arr, p_arr


def test_open_dual_exports_and_metric_selections_from_folder_and_zip(tmp_path):
    s_arr, p_arr = _make_dual_export(tmp_path / 'raw' / 'export', count=6)
    exports = inlayer_data.open_dual_exports(str(tmp_path / 'raw'), expected_count=6)
    assert set(exports) == {'priortr_s', 'posterior_p'}
    np.testing.assert_array_equal(np.asarray(exports['priortr_s'].array), s_arr)
    np.testing.assert_array_equal(np.asarray(exports['posterior_p'].array), p_arr)

    out = tmp_path / 'out'
    for m in ('priortr_s', 'posterior_p'):
        inlayer_data.save_metric_selection(out, exports[m], 10, 4)
        sel = inlayer_data.read_metric_selection(out, m, 10, 6, 4)
        assert sel.shape == (6, 4) and sel.dtype == np.uint16
    assert (out / 'configs' / 'priortr_s_layer_10_top_0004' / 'selection.npy').is_file()
    assert (out / 'configs' / 'posterior_p_layer_10_top_0004' / 'selection.npy').is_file()

    # Also test reading both metrics from priortr_exports.zip
    zpath = tmp_path / 'priortr_exports.zip'
    with zipfile.ZipFile(zpath, 'w') as zf:
        for fn in ('priortr_s.npy', 'posterior_p.npy', 'manifest.json'):
            zf.write(tmp_path / 'raw' / 'export' / fn, f'export/{fn}')
    zexports = inlayer_data.open_dual_exports(str(zpath), expected_count=6, extract_root=tmp_path / 'cache')
    assert set(zexports) == {'priortr_s', 'posterior_p'}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `& 'D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe' -m pytest tests/test_priortr_inlayer.py::test_open_dual_exports_and_metric_selections_from_folder_and_zip -v -p no:cacheprovider`
Expected: FAIL with `ImportError`

- [ ] **Step 3: Implement `internvl_priortr_inlayer/data.py`**

```python
"""Dual-metric score export loader (priortr_s + posterior_p) and per-metric Top-K selection storage."""
import os
import tempfile
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from internvl_benchmark.store import atomic_json, digest, read_json
from internvl_priortr_benchmark.data import (
    align_rows,
    find_score_export,
    open_score_export,
    read_selection,
    topk_indices_signed,
)
from .config import COUNT, METRICS, config_name

__all__ = [
    'align_rows',
    'open_dual_exports',
    'read_metric_selection',
    'save_metric_selection',
    'topk_indices_signed',
]


def open_dual_exports(score_input='', *, expected_count=COUNT, extract_root=None, progress=False):
    """Open and validate both priortr_s and posterior_p from the same PriorTR score export."""
    exports = {}
    for metric in METRICS:
        folder = find_score_export(score_input, extract_root=extract_root, metric=metric)
        exports[metric] = open_score_export(folder, expected_count=expected_count, metric=metric, progress=progress)
    first, second = exports[METRICS[0]], exports[METRICS[1]]
    if first.manifest['fingerprint'] != second.manifest['fingerprint']:
        raise ValueError('priortr_s and posterior_p exports have different fingerprints')
    if first.manifest['sample_ids'] != second.manifest['sample_ids']:
        raise ValueError('priortr_s and posterior_p exports have different sample_ids')
    return exports


def _selection_policy(export, layer, k):
    return dict(
        metric=export.metric,
        layer=layer,
        k=k,
        prune_before=layer + 1,
        export_fingerprint=export.manifest['fingerprint'],
        score_sha256=export.score_sha256,
        method='global_stable_descending_score_then_source_order',
    )


def read_metric_selection(root, metric, layer, count, k):
    return read_selection(Path(root) / 'configs' / config_name(metric, layer, k), count, k)


def save_metric_selection(root, export, layer, k, block_size=256):
    folder = Path(root) / 'configs' / config_name(export.metric, layer, k)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'selection.npy'
    receipt = folder / 'selection.json'
    policy = _selection_policy(export, layer, k)
    count = export.array.shape[0]
    if receipt.exists():
        old = read_json(receipt)
        if old['policy'] != policy:
            raise ValueError('Selection identity mismatch; choose a new OUTPUT')
        read_selection(folder, count, k)
        return old
    fd, name = tempfile.mkstemp(dir=folder, suffix='.npy')
    os.close(fd)
    try:
        out = np.lib.format.open_memmap(name, mode='w+', dtype=np.uint16, shape=(count, k))
        for start in tqdm(range(0, count, block_size), desc=f'{export.metric} L{layer} Top-{k}', unit='block'):
            out[start:start + block_size] = topk_indices_signed(export.array[start:start + block_size, layer, :], k)
        out.flush()
        del out
        with open(name, 'r+b') as stream:
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
    value = dict(policy=policy, shape=[count, k], dtype='uint16', sha256=digest(path))
    atomic_json(receipt, value)
    return value
```

- [ ] **Step 4: Run test to verify it passes**

Run: `& 'D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe' -m pytest tests/test_priortr_inlayer.py -v -p no:cacheprovider`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add internvl_priortr_inlayer/data.py tests/test_priortr_inlayer.py
git commit -m "feat(priortr_inlayer): add dual-metric export loader and selection storage"
```

---

### Task 3: Per-(Metric, Layer) Atomic Batch State (`state.py`)

**Files:**
- Create: `internvl_priortr_inlayer/state.py`
- Modify: `tests/test_priortr_inlayer.py`

**Interfaces:**
- Consumes: `internvl_benchmark.store.{atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl}`, `internvl_priortr_inlayer.config.{SCHEMA, config_name}`
- Produces:
  - `safe_path(root, name) -> Path`
  - `read_run(root) -> dict`
  - `initialize(root, experiment, rows, layers, mode) -> dict`
  - `BatchStore(root, run, metric, layer)` with `all_starts()`, `expected(start)`, `is_batch_complete(start)`, `load(start)`, `commit(start, rows, timing)`, `complete_rows()`, `finalized_rows()`.

- [ ] **Step 1: Append failing test to `tests/test_priortr_inlayer.py`**

```python
from internvl_priortr_inlayer.state import BatchStore, initialize, read_run


def test_batch_store_isolates_priortr_s_and_posterior_p(tmp_path):
    exports = inlayer_data.open_dual_exports(str(_make_dual_export_dir(tmp_path, 4)), expected_count=4)
    out = tmp_path / 'out'
    rows = [dict(sample_id=f's-{i}', eval_id=i, question=f'q{i}', answer=f'a{i}', feature_index=0,
                 input_ids=[1, 2, 3], image_positions=[0]) for i in range(4)]
    run = initialize(out, dict(count=4, k=4, batch_size=2, execution={'v': 1}), rows, [10], 'measure')
    assert read_run(out)['fingerprint'] == run['fingerprint']
    for m in ('priortr_s', 'posterior_p'):
        inlayer_data.save_metric_selection(out, exports[m], 10, 4)
        st = BatchStore(out, run, m, 10)
        for start in st.all_starts():
            recs = [dict(sample_id=r['sample_id'], eval_id=r['eval_id'], question=r['question'],
                         reference=r['answer'], prediction=f'{m}:{r["eval_id"]}', generated_ids=[5],
                         generated_length=1, stop_reason='eos') for r in rows[start:start + 2]]
            st.commit(start, recs, dict(attempt='a1', seconds=0.1))
        assert [r['prediction'] for r in st.complete_rows()] == [f'{m}:{i}' for i in range(4)]


def _make_dual_export_dir(tmp_path, count):
    d = tmp_path / 'dual_exp'
    _make_dual_export(d, count=count)
    return d
```

- [ ] **Step 2: Run test to verify it fails**

Run: `& 'D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe' -m pytest tests/test_priortr_inlayer.py::test_batch_store_isolates_priortr_s_and_posterior_p -v -p no:cacheprovider`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `internvl_priortr_inlayer/state.py`**

```python
"""Relative-path, checksummed per-(metric, layer) batch transactions."""
from pathlib import Path

from filelock import FileLock

from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from .config import SCHEMA, config_name


def safe_path(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Unsafe output path')
    return path


def read_run(root):
    root = Path(root)
    run = read_json(root / 'run.json')
    if run.get('schema') != SCHEMA or identity(run['experiment']) != run['fingerprint']:
        raise ValueError('Run identity mismatch')
    if digest(root / 'inputs.jsonl') != run['inputs_sha256']:
        raise ValueError('Input mapping checksum mismatch')
    rows = read_jsonl(root / 'inputs.jsonl')
    if 'mapping' in run['experiment'] and identity(rows) != run['experiment']['mapping']:
        raise ValueError('Input mapping differs from experiment')
    if 'count' in run['experiment'] and len(rows) != run['experiment']['count']:
        raise ValueError('Input count differs from experiment')
    return run


def initialize(root, experiment, rows, layers, mode):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if 'count' in experiment and len(rows) != experiment['count']:
        raise ValueError('Input count differs from experiment')
    with FileLock(str(root / 'prepare.lock')):
        if (root / 'run.json').exists():
            run = read_run(root)
            if mode == 'measure':
                raise FileExistsError('Run exists; use auto/resume or a new OUTPUT')
            if run['experiment'] != experiment or read_jsonl(root / 'inputs.jsonl') != rows:
                raise ValueError('Resume identity mismatch; choose a new OUTPUT')
        else:
            if mode == 'resume':
                raise FileNotFoundError('No run to resume')
            if (root / 'inputs.jsonl').exists() and read_jsonl(root / 'inputs.jsonl') != rows:
                raise ValueError('Orphan inputs differ')
            atomic_jsonl(root / 'inputs.jsonl', rows)
            run = dict(schema=SCHEMA, experiment=experiment, fingerprint=identity(experiment),
                       inputs_sha256=digest(root / 'inputs.jsonl'))
            atomic_json(root / 'run.json', run)
    return run


class BatchStore:
    def __init__(self, root, run, metric, layer):
        self.root = Path(root)
        self.run = run
        self.metric = metric
        self.layer = layer
        self.folder = self.root / 'configs' / config_name(metric, layer, run['experiment']['k'])
        self.inputs = read_jsonl(self.root / 'inputs.jsonl')
        self.batch = run['experiment']['batch_size']
        self.count = len(self.inputs)
        self.spec = read_json(self.folder / 'selection.json') if (self.folder / 'selection.json').exists() else None
        self.fingerprint = identity(dict(experiment=run['fingerprint'], metric=metric, layer=layer, selection=self.spec))

    def all_starts(self):
        return list(range(0, self.count, self.batch))

    def expected(self, start):
        if type(start) is not int or start < 0 or start >= self.count or start % self.batch:
            raise ValueError('Invalid batch offset')
        return self.inputs[start:start + self.batch]

    def is_batch_complete(self, start):
        return (self.folder / 'batches' / f'{start:06d}.json').exists()

    def load(self, start):
        path = self.folder / 'batches' / f'{start:06d}.json'
        if not path.exists():
            return None
        try:
            value = read_json(path)
            payload = value['payload']
            if identity(payload) != value['sha256'] or payload['fingerprint'] != self.fingerprint:
                raise ValueError('Batch checksum/identity mismatch')
            self._check(start, payload['rows'])
        except (KeyError, TypeError) as exc:
            raise ValueError('Corrupt batch receipt') from exc
        return payload

    def _check(self, start, rows):
        expected = self.expected(start)
        if len(rows) != len(expected) or any(any(row.get(k) != source[k] for k in ('sample_id', 'eval_id'))
                                              for row, source in zip(rows, expected)):
            raise ValueError('Batch sample IDs/order differ')
        for row, source in zip(rows, expected):
            if 'answer' in source and row.get('reference') != source['answer']:
                raise ValueError('Prediction reference differs from prepared answer')
            if 'question' in source and row.get('question') != source['question']:
                raise ValueError('Prediction question differs from prepared input')

    def commit(self, start, rows, timing):
        self._check(start, rows)
        if self.load(start) is not None:
            raise ValueError('Batch already committed')
        payload = dict(fingerprint=self.fingerprint, start=start, rows=rows, timing=timing)
        atomic_json(self.folder / 'batches' / f'{start:06d}.json', dict(payload=payload, sha256=identity(payload)))

    def complete_rows(self):
        result = []
        for start in self.all_starts():
            value = self.load(start)
            if value is None:
                raise ValueError(f'Incomplete config {self.metric} layer {self.layer}, batch {start}')
            result.extend(value['rows'])
        return result

    def finalized_rows(self):
        meta = read_json(self.folder / 'complete.json')
        path = self.folder / 'predictions.jsonl'
        if meta['fingerprint'] != self.fingerprint or digest(path) != meta['predictions_sha256']:
            raise ValueError('Final predictions checksum/identity mismatch')
        rows = read_jsonl(path)
        if len(rows) != self.count or meta['count'] != self.count:
            raise ValueError('Final coverage differs')
        for start in self.all_starts():
            self._check(start, rows[start:start + self.batch])
        if (self.folder / 'batches').exists() and rows != self.complete_rows():
            raise ValueError('Final predictions differ from committed batches')
        return rows
```

- [ ] **Step 4: Run test to verify it passes**

Run: `& 'D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe' -m pytest tests/test_priortr_inlayer.py -v -p no:cacheprovider`
Expected: `4 passed`

- [ ] **Step 5: Commit**

```bash
git add internvl_priortr_inlayer/state.py tests/test_priortr_inlayer.py
git commit -m "feat(priortr_inlayer): add per-(metric, layer) atomic BatchStore"
```

---

### Task 4: Offline In-Layer Pruning Engine & Numerical Preflight (`engine.py`)

**Files:**
- Create: `internvl_priortr_inlayer/engine.py`
- Modify: `tests/test_priortr_inlayer.py`

**Interfaces:**
- Consumes:
  - `internvl_benchmark.adapter.{build_adapter, efficient_attention, fuse_and_compact}`
  - `internvl_online_pruning.engine.{LayerBuffers, _compact, _bias}`
  - `internvl_analysis.parity.compare_logits`
  - `internvl_priortr_inlayer.config.{GENERATION, MAX_PRUNE_LAYER, VISUAL}`
- Produces:
  - `InLayerPruningSession(model, prune_after_layer, keep, *, batch_capacity, max_prompt_length, max_new_tokens=512, visual_tokens=VISUAL)`
  - `generate_batch(model, tokenizer, rows, projected, *, prune_after_layer, keep, session=None, max_new_tokens=512, force_steps=False)` (expects each `row` in `rows` to have `row['selection']` of length `keep`)
  - `numerical_preflight(model, tokenizer, rows, cache, selections, prune_after_layer, batch_size, session, progress=None) -> dict`

- [ ] **Step 1: Implement `internvl_priortr_inlayer/engine.py`**

```python
"""Offline in-layer physical pruning for InternLM2 using precomputed visual token indices.

Layers 0..prune_after_layer run with all 1,536 visual tokens and full KV cache.
Right before layer prune_after_layer + 1, visual tokens are physically compacted to the
precomputed Top-K indices while preserving exact original RoPE position_ids.
Layers prune_after_layer + 1..23 run prefill and decode with compacted KV cache.
"""
import gc
import importlib
import types

import torch
from torch.nn import functional as F
from transformers import GenerationConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

from internvl_benchmark.adapter import build_adapter, efficient_attention, fuse_and_compact
from internvl_online_pruning.engine import LayerBuffers, _bias, _compact
from .config import GENERATION, MAX_PRUNE_LAYER, VISUAL

LOGIT_ATOL = 0.1
LOGIT_RTOL = 0.01


class InLayerPruningSession:
    def __init__(self, model, prune_after_layer, keep, *, batch_capacity, max_prompt_length,
                 max_new_tokens=512, visual_tokens=VISUAL):
        if type(prune_after_layer) is not int or not 0 <= prune_after_layer <= MAX_PRUNE_LAYER:
            raise ValueError(f'prune_after_layer must be an int in 0..{MAX_PRUNE_LAYER}')
        if type(keep) is not int or not 1 <= keep <= visual_tokens:
            raise ValueError(f'keep must be an int in 1..{visual_tokens}')
        self.model = build_adapter(model)
        self.prune_after_layer = prune_after_layer
        self.prune_before = prune_after_layer + 1
        self.keep = keep
        self.total = visual_tokens
        self.batch_capacity = batch_capacity
        self.max_prompt_length = max_prompt_length
        self.max_new_tokens = max_new_tokens
        self.saved_forward = model.forward
        self.saved_prepare = model.prepare_inputs_for_generation
        self.saved_attention = [layer.attention.forward for layer in model.model.layers]

        capacities = []
        for i in range(len(model.model.layers)):
            n_vis = self.total if i < self.prune_before else self.keep
            capacities.append(max_prompt_length - self.total + n_vis + max_new_tokens - 1)
        if min(capacities) < 1:
            raise ValueError('Invalid maximum prompt length')

        self.cache = LayerBuffers(batch_capacity, capacities)
        self._context = None
        self._groups = {}
        self._source = None
        self._selected = None
        self._steps = 0
        self._bad_logits = None
        self.layer_counts = []
        self.activate()

    def activate(self):
        session = self

        def forward(model, input_ids=None, attention_mask=None, position_ids=None,
                    past_key_values=None, inputs_embeds=None, use_cache=True, return_dict=True, **kwargs):
            if not use_cache:
                raise ValueError('Use session.recompute for uncached oracle')
            if past_key_values is None:
                logits, past = session._prefill_active()
            else:
                if (len(past_key_values) != len(session.cache.used)
                        or any(p[0].shape[-2] != session.cache.used[i]
                               or p[0].data_ptr() != session.cache.views(i)[0].data_ptr()
                               for i, p in enumerate(past_key_values))):
                    raise ValueError('Foreign/stale layer cache')
                logits = session.decode(input_ids, positions=position_ids)
                past = tuple(session.cache.views(i) for i in range(len(session.cache.used)))
            result = CausalLMOutputWithPast(logits=logits, past_key_values=past)
            return result if return_dict else result.to_tuple()

        def prepare(model, input_ids, past_key_values=None, inputs_embeds=None, attention_mask=None, **kwargs):
            if past_key_values is None:
                return dict(inputs_embeds=inputs_embeds, input_ids=None, attention_mask=attention_mask, use_cache=True)
            step = input_ids.shape[1] - session.prompt_width
            return dict(input_ids=input_ids[:, -1:], position_ids=session.original_lengths[:, None] + step - 1,
                        past_key_values=past_key_values, use_cache=True)

        self.model.forward = types.MethodType(forward, self.model)
        self.model.prepare_inputs_for_generation = types.MethodType(prepare, self.model)
        for i, layer in enumerate(self.model.model.layers):
            def attention(attn, hidden_states, attention_mask=None, position_ids=None,
                          past_key_value=None, output_attentions=False, use_cache=False, _i=i, **kw):
                if self._context is None:
                    return self.saved_attention[_i](
                        hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                        past_key_value=past_key_value, output_attentions=output_attentions, use_cache=use_cache, **kw)
                return self._attention(_i, attn, hidden_states, attention_mask, position_ids, use_cache)
            layer.attention.forward = types.MethodType(attention, layer.attention)

    def close(self):
        self.model.forward = self.saved_forward
        self.model.prepare_inputs_for_generation = self.saved_prepare
        for layer, forward in zip(self.model.model.layers, self.saved_attention):
            layer.attention.forward = forward
        self._context = None
        self._source = None
        self._selected = None

    def _input(self, rows, projected):
        fused = fuse_and_compact(self.model, rows, projected, topk=False)
        valid = fused['attention_mask'].bool()
        b, t = valid.shape
        device = valid.device
        image = torch.full((b, t), -1, device=device, dtype=torch.long)
        selected = torch.empty((b, self.keep), device=device, dtype=torch.long)
        for i, row in enumerate(rows):
            offset = t - len(row['input_ids'])
            p = torch.as_tensor(row['image_positions'], device=device, dtype=torch.long) + offset
            if p.numel() != self.total:
                raise ValueError('Visual geometry mismatch')
            image[i, p] = torch.arange(self.total, device=device)
            sel = torch.as_tensor(row['selection'], device=device, dtype=torch.long).reshape(-1)
            if sel.numel() != self.keep or (sel < 0).any() or (sel >= self.total).any():
                raise ValueError('Invalid precomputed selection length/range')
            selected[i] = sel
        state = dict(
            hidden=fused['inputs_embeds'],
            valid=valid,
            pos=fused['prompt_positions'],
            question=torch.zeros_like(valid),
            image=image,
            camera=torch.where(image >= 0, image // (self.total // 6), -1),
        )
        bound = max(self.max_prompt_length + self.max_new_tokens, self.model.config.max_position_embeddings)
        for layer in self.model.model.layers:
            layer.attention._rope_seq_len = bound
        return state, fused, selected

    def _attention(self, index, attn, hidden, bias, pos, use_cache):
        b, t, _ = hidden.shape
        g, d, h = attn.num_key_value_groups, attn.head_dim, attn.num_key_value_heads
        packed = attn.wqkv(hidden).view(b, t, h, g + 2, d)
        q = packed[..., :g, :].reshape(b, t, h * g, d).transpose(1, 2)
        k, v = packed[..., -2, :].transpose(1, 2), packed[..., -1, :].transpose(1, 2)
        module = importlib.import_module(type(attn).__module__)
        cos, sin = attn.rotary_emb(v, seq_len=attn._rope_seq_len)
        q, k = module.apply_rotary_pos_emb(q, k, cos, sin, pos)
        if use_cache:
            k, v = self.cache.append(index, k, v)
        present = (k, v) if use_cache else None
        k = module.repeat_kv(k, g)
        v = module.repeat_kv(v, g)
        with efficient_attention(hidden.device):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False, dropout_p=0.0)
        return attn.wo(out.transpose(1, 2).reshape(b, t, attn.hidden_size)), None, present

    def _head(self, hidden):
        logits = self.model.output(self.model.model.norm(hidden[:, -1:])).float()
        self._bad_logits |= ~torch.isfinite(logits).all()
        return logits

    def _run_prefill(self, state, selected, *, use_cache, record=True):
        counts = []
        past = []
        biases = {}
        self._bad_logits = torch.zeros((), dtype=torch.bool, device=state['hidden'].device)
        count = self.total
        try:
            for i, layer in enumerate(self.model.model.layers):
                if i == self.prune_before:
                    state = _compact(state, selected, self.total)
                    count = self.keep
                counts.append(count)
                if count not in biases:
                    biases[count] = _bias(state['valid'], state['hidden'].dtype)
                    if use_cache:
                        b, t = state['valid'].shape
                        capacity = self.cache.capacities[i]
                        mask = state['hidden'].new_zeros((self.batch_capacity, 1, 1, ((capacity + 7) // 8) * 8))
                        mask[:b, 0, 0, :t].masked_fill_(~state['valid'], torch.finfo(mask.dtype).min)
                        self._groups[count] = dict(bias=mask, prefix=t, batch=b)
                self._context = dict(state=state)
                output = layer(state['hidden'], attention_mask=biases[count], position_ids=state['pos'], use_cache=use_cache)
                state = dict(state, hidden=output[0])
                if use_cache:
                    past.append(self.cache.adopt(i, output[-1]))
            logits = self._head(state['hidden'])
        finally:
            self._context = None
        if record:
            self.layer_counts = counts
        return logits, tuple(past)

    def _prefill_active(self):
        self.cache.reset()
        self._groups = {}
        self._steps = 0
        return self._run_prefill(self._source, self._selected, use_cache=True)

    @torch.inference_mode()
    def prefill(self, rows, projected, *, use_cache=True):
        state, fused, selected = self._input(rows, projected)
        self.original_lengths = fused['original_lengths']
        self.prompt_width = fused['input_ids'].shape[1]
        self._source = state
        self._selected = selected
        self.cache.reset()
        self._groups = {}
        self._steps = 0
        return self._run_prefill(state, selected, use_cache=use_cache)

    @torch.inference_mode()
    def decode(self, token, positions=None):
        if token.ndim == 1:
            token = token[:, None]
        b = token.shape[0]
        positions = self.original_lengths[:, None] + self._steps if positions is None else positions
        hidden = self.model.get_input_embeddings()(token)
        masks = {}
        for group, g in self._groups.items():
            size = g['prefix'] + self._steps + 1
            masks[group] = g['bias'][:b, :, :, :size]
        try:
            self._context = dict(decode=True)
            for i, layer in enumerate(self.model.model.layers):
                output = layer(hidden, attention_mask=masks[self.layer_counts[i]], position_ids=positions,
                               past_key_value=self.cache.views(i), use_cache=True)
                hidden = output[0]
                self.cache.adopt(i, output[-1])
            logits = self._head(hidden)
            self._steps += 1
        finally:
            self._context = None
        return logits

    @torch.inference_mode()
    def recompute(self, rows, projected, generated_ids):
        state, fused, selected = self._input(rows, projected)
        b, n = generated_ids.shape
        device = state['hidden'].device
        ids = generated_ids.to(device)
        state = dict(state)
        state['hidden'] = torch.cat((state['hidden'], self.model.get_input_embeddings()(ids)), 1)
        for key in ('valid', 'question', 'image', 'camera', 'pos'):
            if key == 'valid':
                tail = torch.ones((b, n), device=device, dtype=torch.bool)
            elif key == 'question':
                tail = torch.zeros((b, n), device=device, dtype=torch.bool)
            elif key == 'pos':
                tail = fused['original_lengths'][:, None] + torch.arange(n, device=device)[None]
            else:
                tail = torch.full((b, n), -1, device=device, dtype=torch.long)
            state[key] = torch.cat((state[key], tail), 1)
        return self._run_prefill(state, selected, use_cache=False, record=False)[0]


@torch.inference_mode()
def generate_batch(model, tokenizer, rows, projected, *, prune_after_layer, keep, session=None,
                   max_new_tokens=512, force_steps=False):
    own = session is None
    if own:
        session = InLayerPruningSession(
            model, prune_after_layer, keep, batch_capacity=len(rows),
            max_prompt_length=max(len(r['input_ids']) for r in rows), max_new_tokens=max_new_tokens)
    if max_new_tokens > session.max_new_tokens:
        raise ValueError('Generation exceeds KV capacity')
    state, fused, selected = session._input(rows, projected)
    session._source = state
    session._selected = selected
    session.original_lengths = fused['original_lengths']
    session.prompt_width = fused['input_ids'].shape[1]
    policy = dict(GENERATION, max_new_tokens=max_new_tokens)
    if force_steps:
        policy['min_new_tokens'] = max_new_tokens
    try:
        result = model.generate(
            input_ids=fused['input_ids'], inputs_embeds=fused['inputs_embeds'],
            attention_mask=fused['attention_mask'], generation_config=GenerationConfig(**policy),
        )[:, session.prompt_width:].cpu().tolist()
        if bool(session._bad_logits):
            raise ValueError('Nonfinite generation logits')
        records = []
        for ids in result:
            stopped = policy['eos_token_id'] in ids
            if stopped:
                ids = ids[:ids.index(policy['eos_token_id']) + 1]
            records.append(dict(prediction=tokenizer.decode(ids, skip_special_tokens=True),
                                generated_ids=ids, generated_length=len(ids),
                                stop_reason='eos' if stopped else 'length'))
        return records
    finally:
        session._context = None
        session._source = None
        session._selected = None
        if own:
            session.close()


@torch.inference_mode()
def numerical_preflight(model, tokenizer, rows, cache, selections, prune_after_layer, batch_size, session, progress=None):
    from internvl_analysis.parity import compare_logits

    weight = model.get_input_embeddings().weight
    if weight.device.type != 'cuda':
        raise RuntimeError('Production numerical preflight requires CUDA')
    if len(model.model.layers) != 24 or getattr(model.config, 'hidden_size', None) != 2048:
        raise RuntimeError('Expected 24-layer hidden2048 InternLM2')
    if any(p.is_floating_point() and p.dtype != torch.float16 for p in model.parameters()):
        raise RuntimeError('FP16 model weights required')

    report = dict(device=str(weight.device), dtype='float16', prune_after_layer=prune_after_layer,
                  top_k=int(selections.shape[1]), batch_size=batch_size, atol=LOGIT_ATOL, rtol=LOGIT_RTOL, checks={})

    def mark(name, value):
        report['checks'][name] = value
        if progress is not None:
            progress(name)

    ordered = sorted(range(len(rows)), key=lambda i: (len(rows[i]['input_ids']), rows[i]['sample_id']))
    probes = list(dict.fromkeys([ordered[0], ordered[-1]]))[:min(2, batch_size)]
    for idx in probes:
        row = dict(rows[idx], selection=selections[idx].tolist())
        feat = [cache[row['feature_index']]]
        logits, past = session.prefill([row], feat)
        full_len = len(row['input_ids'])
        pruned_len = full_len - VISUAL + len(row['selection'])
        for li, (k_t, _) in enumerate(past):
            expected_len = full_len if li <= prune_after_layer else pruned_len
            if k_t.shape[-2] != expected_len:
                raise RuntimeError(f'Layer {li} KV length {k_t.shape[-2]} != expected {expected_len}')
        tokens = torch.empty((1, 0), dtype=torch.long, device=logits.device)
        prefixes = [(tokens.clone(), logits.detach().cpu())]
        for _ in range(4):
            tok = logits[:, -1].argmax(-1, keepdim=True)
            tokens = torch.cat((tokens, tok), dim=1)
            logits = session.decode(tok)
            prefixes.append((tokens.clone(), logits.detach().cpu()))
        for ids, cached in prefixes:
            ref = session.recompute([row], feat, ids).detach().cpu()
            mark(f'cached_{idx}_step{ids.shape[1]}', compare_logits(cached.float(), ref.float(), atol=LOGIT_ATOL, rtol=LOGIT_RTOL))
        del past, logits, prefixes

    stress_ids = list(reversed(ordered[-batch_size:]))
    stress_rows = [dict(rows[i], selection=selections[i].tolist()) for i in stress_ids]
    stress_feats = [cache[r['feature_index']] for r in stress_rows]
    if progress is not None:
        progress(f'Stress batch {len(stress_rows)}, L={prune_after_layer}, K={selections.shape[1]}, 512 decode steps')
    torch.cuda.reset_peak_memory_stats(weight.device)
    out = generate_batch(model, tokenizer, stress_rows, stress_feats,
                         prune_after_layer=prune_after_layer, keep=int(selections.shape[1]),
                         session=session, max_new_tokens=512, force_steps=True)
    if any(r['generated_length'] != 512 and r['stop_reason'] != 'eos' for r in out):
        raise RuntimeError('Stress batch did not complete 512 steps')
    report['peak_vram_bytes'] = int(torch.cuda.max_memory_allocated(weight.device))
    gc.collect()
    torch.cuda.empty_cache()
    return report
```

- [ ] **Step 2: Verify `engine.py` syntax**

Run: `python -c "import ast; from pathlib import Path; ast.parse(Path('internvl_priortr_inlayer/engine.py').read_text(encoding='utf-8')); print('engine AST OK')"`
Expected: `engine AST OK`

- [ ] **Step 3: Commit**

```bash
git add internvl_priortr_inlayer/engine.py
git commit -m "feat(priortr_inlayer): add offline InLayerPruningSession and CUDA preflight"
```

---

### Task 5: Worker, Runtime Controller & Reporting (`worker.py`, `runtime.py`, `reporting.py`)

**Files:**
- Create: `internvl_priortr_inlayer/worker.py`
- Create: `internvl_priortr_inlayer/runtime.py`
- Create: `internvl_priortr_inlayer/reporting.py`
- Modify: `tests/test_priortr_inlayer.py`

**Interfaces:**
- Consumes:
  - `internvl_priortr_inlayer.{config, data, state, engine}`
  - `internvl_priortr_benchmark.runtime.{_model_for_export}` (read-only)
  - `internvl_analysis.{cache, checkpoint, inputs, runtime}` (read-only)
  - `internvl_benchmark.{adapter, cache, scoring, store}` (read-only)
- Produces:
  - `worker.execute_layer(root, run, metric, layer, rows, model, tokenizer, cache, attempt, *, rank, generate_fn=None, progress=..., check=...)`
  - `runtime.{resolve_mode, prepare_run, launch_workers, wait_workers, ensure_idle, pid_alive}`
  - `reporting.{finalize_results, score_results, bundle_results}`

- [ ] **Step 1: Implement `internvl_priortr_inlayer/worker.py`**

```python
"""One model per GPU: GPU 0 runs priortr_s across all requested layers; GPU 1 runs posterior_p."""
import argparse
import os
from pathlib import Path
import threading
import time

import numpy as np
from filelock import FileLock

from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from .data import read_metric_selection
from .state import BatchStore, read_run


def check_attempt(root, rank, attempt, ranks):
    root = Path(root)
    abort = root / 'attempts' / attempt / 'abort.json'
    if abort.exists():
        raise RuntimeError(f'Benchmark attempt aborted: {read_json(abort)["error"]}')
    from .runtime import pid_alive
    for peer in ranks:
        if peer == rank:
            continue
        state_path = root / f'status{peer}.json'
        pid_path = root / f'worker{peer}.json'
        if not state_path.exists():
            continue
        state = read_json(state_path)
        if state.get('attempt') != attempt:
            continue
        if state.get('state') == 'failed':
            raise RuntimeError(f'GPU {peer} failed: {state.get("error")}')
        if state.get('state') != 'done' and pid_path.exists():
            record = read_json(pid_path)
            if record.get('attempt') == attempt and not pid_alive(record['pid']):
                raise RuntimeError(f'GPU {peer} exited abruptly; inspect its worker log')


def execute_layer(root, run, metric, layer, rows, model, tokenizer, cache, attempt, *, rank=0,
                  session=None, generate_fn=None, progress=lambda **k: None, check=lambda: None):
    if generate_fn is None:
        from .engine import generate_batch as _gb

        def generate_fn(m, tok, batch, feats):
            return _gb(m, tok, batch, feats, prune_after_layer=layer, keep=run['experiment']['k'], session=session)

    root = Path(root)
    store = BatchStore(root, run, metric, layer)
    exp = run['experiment']
    folder = store.folder
    selection = read_metric_selection(root, metric, layer, len(rows), exp['k'])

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
    with FileLock(str(folder / 'config.lock'), timeout=0):
        sync()
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        started_layer = time.monotonic()
        for start in store.all_starts():
            check()
            old = store.load(start)
            if old is not None:
                processed += len(old['rows'])
                progress(metric=metric, layer=layer, processed=processed, stage='generation', resumed=True)
                continue
            sync()
            began = time.monotonic()
            progress(metric=metric, layer=layer, processed=processed, stage='generation', batch_start=time.time())
            batch = [dict(r, selection=selection[start + i].tolist())
                     for i, r in enumerate(rows[start:start + exp['batch_size']])]
            features = [cache[r['feature_index']] for r in batch]
            if any(np.asarray(a).shape != (6, 256, 2048) or np.asarray(a).dtype != np.float16
                   or not np.isfinite(a).all() for a in features):
                raise ValueError('Invalid projected cache batch')
            generated = generate_fn(model, tokenizer, batch, features)
            if len(generated) != len(batch):
                raise ValueError('Generation count differs')
            records = [dict(value, sample_id=r['sample_id'], eval_id=r['eval_id'],
                            question=r['question'], reference=r['answer'])
                       for r, value in zip(batch, generated)]
            store.commit(start, records, dict(attempt=attempt, rank=rank, seconds=time.monotonic() - began))
            sync()
            atomic_json(folder / 'attempts' / f'{attempt}-{start:06d}.json',
                        dict(start=start, end=start + len(batch), seconds=time.monotonic() - began))
            processed += len(batch)
            progress(metric=metric, layer=layer, processed=processed, stage='generation', batch_start=None)
            del features, batch, generated
        seconds = time.monotonic() - started_layer
        result = store.complete_rows()
        atomic_jsonl(folder / 'predictions.jsonl', result)
        atomic_json(folder / 'complete.json', dict(fingerprint=store.fingerprint, count=len(result),
                                                   predictions_sha256=digest(folder / 'predictions.jsonl')))
        peak = int(torch.cuda.max_memory_allocated(device)) if on_cuda else 0
    progress(metric=metric, layer=layer, processed=processed, stage='config_done', peak_vram_bytes=peak)
    return dict(metric=metric, layer=layer, processed=processed, seconds=seconds, peak_vram_bytes=peak)


def run_worker(root, rank, attempt):
    root = Path(root)
    run = read_run(root)
    schedule = read_json(root / 'attempts' / attempt / 'schedule.json')
    entry = next(a for a in schedule['assignments'] if a['rank'] == rank)
    metric = entry['metric']
    assigned_layers = entry['layers']
    active_ranks = [a['rank'] for a in schedule['assignments']]
    status = dict(rank=rank, metric=metric, attempt=attempt, state='loading', stage='loading_model',
                  processed=0, done_questions=0, completed_layers=[], heartbeat=time.time(), pid=os.getpid())
    lock = FileLock(str(root / f'worker{rank}.lock'), timeout=0)
    with lock:
        stop = threading.Event()
        guard = threading.Lock()

        def update(**value):
            with guard:
                status.update(value, heartbeat=time.time())
                atomic_json(root / f'status{rank}.json', status)

        def heartbeat():
            while not stop.wait(5):
                update()

        update()
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()

        def check():
            check_attempt(root, rank, attempt, active_ranks)

        try:
            from .runtime import assert_execution, pid_alive
            assert_execution(run)
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA required')
            torch.cuda.set_device(0)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

            execution = read_json(root / 'execution.json')
            if execution.get('is_merged', True):
                from internvl_analysis.checkpoint import load_merged
                model = load_merged(execution['model_dir'], 'cuda:0')
            else:
                from internvl_benchmark.adapter import build_adapter, load_llm
                model = build_adapter(load_llm(execution['model_dir'], 'cuda:0')).requires_grad_(False)
            model.eval().requires_grad_(False)
            if hasattr(model, 'gradient_checkpointing_disable'):
                model.gradient_checkpointing_disable()

            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                execution['model_dir'], trust_remote_code=True, use_fast=False, local_files_only=True)
            from internvl_benchmark.cache import CacheReader
            reader = CacheReader(execution['cache_receipt'])
            rows = read_jsonl(root / 'inputs.jsonl')
            k = run['experiment']['k']
            batch_size = run['experiment']['batch_size']
            max_prompt = max(len(r['input_ids']) for r in rows)

            from .engine import InLayerPruningSession, numerical_preflight
            first_layer = assigned_layers[0]
            first_sel = read_metric_selection(root, metric, first_layer, len(rows), k)
            pre_session = InLayerPruningSession(
                model, first_layer, k, batch_capacity=batch_size, max_prompt_length=max_prompt, max_new_tokens=512)
            try:
                report = numerical_preflight(
                    model, tokenizer, rows, reader, first_sel, first_layer, batch_size, pre_session,
                    progress=lambda detail: update(stage='preflight', detail=detail))
            finally:
                pre_session.close()
            atomic_json(root / 'attempts' / attempt / f'preflight{rank}.json', report)
            update(state='ready', stage='preflight_passed')

            while not (root / 'attempts' / attempt / 'go.json').exists():
                check()
                if time.time() - schedule['created_at'] > 3600:
                    raise RuntimeError('Preflight barrier timed out')
                for peer in active_ranks:
                    rec = root / f'worker{peer}.json'
                    if rec.exists() and not pid_alive(read_json(rec)['pid']):
                        raise RuntimeError(f'GPU {peer} exited before barrier')
                time.sleep(1)

            update(state='running')
            env = dict(torch=torch.__version__, transformers=__import__('transformers').__version__,
                       gpu=torch.cuda.get_device_name(), dtype='float16', backend='inlayer-adapted-sdpa',
                       metric=metric, schedule_fingerprint=identity(schedule))
            atomic_json(root / 'attempts' / attempt / f'environment{rank}.json', env)

            done_before = 0
            for layer in assigned_layers:
                check()
                base = done_before
                session = InLayerPruningSession(
                    model, layer, k, batch_capacity=batch_size, max_prompt_length=max_prompt, max_new_tokens=512)
                try:
                    def progress(**value):
                        update(done_questions=base + value.get('processed', 0), **value)

                    res = execute_layer(root, run, metric, layer, rows, model, tokenizer, reader, attempt,
                                        rank=rank, session=session, progress=progress, check=check)
                finally:
                    session.close()
                done_before += res['processed']
                atomic_json(root / 'attempts' / attempt / f'timing{rank}_{metric}_{layer}.json',
                            dict(metric=metric, layer=layer, rank=rank, seconds=res['seconds'],
                                 peak_vram_bytes=res['peak_vram_bytes']))
                update(completed_layers=[*status['completed_layers'], layer], done_questions=done_before)
            update(state='done', stage='done')
        except BaseException as exc:
            update(state='failed', stage='failed', error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            stop.set()
            thread.join(timeout=6)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    p.add_argument('--rank', type=int, required=True)
    p.add_argument('--attempt', required=True)
    a = p.parse_args()
    run_worker(a.output, a.rank, a.attempt)


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: Implement `internvl_priortr_inlayer/runtime.py`**

```python
"""Controller for dual-GPU in-layer PriorTR benchmark: GPU 0 = priortr_s, GPU 1 = posterior_p."""
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid

from filelock import FileLock

from internvl_benchmark.store import atomic_json, digest, identity, read_json
from internvl_priortr_benchmark.runtime import _model_for_export
from .config import COUNT, GENERATION, METRICS, build_dual_schedule, validate_options
from .state import BatchStore, initialize, read_run

_PROCESSES = {}


def execution_identity():
    root = Path(__file__).resolve().parents[1]
    files = [f'internvl_priortr_inlayer/{n}.py' for n in ('config', 'data', 'state', 'engine', 'worker', 'runtime')]
    files += ['internvl_online_pruning/engine.py', 'internvl_benchmark/adapter.py', 'internvl_analysis/parity.py']
    return dict(sources={n: digest(root / n) for n in files},
                versions={n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'tokenizers', 'numpy', 'safetensors')})


def assert_execution(run):
    if run['experiment']['execution'] != execution_identity():
        raise ValueError('Inference code/library identity changed; choose a new OUTPUT')


def pid_alive(pid):
    if pid in _PROCESSES:
        return _PROCESSES[pid].poll() is None
    stat = Path(f'/proc/{pid}/stat')
    if stat.exists() and stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def ensure_idle(root):
    root = Path(root)
    for path in root.glob('worker[01].json'):
        if pid_alive(read_json(path)['pid']):
            raise RuntimeError('Worker still running; reconnect with wait_workers, do not change schedule')
    from scripts.kaggle_source_setup import ensure_no_workers
    ensure_no_workers([root])


def _config_complete(root, run, metric, layer):
    store = BatchStore(root, run, metric, layer)
    if (store.folder / 'complete.json').exists():
        store.finalized_rows()
        return True
    if not all(store.is_batch_complete(s) for s in store.all_starts()):
        return False
    store.complete_rows()
    return True


def resolve_mode(output, mode, layers, k, batch_size):
    if mode not in ('auto', 'measure', 'resume', 'report'):
        raise ValueError('Unknown RUN_MODE')
    root = Path(output)
    if mode == 'report':
        run = read_run(root)
        chosen = list(layers) if layers else read_json(root / 'requested.json')['layers']
        validate_options(chosen, run['experiment']['k'], run['experiment']['batch_size'])
        if not all(_config_complete(root, run, m, l) for m in METRICS for l in chosen):
            raise ValueError('Report requires completed requested configs for both priortr_s and posterior_p')
        return 'report'
    layers, k, batch_size = validate_options(layers, k, batch_size)
    if not (root / 'run.json').exists():
        if mode == 'resume':
            raise FileNotFoundError('No run to resume')
        return 'measure'
    run = read_run(root)
    if mode == 'measure':
        raise FileExistsError('Run exists; use auto/resume or new OUTPUT')
    if run['experiment']['k'] != k or run['experiment']['batch_size'] != batch_size:
        raise ValueError('K/batch changed; choose a new OUTPUT')
    return 'report' if all(_config_complete(root, run, m, l) for m in METRICS for l in layers) else 'resume'


def prepare_run(output, *, layer_ids, top_k=64, batch_size=8, score_input='', projected_cache_input='',
                merged_model_input='', base_input='', prepared_input='', mode='auto', source_identity=None):
    layers, k, batch = validate_options(layer_ids, top_k, batch_size)
    root = Path(output).resolve()
    resolved = resolve_mode(root, mode, layers, k, batch)
    if resolved == 'report':
        ensure_idle(root)
        atomic_json(root / 'requested.json', dict(layers=layers, metrics=list(METRICS), mode='report'))
        return root / 'run.json'
    ensure_idle(root)
    if (root / 'run.json').exists():
        assert_execution(read_run(root))
    from .data import align_rows, open_dual_exports, save_metric_selection
    exports = open_dual_exports(score_input, progress=True)
    primary = exports[METRICS[0]]
    measurement = primary.measurement
    from internvl_analysis.cache import cache_identity, validate_analysis_cache
    from internvl_analysis.runtime import find_cache
    cache = validate_analysis_cache(find_cache(projected_cache_input), model_identity=measurement['model']['base'])
    if cache_identity(cache) != measurement['cache']:
        raise ValueError('Cache identity differs from the PriorTR score producer')
    root.mkdir(parents=True, exist_ok=True)
    execution, artifacts = _model_for_export(primary, root, merged_model_input, base_input, prepared_input)
    from internvl_analysis.inputs import prepare_test_inputs
    rows = prepare_test_inputs(artifacts, cache)
    align_rows(rows, primary.manifest)
    from internvl_benchmark.scoring import metric_preflight
    scoring = metric_preflight()
    exp = dict(count=COUNT, k=k, batch_size=batch, metrics=list(METRICS), generation=GENERATION,
               model=measurement['model'], export_fingerprint=primary.manifest['fingerprint'],
               score_sha256={m: exports[m].score_sha256 for m in METRICS},
               cache=cache_identity(cache), prepared=measurement['prepared'], mapping=identity(rows),
               execution=execution_identity(), selection='global_stable_descending_score_original_order',
               prune='inlayer_after_L_before_L_plus_1_original_rope')
    initialize(root, exp, rows, layers, resolved)
    for m in METRICS:
        for layer in layers:
            save_metric_selection(root, exports[m], layer, k)
    atomic_json(root / 'execution.json', dict(model_dir=execution['model_dir'], is_merged=execution['is_merged'], cache_receipt=cache))
    atomic_json(root / 'requested.json', dict(layers=layers, metrics=list(METRICS), mode=resolved))
    atomic_json(root / 'provenance.json', dict(source=source_identity or {}, score_path=str(primary.path),
                                               model_dir=execution['model_dir'], scoring_preflight=scoring))
    return root / 'run.json'


def launch_workers(path):
    root = Path(path).resolve().parent
    run = read_run(root)
    layers = read_json(root / 'requested.json')['layers']
    assert_execution(run)
    with FileLock(str(root / 'launch.lock'), timeout=0):
        active = root / 'active.json'
        if active.exists():
            old = read_json(active)
            ranks = [a['rank'] for a in old.get('assignments', [])]
            records = [read_json(root / f'worker{r}.json') for r in ranks if (root / f'worker{r}.json').exists()]
            live = [r for r in records if r.get('attempt') == old['id'] and pid_alive(r['pid'])]
            if live:
                if old['layers'] != layers:
                    raise RuntimeError('Cannot change a live schedule')
                return old
        ensure_idle(root)
        pending_by_metric = {m: [l for l in layers if not _config_complete(root, run, m, l)] for m in METRICS}
        plan = build_dual_schedule(pending_by_metric)
        if not plan['assignments']:
            return dict(id=None, mode='empty', assignments=[], layers=layers)
        if not (root / 'execution.json').exists():
            raise ValueError('Prepare artifacts before launch')
        schedule = dict(id=uuid.uuid4().hex, created_at=time.time(), layers=layers,
                        fingerprint=run['fingerprint'], **plan)
        attempt = root / 'attempts' / schedule['id']
        atomic_json(attempt / 'schedule.json', schedule)
        atomic_json(active, schedule)
        registry = Path(tempfile.gettempdir()) / 'internvl-topk-processes'
        registry.mkdir(parents=True, exist_ok=True)
        launched = []
        source = Path(__file__).resolve().parents[1]
        try:
            for entry in schedule['assignments']:
                rank = entry['rank']
                metric = entry['metric']
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONUNBUFFERED='1')
                env['PYTHONPATH'] = str(source) + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
                log = attempt / f'worker{rank}.log'
                atomic_json(root / f'status{rank}.json', dict(rank=rank, metric=metric, attempt=schedule['id'],
                                                              state='launched', heartbeat=time.time(), processed=0,
                                                              done_questions=0, completed_layers=[]))
                with log.open('ab') as stream:
                    p = subprocess.Popen([sys.executable, '-m', 'internvl_priortr_inlayer.worker',
                                          '--output', str(root), '--rank', str(rank), '--attempt', schedule['id']],
                                         cwd=str(source), env=env, stdout=stream, stderr=subprocess.STDOUT)
                _PROCESSES[p.pid] = p
                launched.append(p)
                record = dict(pid=p.pid, rank=rank, metric=metric, attempt=schedule['id'], log=str(log), output=str(root))
                atomic_json(root / f'worker{rank}.json', record)
                atomic_json(registry / f'worker-{p.pid}.json', record)
        except BaseException:
            for p in launched:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
            raise
        return schedule


def wait_workers(path, poll_interval=1):
    from tqdm.auto import tqdm
    root = Path(path).resolve().parent
    run = read_run(root)
    if not (root / 'active.json').exists():
        return
    schedule = read_json(root / 'active.json')
    assignments = schedule.get('assignments', [])
    if not assignments:
        return
    count = run['experiment']['count']
    bars = {
        a['rank']: tqdm(total=count * len(a['layers']), desc=f"GPU {a['rank']} ({a['metric']})",
                        unit='question', position=pos)
        for pos, a in enumerate(assignments)
    }
    total_bar = tqdm(total=sum(count * len(a['layers']) for a in assignments),
                     desc='Total committed', unit='question', position=len(assignments))
    done_at = None
    try:
        while True:
            states = {a['rank']: read_json(root / f'status{a["rank"]}.json') for a in assignments}
            done = 0
            for a in assignments:
                rank = a['rank']
                state = states[rank]
                if state.get('attempt') != schedule['id']:
                    raise RuntimeError('Stale worker status; reconnect after launch completes')
                record = read_json(root / f'worker{rank}.json')
                if state.get('state') == 'failed':
                    raise RuntimeError(f'GPU {rank} ({a["metric"]}): {state.get("error")}; log: {record["log"]}')
                if state.get('state') != 'done' and not pid_alive(record['pid']):
                    raise RuntimeError(f'GPU {rank} ({a["metric"]}) exited; see {record["log"]}')
                if state.get('state') != 'done' and time.time() - state.get('heartbeat', 0) > 180:
                    raise RuntimeError(f'GPU {rank} ({a["metric"]}) heartbeat stale; see {record["log"]}')
                limit = count * len(a['layers'])
                value = min(int(state.get('done_questions', 0)), limit)
                done += value
                bars[rank].update(max(0, value - bars[rank].n))
                bars[rank].set_postfix(stage=state.get('stage'), layer=state.get('layer'),
                                       K=run['experiment']['k'], batch=run['experiment']['batch_size'],
                                       batch_age=round(time.time() - state['batch_start']) if state.get('batch_start') else None)
            total_bar.update(max(0, done - total_bar.n))
            if (all(s.get('state') in ('ready', 'running', 'done') for s in states.values())
                    and not (root / 'attempts' / schedule['id'] / 'go.json').exists()):
                atomic_json(root / 'attempts' / schedule['id'] / 'go.json', dict(fingerprint=run['fingerprint']))
            if all(s.get('state') == 'done' for s in states.values()):
                if all(not pid_alive(read_json(root / f'worker{a["rank"]}.json')['pid']) for a in assignments):
                    return
                if done_at is None:
                    done_at = time.time()
                if time.time() - done_at > 30:
                    raise RuntimeError('Workers published done but have not exited; inspect logs before reporting')
            time.sleep(poll_interval)
    except Exception as exc:
        atomic_json(root / 'attempts' / schedule['id'] / 'abort.json',
                    dict(error=f'{type(exc).__name__}: {exc}', fingerprint=run['fingerprint']))
        raise
    finally:
        for bar in bars.values():
            bar.close()
        total_bar.close()
```

- [ ] **Step 3: Implement `internvl_priortr_inlayer/reporting.py`**

```python
"""CPU-only finalization, side-by-side scoring (priortr_s vs posterior_p) and ZIP bundling."""
import csv
import io
from pathlib import Path
import time
import zipfile

from tqdm.auto import tqdm

from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from .config import METRICS, config_name, validate_options
from .data import read_metric_selection
from .state import BatchStore, read_run, safe_path


def _context(path, layers):
    root = Path(path).resolve().parent
    run = read_run(root)
    from .runtime import ensure_idle
    ensure_idle(root)
    chosen = list(layers) if layers else read_json(root / 'requested.json')['layers']
    validate_options(chosen, run['experiment']['k'], run['experiment']['batch_size'])
    return root, run, chosen


def finalize_results(path, *, layers=None):
    root, run, chosen = _context(path, layers)
    pairs = [(layer, metric) for layer in chosen for metric in METRICS]
    result = []
    for layer, metric in tqdm(pairs, desc='Verify full-test coverage', unit='config'):
        store = BatchStore(root, run, metric, layer)
        rows = store.finalized_rows() if (store.folder / 'complete.json').exists() else store.complete_rows()
        if len(rows) != run['experiment']['count'] or len({r['eval_id'] for r in rows}) != len(rows):
            raise ValueError('Prediction coverage mismatch')
        read_metric_selection(root, metric, layer, len(rows), run['experiment']['k'])
        for row in rows:
            if not isinstance(row.get('prediction'), str) or not isinstance(row.get('reference'), str):
                raise ValueError('Malformed predictions')
        file = store.folder / 'predictions.jsonl'
        if (store.folder / 'complete.json').exists():
            receipt = read_json(store.folder / 'complete.json')
            if receipt['fingerprint'] != store.fingerprint or digest(file) != receipt['predictions_sha256'] or read_jsonl(file) != rows:
                raise ValueError('Final predictions corrupt')
        else:
            atomic_jsonl(file, rows)
            atomic_json(store.folder / 'complete.json', dict(fingerprint=store.fingerprint, count=len(rows),
                                                              predictions_sha256=digest(file)))
        result.append(dict(layer=layer, metric=metric, count=len(rows)))
    return result


def score_results(path, *, layers=None, scorer=None):
    root, run, chosen = _context(path, layers)
    finalize_results(path, layers=chosen)
    if scorer is None:
        from internvl_benchmark.scoring import score_rows, _identity
        scorer = score_rows
        score_identity = _identity()
    else:
        score_identity = dict(fixture_scorer=True)
    pairs = [(layer, metric) for layer in chosen for metric in METRICS]
    summary = []
    for layer, metric in tqdm(pairs, desc='Corpus scoring', unit='config'):
        store = BatchStore(root, run, metric, layer)
        folder = store.folder
        policy = dict(predictions_sha256=digest(folder / 'predictions.jsonl'), scorer=score_identity,
                      report_code=digest(Path(__file__)))
        metrics_file = folder / 'metrics.json'
        if metrics_file.exists() and read_json(metrics_file).get('policy') == policy:
            value = read_json(metrics_file)
        else:
            started = time.monotonic()
            value = dict(policy=policy,
                         result=scorer(read_jsonl(folder / 'predictions.jsonl'), expected_count=run['experiment']['count']),
                         seconds=time.monotonic() - started)
            atomic_json(metrics_file, value)
        predictions = read_jsonl(folder / 'predictions.jsonl')
        batches = [store.load(i) for i in store.all_starts()] if (folder / 'batches').exists() else []
        attempts = sorted({v['timing']['attempt'] for v in batches})
        committed = sum(
            read_json(folder / 'attempts' / f'{b["timing"]["attempt"]}-{b["start"]:06d}.json')['seconds']
            if (folder / 'attempts' / f'{b["timing"]["attempt"]}-{b["start"]:06d}.json').exists()
            else b['timing']['seconds']
            for b in batches
        )
        timings = []
        for attempt in attempts:
            timings.extend(read_json(p) for p in (root / 'attempts' / attempt).glob(f'timing*_{metric}_{layer}.json'))
        uninterrupted = len(attempts) == 1 and len(timings) == 1
        elapsed = timings[0]['seconds'] if uninterrupted else None
        peak = max((t.get('peak_vram_bytes') or 0 for t in timings), default=0)
        item = dict(layer=layer, prune_before=layer + 1, score_metric=metric, k=run['experiment']['k'],
                    batch_size=run['experiment']['batch_size'], questions=len(predictions),
                    inference_wall_seconds=elapsed, committed_batch_seconds=committed,
                    attempts=attempts, continuous_attempt=uninterrupted,
                    questions_per_second=len(predictions) / elapsed if elapsed else None,
                    generated_tokens=sum(r['generated_length'] for r in predictions),
                    mean_generated_length=sum(r['generated_length'] for r in predictions) / len(predictions),
                    eos_count=sum(r['stop_reason'] == 'eos' for r in predictions),
                    peak_vram_bytes=peak, **value['result']['metrics'])
        if batches:
            atomic_json(folder / 'inference.json', dict(fingerprint=store.fingerprint,
                                                        predictions_sha256=policy['predictions_sha256'], statistics=item))
        elif (folder / 'inference.json').exists():
            saved = read_json(folder / 'inference.json')
            if saved['fingerprint'] != store.fingerprint or saved['predictions_sha256'] != policy['predictions_sha256']:
                raise ValueError('Saved timing identity differs')
            item = dict(saved['statistics'], **value['result']['metrics'])
        summary.append(item)

    key = identity(dict(layers=chosen, metrics=list(METRICS), fingerprint=run['fingerprint']))[:16]
    folder = root / 'reports' / key
    info = dict(configs=[dict(layer=l, metric=m) for l, m in pairs], fingerprint=run['fingerprint'], results=summary,
                timing_note='Offline in-layer pruning after Layer L (before Layer L+1). GPU 0 = priortr_s, GPU 1 = posterior_p.')
    atomic_json(folder / 'summary.json', info)
    fields = list(dict.fromkeys(k for item in summary for k in item))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary)
    from internvl_benchmark.store import _atomic
    _atomic(folder / 'summary.csv', lambda f: f.write(output.getvalue()))
    atomic_json(root / 'latest_report.json', dict(directory=str(folder.relative_to(root)), layers=chosen, metrics=list(METRICS)))
    return info


def bundle_results(path):
    root, run, _ = _context(path, None)
    latest = read_json(root / 'latest_report.json')
    folder = safe_path(root, latest['directory'])
    chosen = latest['layers']
    finalize_results(path, layers=chosen)
    if read_json(folder / 'summary.json')['fingerprint'] != run['fingerprint']:
        raise ValueError('Report identity mismatch')
    names = {'run.json', 'inputs.jsonl', 'latest_report.json'}
    atomic_json(folder / 'request.json', dict(layers=chosen, metrics=list(METRICS)))
    atomic_json(root / 'requested.json', dict(layers=chosen, metrics=list(METRICS), mode='report'))
    names.add('requested.json')
    names.update(str((folder / n).relative_to(root)) for n in ('summary.json', 'summary.csv', 'request.json'))
    for layer in chosen:
        for metric in METRICS:
            cfg = root / 'configs' / config_name(metric, layer, run['experiment']['k'])
            for name in ('selection.npy', 'selection.json', 'predictions.jsonl', 'complete.json', 'metrics.json', 'inference.json'):
                if (cfg / name).exists():
                    names.add(str((cfg / name).relative_to(root)))
    if (root / 'provenance.json').exists():
        names.add('provenance.json')
    for p in (root / 'attempts').glob('*/*.json'):
        if p.name.startswith(('environment', 'preflight', 'timing')) or p.name == 'schedule.json':
            names.add(str(p.relative_to(root)))
    hashes = {n: digest(safe_path(root, n)) for n in sorted(names)}
    atomic_json(folder / 'files.json', dict(files=hashes))
    names.add(str((folder / 'files.json').relative_to(root)))
    destination = root / f'internvl_priortr_inlayer_{folder.name}_results.zip'
    temporary = destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive, \
            tqdm(total=sum(safe_path(root, n).stat().st_size for n in names), desc='ZIP results', unit='B', unit_scale=True) as bar:
        for name in sorted(names):
            with safe_path(root, name).open('rb') as src, archive.open(name, 'w', force_zip64=True) as dst:
                while block := src.read(4 * 1024 ** 2):
                    dst.write(block)
                    bar.update(len(block))
    temporary.replace(destination)
    return destination
```

- [ ] **Step 4: Append end-to-end dual-metric + resume tests to `tests/test_priortr_inlayer.py`**

```python
from internvl_priortr_inlayer import reporting, runtime, worker


def test_dual_metric_end_to_end_with_resume_and_side_by_side_report(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'ensure_idle', lambda root: None)
    exp_dir = _make_dual_export_dir(tmp_path, 4)
    exports = inlayer_data.open_dual_exports(str(exp_dir), expected_count=4)
    out = tmp_path / 'out'
    rows = [dict(sample_id=f's-{i}', eval_id=i, question=f'q{i}', answer=f'a{i}', feature_index=0,
                 input_ids=[1, 2, 3], image_positions=[0]) for i in range(4)]
    run = initialize(out, dict(count=4, k=4, batch_size=2, execution={'v': 1}), rows, [2, 10], 'measure')
    atomic_json(out / 'requested.json', dict(layers=[2, 10], metrics=['priortr_s', 'posterior_p'], mode='measure'))
    for m in ('priortr_s', 'posterior_p'):
        for l in (2, 10):
            inlayer_data.save_metric_selection(out, exports[m], l, 4)

    cache = {0: np.zeros((6, 256, 2048), dtype=np.float16)}
    calls = []

    def fake_gen(model, tok, batch, feats):
        calls.append([r['eval_id'] for r in batch])
        return [dict(prediction=f'a{r["eval_id"]}', generated_ids=[5], generated_length=1, stop_reason='eos') for r in batch]

    # Simulate GPU 0 (priortr_s) and GPU 1 (posterior_p) running both layers 2 and 10
    for rank, m in enumerate(('priortr_s', 'posterior_p')):
        for l in (2, 10):
            worker.execute_layer(out, run, m, l, rows, None, None, cache, 'att1', rank=rank, generate_fn=fake_gen)
            atomic_json(out / 'attempts' / 'att1' / f'timing{rank}_{m}_{l}.json',
                        dict(metric=m, layer=l, rank=rank, seconds=2.0 + rank, peak_vram_bytes=100))

    assert runtime.resolve_mode(out, 'auto', [2, 10], 4, 2) == 'report'

    def fake_scorer(preds, expected_count):
        assert len(preds) == expected_count
        return dict(metrics=dict(BLEU4=0.5, ROUGE_L=0.6, CIDEr=0.7, METEOR=0.4))

    summary = reporting.score_results(out / 'run.json', layers=[2, 10], scorer=fake_scorer)
    assert [(r['layer'], r['prune_before'], r['score_metric']) for r in summary['results']] == [
        (2, 3, 'priortr_s'),
        (2, 3, 'posterior_p'),
        (10, 11, 'priortr_s'),
        (10, 11, 'posterior_p'),
    ]
    archive = reporting.bundle_results(out / 'run.json')
    assert archive.is_file()
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
    assert 'configs/priortr_s_layer_10_top_0004/predictions.jsonl' in names
    assert 'configs/posterior_p_layer_10_top_0004/predictions.jsonl' in names
    assert not any('/batches/' in n for n in names)
```

- [ ] **Step 5: Run tests to verify all pass**

Run: `& 'D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe' -m pytest tests/test_priortr_inlayer.py -v -p no:cacheprovider`
Expected: `5 passed`

- [ ] **Step 6: Commit**

```bash
git add internvl_priortr_inlayer/worker.py internvl_priortr_inlayer/runtime.py internvl_priortr_inlayer/reporting.py tests/test_priortr_inlayer.py
git commit -m "feat(priortr_inlayer): add dual-GPU worker, runtime controller, and side-by-side reporting"
```

---

### Task 6: Kaggle T4 x2 Notebook (`notebooks/kaggle_internvl_priortr_inlayer_benchmark.ipynb`) & Final Verification

**Files:**
- Create: `notebooks/kaggle_internvl_priortr_inlayer_benchmark.ipynb`
- Modify: `tests/test_priortr_inlayer.py`

**Interfaces:**
- Consumes: `internvl_priortr_inlayer.{runtime, reporting}`
- Produces: 9-cell Kaggle notebook (1 markdown + 8 code cells: Cell 1 Git/deps/Java setup, Cell 2 `SCORE_INPUT` / `PROJECTED_CACHE_INPUT` / `LAYER_IDS = []` / `TOP_K = 64` / `BATCH_SIZE = 8`, Cell 3 `prepare_run`, Cell 4 `launch_workers`, Cell 5 `wait_workers`, Cell 6 `finalize_results`, Cell 7 `score_results` + `DataFrame`, Cell 8 `bundle_results` + `FileLink`).

- [ ] **Step 1: Generate `notebooks/kaggle_internvl_priortr_inlayer_benchmark.ipynb`**

Build the notebook from the audited Cell 1 template of `notebooks/kaggle_internvl_priortr_topk_benchmark.ipynb` (read-only), updating:
- `OUTPUT_ROOT = Path('/kaggle/working/internvl_priortr_inlayer_outputs')`
- `PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_topk_benchmark', 'internvl_online_pruning', 'internvl_priortr_benchmark', 'internvl_priortr_inlayer')`
- `internvl_priortr_inlayer/requirements.txt`
- Cells 2–8 wired to `internvl_priortr_inlayer.runtime` and `internvl_priortr_inlayer.reporting`, documenting clearly that **GPU 0 runs `priortr_s`** and **GPU 1 runs `posterior_p`** over the exact same `LAYER_IDS` (`0..22`).

- [ ] **Step 2: Append notebook AST/JSON validation test to `tests/test_priortr_inlayer.py`**

```python
import ast
import json


def test_inlayer_notebook_json_and_wiring():
    nb = json.loads(Path('notebooks/kaggle_internvl_priortr_inlayer_benchmark.ipynb').read_text(encoding='utf-8'))
    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
    assert len(code_cells) == 8
    for cell in code_cells:
        ast.parse(''.join(cell['source']))
    text = '\n'.join(''.join(c['source']) for c in code_cells)
    for token in (
        'internvl_priortr_inlayer',
        'internvl_online_pruning',
        'SCORE_INPUT',
        'LAYER_IDS = []',
        'TOP_K = 64',
        'prepare_run',
        'launch_workers',
        'wait_workers',
        'finalize_results',
        'score_results',
        'bundle_results',
    ):
        assert token in text
```

- [ ] **Step 3: Run full verification suite & `git status` check**

Run:
```powershell
& 'D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe' -m pytest tests/test_priortr_inlayer.py -v -p no:cacheprovider
python -c "import ast; from pathlib import Path; [ast.parse(p.read_text(encoding='utf-8')) for p in Path('internvl_priortr_inlayer').glob('*.py')]; print('ALL AST OK')"
git status --short
git diff --stat
```
Expected:
- `6 passed` in `tests/test_priortr_inlayer.py`
- `ALL AST OK`
- `git diff --stat` is completely empty (ZERO existing files modified).

- [ ] **Step 4: Commit**

```bash
git add notebooks/kaggle_internvl_priortr_inlayer_benchmark.ipynb tests/test_priortr_inlayer.py
git commit -m "feat(priortr_inlayer): add Kaggle T4x2 notebook and validation test"
```

---

## Self-Review Checklist
1. **Spec coverage:**
   - Offline pruning at exact layer `L` (layers `0..L` full 1,536 visual tokens, physically compacted before `L+1` to Top-K preserving original RoPE): covered by Task 4 (`InLayerPruningSession`).
   - Same `LAYER_IDS = [...]` list run on BOTH GPUs (GPU 0 = `priortr_s`, GPU 1 = `posterior_p`, no old `attention.npy`): covered by Tasks 1, 2, 5, 6.
   - Customizable `TOP_K = 64`: covered by Tasks 1, 2, 5, 6.
   - Zero modifications to existing files: verified by Task 6 Step 3 (`git diff --stat` empty).
2. **No placeholders:** Every file, class, method signature, and test block is written out in full.
3. **Type & signature consistency:** `config_name(metric, layer, k)`, `BatchStore(root, run, metric, layer)`, `open_dual_exports`, `save_metric_selection`, `read_metric_selection`, `InLayerPruningSession`, and `execute_layer` match across all tasks.
