# InternVL2.5-2B MVPruner Layer-16 (`200→60` & `100→28`) Benchmark Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a brand-new standalone package `internvl_mvpruner_l16/` + Kaggle 2×T4 notebook `notebooks/kaggle_internvl_mvpruner_l16.ipynb` to benchmark **MVPruner with Stage 2 at `before=16` (`attention_layer=15`, 1-indexed Layer 16)** at exact `↓90%` (`200→60`, `avg=153.33`) and `↓95%` (`100→28`, `avg=76.00`) budgets on full `16,817` DriveLM test questions, scored strictly with `drivevqa_eval.score.score_rows`.

**Architecture:** Reuses the verified read-only MVPruner online pruning engine (`internvl_baseline_bench.engine.BaselinePruningSession` + `generate_batch`, `internvl_baseline_bench.preflight.numerical_preflight`, `internvl_online_pruning.artifacts.resolve_inputs`, `internvl_online_pruning.worker.prefetch_batches`, and raw `internvl_benchmark.adapter.load_llm`) without modifying any existing package. GPU 0 runs `mvpruner_l16_153` (`200→60`) while GPU 1 runs `mvpruner_l16_76` (`100→28`) in parallel (~1.5 hours on Kaggle 2×T4), committing atomic batch JSONL + timing files for safe resume, then scores both configs with `drivevqa_eval.score.score_rows` (recording both raw `CIDEr` and `display_CIDEr`).

**Architecture Diagram:**

```mermaid
graph TD
    subgraph "Stage 1: Prepare (CPU)"
        A["Kaggle Input: Projected Cache + Merged/HF LoRA"] --> B["resolve_inputs (16,817 test rows + exact question_positions)"]
        B --> C["test_inputs.jsonl + run.json + execution.json"]
    end

    subgraph "Stage 2: 2-GPU Parallel Online MVPruner (~1.5h on 2xT4)"
        C --> D0["GPU 0: load_llm -> numerical_preflight -> mvpruner_l16_153 (200->60 @ before=16, L15)"]
        C --> D1["GPU 1: load_llm -> numerical_preflight -> mvpruner_l16_76 (100->28 @ before=16, L15)"]
    end

    subgraph "Stage 3: Official Scoring & Reporting"
        D0 --> E["drivevqa_eval.score.score_rows (PTB + ACC 7,525)"]
        D1 --> E
        E --> F["summary.csv (CIDEr + display_CIDEr) + report.json + mvpruner_l16_results.zip"]
    end
```

**Tech Stack:** Python 3.10+, PyTorch FP16 (`tf32=False`), `transformers==4.46.3`, `peft==0.13.2`, `numpy`, `tqdm`, `pycocoevalcap==1.2` + OpenJDK (`drivevqa_eval.score.score_rows`).

---

## Verified Design Details & Constraints

> [!IMPORTANT]
> - **Zero edits** to any existing/legacy package or `.gitignore`.
> - **Model loader:** Must use `internvl_benchmark.adapter.load_llm(model_dir, 'cuda:0')` (NOT `load_merged`), because `BaselinePruningSession` installs its own native attention hooks directly on `model.model.layers`.
> - **Mandatory scorer:** `from drivevqa_eval.score import score_rows` only (must pass `tests/test_scorer_guard.py`).
> - **Kaggle environment safety:** `USE_TF='0'`, `USE_FLAX='0'`, `USE_TORCH='1'` in notebook Cell 1 & `runtime.py`, plus Java check/install in Cell 1.

| Config | GPU | Stage 1 (`L0..15`) | Stage 2 (`L16..23`) | `attention_layer` | Avg Tokens / Layer | Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mvpruner_l16_153` | 0 | `200` | `60` | `15` (16th layer) | `153.33` | `90.02%` |
| `mvpruner_l16_76` | 1 | `100` | `28` | `15` (16th layer) | `76.00` | `95.05%` |

---

## File Structure

| File | Responsibility |
| :--- | :--- |
| `internvl_mvpruner_l16/requirements.txt` | Dependencies (`-r ../internvl_analysis/requirements.txt`, `pycocoevalcap==1.2`). |
| `internvl_mvpruner_l16/config.py` | Constants, `METHODS` (`mvpruner_l16_153`, `mvpruner_l16_76`), `method_config`, `average_visual_tokens`, `validate_configs`. |
| `internvl_mvpruner_l16/worker.py` | GPU subprocess worker: loads raw `load_llm`, creates `BaselinePruningSession`, runs `internvl_baseline_bench.preflight.numerical_preflight`, waits for `go.json`, runs `prefetch_batches` + `generate_batch` and commits atomic batch JSONL + timing JSON. |
| `internvl_mvpruner_l16/runtime.py` | Controller: `prepare_mvpruner_l16_run`, `run_benchmark_and_score` (2-GPU parallel, auto-shards if 1 config pending), `build_report` (`drivevqa_eval.score.score_rows`, raw + `display_CIDEr`, `mvpruner_l16_results.zip`). |
| `internvl_mvpruner_l16/__init__.py` | Public exports. |
| `notebooks/kaggle_internvl_mvpruner_l16.ipynb` | 4-cell Kaggle 2×T4 notebook (`USE_TF=0` + Java check, config, prepare, benchmark+score). |
| `tests/test_mvpruner_l16.py` | Unit tests for config/budget math, `validate_method` compatibility, and `build_report` dual-CIDEr + ZIP contract. |

---

### Task 1: Package Requirements & Config (`config.py`)

**Files:**
- Create: `internvl_mvpruner_l16/requirements.txt`
- Create: `internvl_mvpruner_l16/config.py`
- Test: `tests/test_mvpruner_l16.py`

- [ ] **Step 1: Write failing config tests**

```python
import pytest
from internvl_mvpruner_l16.config import METHODS, average_visual_tokens, method_config, validate_configs


def test_methods_and_average_tokens():
    m153 = method_config('mvpruner_l16_153')
    m76 = method_config('mvpruner_l16_76')
    assert m153['stages'] == [dict(before=0, keep=200), dict(before=16, keep=60)]
    assert m153['attention_layer'] == 15
    assert average_visual_tokens(m153) == pytest.approx((16 * 200 + 8 * 60) / 24)
    assert m76['stages'] == [dict(before=0, keep=100), dict(before=16, keep=28)]
    assert m76['attention_layer'] == 15
    assert average_visual_tokens(m76) == pytest.approx(76.0)
    assert validate_configs(['mvpruner_l16_76', 'mvpruner_l16_153']) == ['mvpruner_l16_153', 'mvpruner_l16_76']
```

- [ ] **Step 2: Create `requirements.txt` and `config.py`**
- [ ] **Step 3: Run `pytest tests/test_mvpruner_l16.py::test_methods_and_average_tokens -v`** -> PASS.

---

### Task 2: GPU Worker (`worker.py`)

**Files:**
- Create: `internvl_mvpruner_l16/worker.py`

- [ ] **Step 1: Implement `worker.py`**
  - Loads raw model via `internvl_benchmark.adapter.load_llm(execution['model_dir'], 'cuda:0')`.
  - Instantiates `BaselinePruningSession(model, method, batch_capacity=batch_size, max_prompt_length=longest, max_new_tokens=512)`.
  - Runs `internvl_baseline_bench.preflight.numerical_preflight(...)` when `run_preflight=True`, saves `preflight_rank{rank}_{config_name}.json`.
  - Waits on `go.json` barrier, then iterates `prefetch_batches(rows, reader, pending_starts, batch_size)` -> `generate_batch(...)`, writing `configs/{config_name}/batches/batch_{start:06d}.jsonl` and `.timing.json` atomically.
  - Always calls `session.close()` in `finally`.

---

### Task 3: Controller & Reporting (`runtime.py`, `__init__.py`)

**Files:**
- Create: `internvl_mvpruner_l16/runtime.py`
- Create: `internvl_mvpruner_l16/__init__.py`
- Test: `tests/test_mvpruner_l16.py`

- [ ] **Step 1: Add `test_build_report_dual_cider_and_zip` in `tests/test_mvpruner_l16.py`**
- [ ] **Step 2: Implement `runtime.py` & `__init__.py`**
  - `prepare_mvpruner_l16_run(...)`: sets `USE_TF=0`, calls `resolve_inputs(...)`, writes `test_inputs.jsonl`, `execution.json`, `run.json`.
  - `run_benchmark_and_score(output)`: checks pending configs, launches GPU 0 (`mvpruner_l16_153`) & GPU 1 (`mvpruner_l16_76`) in parallel (or shards a single pending config across both GPUs), then runs `build_report(root)`.
  - `build_report(output, *, score_fn=None)`: uses `from drivevqa_eval.score import score_rows as score_fn`, records `avg_visual_tokens`, `acc_*`, `BLEU-1..4`, `METEOR`, `ROUGE-L`, raw `CIDEr`, `display_CIDEr`, writes `summary.csv`, `report.json`, and `mvpruner_l16_results.zip`.
- [ ] **Step 3: Run `pytest tests/test_mvpruner_l16.py tests/test_scorer_guard.py -v`** -> ALL PASS.

---

### Task 4: Kaggle 2×T4 Notebook (`notebooks/kaggle_internvl_mvpruner_l16.ipynb`)

**Files:**
- Create: `notebooks/kaggle_internvl_mvpruner_l16.ipynb`

- [ ] **Step 1: Create 4-cell Kaggle notebook** (`USE_TF=0` + Java check, config, prepare, benchmark + display table + ZIP path).
- [ ] **Step 2: Run full verification** (`py_compile`, notebook JSON+AST check, `pytest tests/test_mvpruner_l16.py tests/test_scorer_guard.py -v`, `git status --short`).
