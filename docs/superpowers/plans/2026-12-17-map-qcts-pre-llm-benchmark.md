# MAP QCTS (`QCTS_top64` vs `QCTS_div64`) Pre-LLM Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thực nghiệm trực tiếp target chọn tầng động **QCTS** (*Question Contrastive Teacher Selection*, arXiv:2608.06411v2 — MAP, Eq. 1–2 & Eq. 4) cắt **TRƯỚC BLOCK 0** trên `InternVL2.5-2B` (6-cam DriveLM, `16,817` mẫu test, `K = 64`, `P_last`), chạy song song 2 GPU trên Kaggle T4×2: **GPU 0 = `QCTS_top64`** (Top-64 thuần) vs **GPU 1 = `QCTS_div64`** (Top-$K_0$ `K0 = 48` + 16 token bằng Gram–Schmidt Orthogonal Residual Diversity).

**Architecture:** Tạo package độc lập mới `internvl_map_qcts/` (tái sử dụng read-only các hàm chuẩn của `internvl_analysis`, `internvl_benchmark`, `internvl_topk_benchmark`, không sửa bất kỳ file cũ nào). Bước Prepare trích xuất attention tham chiếu $p^l_{\text{ref}}$ cho câu `"What is shown in these images?"` trên đúng **189 frame test** (~1 phút trên GPU 0 bằng chính `collect_prompt_attention` của `internvl_analysis.collector`), tính $l^\star_i = \arg\max_{l \in \{0..23\}} D_{\text{JS}}(p^l_i, p^l_{\text{ref}}[f_i])$, in histogram 24 tầng của $l^\star$, rồi sinh đồng thời 2 bộ `selection.npy` (`QCTS_top64` & `QCTS_div64`, sắp tăng dần theo vị trí RoPE gốc). Bước Benchmark chạy song song 2 GPU có `numerical_preflight`, 3 thanh `tqdm` live, resume nguyên tử theo batch, chấm đủ `BLEU-1..4 / METEOR / ROUGE-L / CIDEr` + bảng tách `WITH_COORDS` vs `NO_CAM_TAG` và đóng gói ZIP.

**Tech Stack:** Python 3.12, NumPy, PyTorch (`transformers==4.46.3`, `tokenizers==0.20.4`), `pycocoevalcap==1.2`, `tqdm`, `pytest`, Kaggle T4 × 2.

## Global Constraints

- **Zero Legacy Edits:** Tuyệt đối KHÔNG sửa bất kỳ package hay file cũ nào (`internvl_benchmark/`, `internvl_lora/`, `internvl_analysis/`, `internvl_topk_benchmark/`, `internvl_sum24/`, `internvl_router/`, `internvl_bias_swap/`, `json/`, `router/`).
- **Exact MAP Fidelity:**
  - Query mode: **`P_last`** (khớp 100% với export `attention.npy` hiện có).
  - Reference question: **`"What is shown in these images?"`** (số nhiều cho 6 camera DriveLM), trích xuất bằng chính `render_prompt` + `fuse_and_compact(..., topk=False)` + `collect_prompt_attention(..., layer_ids=list(range(24)))` trên đúng `189` frame test.
  - QCTS (Eq. 2): $\ell_1$-normalize $p^l_i$ và $p^l_{\text{ref}}[f_i]$ trên `1,536` visual tokens tại đủ 24 tầng (`0..23`); chọn $l^\star_i = \arg\max_{l \in \{0..23\}} D_{\text{JS}}(p^l_i, p^l_{\text{ref}}[f_i])$.
  - Diversity (Eq. 4): giữ Top-$K_0$ (`K0 = 48`, cấu hình được) theo $p^{l^\star_i}_i$, trực giao hóa $B_0$ từ embedding `projected.npy` ($v_i$ giữ nguyên norm gốc theo đúng Eq. 4), chọn dần $K - K_0$ token theo $\arg\max_{i \in \mathcal{C}_{t-1}} p^{l^\star_i}(i) \cdot \|v_i - B_{t-1}B_{t-1}^\top v_i\|_2$.
  - RoPE order: Mọi `selection.npy` đều sắp tăng dần theo vị trí gốc (`uint16`, shape `(16817, 64)`).
- **No Auto-Commit:** Không tự commit/push trừ khi người dùng yêu cầu.
- **Verification:** `py_compile` + `pytest tests/test_map_qcts.py -v` phải pass 100% trên CPU trước khi bàn giao.

---

## File Structure

- Create: `internvl_map_qcts/requirements.txt` — `-r ../internvl_analysis/requirements.txt` + `pycocoevalcap==1.2`.
- Create: `internvl_map_qcts/__init__.py` — export `prepare_map_qcts_run`, `run_benchmark`.
- Create: `internvl_map_qcts/qcts.py` — $\ell_1$-normalization, FP64/FP32-safe Jensen–Shannon divergence $D_{\text{JS}}$, chọn $l^\star$ theo từng mẫu, thống kê histogram 24 tầng (tổng + tách `WITH_COORDS` / `NO_CAM_TAG`), và `QCTS_top64`.
- Create: `internvl_map_qcts/diversity.py` — Gram–Schmidt Orthogonal Residual Diversity (Eq. 4 của MAP), xử lý theo từng frame (189 frame) với incremental MGS tương đương tuyệt đối Eq. (4).
- Create: `internvl_map_qcts/reference.py` — trích xuất & cache nguyên tử `ref_attention.npy` (`(189, 24, 1536)`) cho câu `"What is shown in these images?"` trên GPU 0 bằng `internvl_analysis.collector.collect_prompt_attention`.
- Create: `internvl_map_qcts/worker.py` — GPU worker độc lập chạy 1 config (`QCTS_top64` hoặc `QCTS_div64`) với `numerical_preflight`, `generate_batch` (cắt trước Block 0), heartbeat và resume nguyên tử theo batch.
- Create: `internvl_map_qcts/runtime.py` — `prepare_map_qcts_run(...)`, `run_benchmark(...)` (2 GPU song song + 3 thanh `tqdm` live), `build_report(...)` (COCO metrics + breakdown `WITH_COORDS`/`NO_CAM_TAG` + ZIP).
- Create: `notebooks/kaggle_internvl_map_qcts_benchmark.ipynb` — 5 cell chuẩn Kaggle T4×2 (`REFERENCE_QUESTION = 'What is shown in these images?'`, `TOP_K = 64`, `K0 = 48`, `RUN_PREFLIGHT = True`).
- Create: `tests/test_map_qcts.py` — bộ unit test CPU đầy đủ cho QCTS, Diversity (đối chiếu exact với công thức trực tiếp Eq. 4), worker resume, report/ZIP và AST notebook.

---

### Task 1: Package scaffold & QCTS core (`internvl_map_qcts/qcts.py`)

**Files:**
- Create: `internvl_map_qcts/requirements.txt`
- Create: `internvl_map_qcts/__init__.py`
- Create: `internvl_map_qcts/qcts.py`
- Test: `tests/test_map_qcts.py`

**Interfaces:**
- Produces:
  - `DEFAULT_REFERENCE_QUESTION = 'What is shown in these images?'`
  - `CONFIG_NAMES = ('QCTS_top64', 'QCTS_div64')`
  - `l1_normalize(arr: np.ndarray, eps: float = 1e-12) -> np.ndarray`
  - `js_divergence_layers(p_all: np.ndarray, p_ref: np.ndarray, eps: float = 1e-12) -> np.ndarray` (shape `(N, L)`)
  - `select_qcts_layers_and_top_k(attention_orig: np.ndarray, attention_ref_by_frame: np.ndarray, frame_indices: np.ndarray, *, k: int = 64, questions: list[str] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]`
    - Returns `(l_star[N] int32, p_star[N, 1536] float32, sel_top64[N, k] uint16, qcts_stats dict)`

- [ ] **Step 1: Write failing unit tests for `l1_normalize`, `js_divergence_layers`, and `select_qcts_layers_and_top_k`**

```python
import numpy as np
from internvl_map_qcts.qcts import (
    DEFAULT_REFERENCE_QUESTION,
    js_divergence_layers,
    l1_normalize,
    select_qcts_layers_and_top_k,
)

def test_qcts_selects_highest_js_layer_and_sorts_top_k_ascending():
    rng = np.random.default_rng(0)
    n, layers, visual = 3, 24, 1536
    ref = np.full((2, layers, visual), 1.0 / visual, dtype=np.float32)
    orig = np.full((n, layers, visual), 1.0 / visual, dtype=np.float32)
    # Sample 0 peaks at layer 16 on tokens [500, 12, 999, 3]
    orig[0, 16, [500, 12, 999, 3]] = [0.40, 0.30, 0.20, 0.05]
    # Sample 1 peaks at layer 12 on tokens [100, 200, 300, 400]
    orig[1, 12, [100, 200, 300, 400]] = [0.50, 0.25, 0.15, 0.05]
    # Sample 2 peaks at layer 18 on tokens [1535, 15, 0, 255]
    orig[2, 18, [1535, 15, 0, 255]] = [0.45, 0.30, 0.15, 0.05]

    fidx = np.array([0, 1, 0], dtype=np.int64)
    qs = ['<c1,CAM_FRONT,100.0,200.0> status?', 'Please describe the current scene.', 'Any pedestrians?']
    l_star, p_star, sel, stats = select_qcts_layers_and_top_k(orig, ref, fidx, k=4, questions=qs)
    assert l_star.tolist() == [16, 12, 18]
    assert sel[0].tolist() == [3, 12, 500, 999]
    assert sel[1].tolist() == [100, 200, 300, 400]
    assert sel[2].tolist() == [0, 15, 255, 1535]
    assert np.allclose(p_star.sum(axis=-1), 1.0, atol=1e-5)
    assert stats['layer_histogram']['16'] == 1
    assert stats['with_coords_histogram']['16'] == 1
    assert stats['no_cam_tag_histogram']['12'] == 1
```

- [ ] **Step 2: Run test to verify failure**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_map_qcts.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'internvl_map_qcts'`.

- [ ] **Step 3: Implement `requirements.txt`, `__init__.py`, and `qcts.py`**

Implement block-wise streaming (`block=256`) inside `select_qcts_layers_and_top_k` so `(16817, 24, 1536)` mmap reads stay low-RAM (< 200 MB) and fast (~2–3s on CPU), using `np.float64` inside KL/JS sum for numerical precision, then outputting `p_star` in `float32` and `sel_top64` in `uint16` sorted ascending.

- [ ] **Step 4: Run test to verify pass**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_map_qcts.py -v`
Expected: PASS.

---

### Task 2: MAP Orthogonal Residual Diversity (`internvl_map_qcts/diversity.py`)

**Files:**
- Create: `internvl_map_qcts/diversity.py`
- Modify: `tests/test_map_qcts.py`

**Interfaces:**
- Produces:
  - `select_diversity_single(scores: np.ndarray, visual_embeds: np.ndarray, *, k: int = 64, k0: int = 48) -> np.ndarray` (shape `(k,)` `uint16`, ascending)
  - `select_diversity_all(p_star: np.ndarray, frame_indices: np.ndarray, reader, *, k: int = 64, k0: int = 48) -> np.ndarray` (shape `(N, k)` `uint16`, ascending; groups samples by `frame_index` so each of the 189 frames is loaded from `CacheReader` once!)

- [ ] **Step 1: Write failing unit tests comparing fast incremental MGS against direct naive Eq. (4) `||v_i - B B^T v_i||_2`**

```python
def test_diversity_matches_naive_eq4_exactly_and_avoids_duplicates():
    from internvl_map_qcts.diversity import select_diversity_single

    rng = np.random.default_rng(42)
    v = rng.normal(size=(64, 32)).astype(np.float32)
    # Make token 1 a near-duplicate of token 0, while token 2 is orthogonal
    v[1] = v[0] + 1e-4 * rng.normal(size=32).astype(np.float32)
    scores = np.full(64, 1e-3, dtype=np.float32)
    scores[0] = 0.50
    scores[1] = 0.49  # high score but redundant with token 0
    scores[2] = 0.20  # orthogonal to token 0
    scores /= scores.sum()

    # With k0=1, k=4: token 0 is seed; token 1 has ~0 residual so token 2 must beat token 1
    sel_fast = select_diversity_single(scores, v, k=4, k0=1)
    assert 0 in sel_fast.tolist() and 2 in sel_fast.tolist() and 1 not in sel_fast.tolist()

    # Exact parity against naive Eq. (4) for k0=4, k=8
    sel_fast2 = select_diversity_single(scores, v, k=8, k0=4)
    # Naive reference implementation using full QR at each step
    order = np.argsort(-scores, kind='stable')
    chosen = order[:4].tolist()
    chosen_set = set(chosen)
    while len(chosen) < 8:
        q_mat, _ = np.linalg.qr(v[chosen].T, mode='reduced')
        proj = (v @ q_mat) @ q_mat.T
        res = np.linalg.norm(v - proj, axis=1)
        cand = scores * res
        for idx in chosen_set:
            cand[idx] = -1.0
        nxt = int(np.argmax(cand))
        chosen.append(nxt)
        chosen_set.add(nxt)
    assert sel_fast2.tolist() == sorted(chosen)
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_map_qcts.py::test_diversity_matches_naive_eq4_exactly_and_avoids_duplicates -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `diversity.py`**

Implement `select_diversity_single` using `np.linalg.qr` on `V[R0].T` (`(D, k0)`) for the initial basis `B0` + incremental Modified Gram–Schmidt for the remaining `k - k0` steps (with re-orthogonalization guard if `||u||_2 > 1e-8`), and `select_diversity_all` grouping by `frame_index` (`tqdm` over 189 frames, reshaping `(6, 256, 2048)` → `(1536, 2048)` FP32 once per frame).

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/test_map_qcts.py -v`
Expected: PASS.

---

### Task 3: Reference-Question Attention Extractor (`internvl_map_qcts/reference.py`)

**Files:**
- Create: `internvl_map_qcts/reference.py`
- Modify: `tests/test_map_qcts.py`

**Interfaces:**
- Consumes:
  - `internvl_benchmark.inputs`: `render_prompt`, `conversation_factory`
  - `internvl_benchmark.adapter`: `fuse_and_compact`
  - `internvl_analysis.checkpoint`: `load_merged`
  - `internvl_analysis.collector`: `collect_prompt_attention`
  - `internvl_benchmark.cache`: `CacheReader`
  - `internvl_benchmark.store`: `atomic_json`, `read_json`
- Produces:
  - `extract_reference_attention(root, *, model_dir: str, cache_receipt: dict, rows: list[dict], reference_question: str = 'What is shown in these images?', batch_size: int = 4, collector_fn=None) -> tuple[np.ndarray, dict[int, int]]`
    - Builds unique `189` frame rows sorted by `feature_index`, tokenizes the single fixed `reference_question` once with `render_prompt(..., factory)` + `AutoTokenizer(..., use_fast=False)`, extracts `(189, 24, 1536)` FP32 attention via `collect_prompt_attention(..., layer_ids=list(range(24)))` on `cuda:0`, atomically saves `ref_attention.npy` + `ref_meta.json` (resume-safe if `reference_question`, `model_dir`, and `frame_indices` match!), returns `(ref_array, frame_index_to_slot)`.

- [ ] **Step 1: Write failing unit test with mock `collector_fn` verifying unique-frame extraction and atomic cache resume**

```python
def test_extract_reference_attention_deduplicates_frames_and_resumes(tmp_path):
    from internvl_map_qcts.reference import extract_reference_attention

    rows = [
        {'eval_id': i, 'feature_index': i % 3, 'input_ids': [1, 92546, 2], 'image_positions': [1]}
        for i in range(9)
    ]
    calls = []
    def fake_collector(frame_indices_batch, ref_q):
        calls.append((list(frame_indices_batch), ref_q))
        return np.full((len(frame_indices_batch), 24, 1536), 1.0 / 1536, dtype=np.float32)

    arr1, f2s1 = extract_reference_attention(
        tmp_path, model_dir='mock', cache_receipt={}, rows=rows,
        reference_question='What is shown in these images?', batch_size=2, collector_fn=fake_collector,
    )
    assert arr1.shape == (3, 24, 1536) and f2s1 == {0: 0, 1: 1, 2: 2}
    assert len(calls) == 2  # batches [0,1] and [2]

    # Second call must hit cache without calling fake_collector again
    arr2, f2s2 = extract_reference_attention(
        tmp_path, model_dir='mock', cache_receipt={}, rows=rows,
        reference_question='What is shown in these images?', batch_size=2, collector_fn=fake_collector,
    )
    assert len(calls) == 2 and np.array_equal(arr1, arr2) and f2s2 == f2s1
```

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_map_qcts.py::test_extract_reference_attention_deduplicates_frames_and_resumes -v`
Expected: FAIL.

- [ ] **Step 3: Implement `reference.py`**

Implement `extract_reference_attention` (plus default GPU extractor using `load_merged`, `AutoTokenizer`, `render_prompt`, `conversation_factory`, `fuse_and_compact(..., topk=False)`, `collect_prompt_attention(..., layer_ids=list(range(24)))`, freeing GPU memory cleanly with `del model; torch.cuda.empty_cache()` after saving `ref_attention.npy`).

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/test_map_qcts.py -v`
Expected: PASS.

---

### Task 4: 2-GPU Worker & Runtime Controller (`worker.py`, `runtime.py`)

**Files:**
- Create: `internvl_map_qcts/worker.py`
- Create: `internvl_map_qcts/runtime.py`
- Modify: `internvl_map_qcts/__init__.py`
- Modify: `tests/test_map_qcts.py`

**Interfaces:**
- Produces:
  - `prepare_map_qcts_run(output, *, attention_input='', projected_cache_input='', merged_model_input='', base_input='', prepared_input='', reference_question='What is shown in these images?', top_k=64, k0=48, batch_size=8, ref_batch_size=4, run_preflight=True) -> dict`
  - `run_benchmark(output) -> dict` (launches GPU 0 = `QCTS_top64`, GPU 1 = `QCTS_div64` in parallel with 3 live `tqdm` bars, resume-safe, then calls `build_report`)
  - `build_report(output, *, score_fn=None) -> dict` (unpacks nested `score_rows` dict, writes `map_qcts_summary.json`, `map_qcts_summary.csv`, `map_qcts_results.zip` containing both `predictions.jsonl`, `qcts_stats.json`, `run.json`, preflight receipts)

- [ ] **Step 1: Write failing unit tests for `execute_config` (4-arg `generate_batch`, atomic resume) and `build_report` (nested `score_rows`, ZIP contents)**

- [ ] **Step 2: Run test to verify failure**

Run: `pytest tests/test_map_qcts.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `worker.py`, `runtime.py`, and export in `__init__.py`**

Ensure `worker.py` invokes `generate_batch(model, tokenizer, batch, projected)` (exact 4-arg contract), runs `numerical_preflight` when `run_preflight=True`, writes `sample_id / eval_id / question / reference`, and `runtime.py` unpacks `scores['metrics']` cleanly.

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/test_map_qcts.py -v`
Expected: PASS.

---

### Task 5: Kaggle T4×2 Notebook (`notebooks/kaggle_internvl_map_qcts_benchmark.ipynb`) & Full Verification

**Files:**
- Create: `notebooks/kaggle_internvl_map_qcts_benchmark.ipynb`
- Modify: `tests/test_map_qcts.py`

- [ ] **Step 1: Write failing notebook AST & token test in `tests/test_map_qcts.py`**

Verify 5 code cells, valid `ast.parse` on all cells, `internvl_map_qcts`, `prepare_map_qcts_run`, `run_benchmark`, `REFERENCE_QUESTION = 'What is shown in these images?'`, `TOP_K = 64`, `K0 = 48`, `RUN_PREFLIGHT = True`, `openjdk-17-jre-headless`, and `WITH_COORDS` / `NO_CAM_TAG` breakdown table in Cell 5.

- [ ] **Step 2: Create `notebooks/kaggle_internvl_map_qcts_benchmark.ipynb`**

5 cells:
1. Cell 1: Git pull/clone, pip install `-r internvl_map_qcts/requirements.txt` preserving CUDA torch, evict cached `internvl_map_qcts` modules, ensure `openjdk-17-jre-headless`.
2. Cell 2: Config (`OUTPUT = Path('/kaggle/working/internvl_map_qcts_run')`, `REFERENCE_QUESTION = 'What is shown in these images?'`, `TOP_K = 64`, `K0 = 48`, `BATCH_SIZE = 8`, `REF_BATCH_SIZE = 4`, `RUN_PREFLIGHT = True`, `HF_TOKEN`).
3. Cell 3: `prepare_map_qcts_run(...)` — extracts `ref_attention.npy` (189 frames, ~1 min), prints **24-layer histogram of $l^\star$** (ALL + `WITH_COORDS` + `NO_CAM_TAG`), builds `QCTS_top64` and `QCTS_div64` `selection.npy`.
4. Cell 4: `run_benchmark(OUTPUT)` — 2 GPU parallel (`GPU 0: QCTS_top64`, `GPU 1: QCTS_div64`), `numerical_preflight`, 3 live `tqdm` bars, COCO metrics + ZIP.
5. Cell 5: Overall COCO table + `WITH_COORDS` vs `NO_CAM_TAG` breakdown table + `FileLink` for `map_qcts_results.zip`.

- [ ] **Step 3: Run full verification suite**

Run:
```powershell
D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m py_compile internvl_map_qcts\*.py
D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_map_qcts.py -v
git status --short
```
Expected: All tests PASS, `py_compile` exit code 0, zero legacy files modified.

---

## Self-Review Checklist
1. **Spec coverage:** Covers `P_last`, `"What is shown in these images?"` on 189 frames via `collect_prompt_attention`, exact Eq. (2) JS-divergence QCTS across 24 layers, 24-layer $l^\star$ histogram, `QCTS_top64` vs `QCTS_div64` (`K=64`, `K0=48`, Eq. 4 on raw `projected.npy` embeddings), ascending RoPE order, 2-GPU parallel execution, `numerical_preflight`, 3 live `tqdm` bars, `WITH_COORDS`/`NO_CAM_TAG` breakdown, ZIP bundle.
2. **No placeholders:** Every interface, tensor shape, equation, and test assertion is concrete and verified against existing repo code (`internvl_analysis/collector.py:128`, `internvl_analysis/worker.py:51-56`, `internvl_topk_benchmark/data.py:40-74`).
3. **Zero legacy edits:** Strictly isolated in `internvl_map_qcts/`, `notebooks/kaggle_internvl_map_qcts_benchmark.ipynb`, `tests/test_map_qcts.py`.
