# DriveLM Official Val (`v1_1_val_nus_q_only.json`) Reusable Cache & Submission Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây dựng pipeline độc lập trên Kaggle T4×2 cho tập **DriveLM Official Val (`v1_1_val_nus_q_only.json`)**: (1) tạo **2 bộ cache tái sử dụng** (`val_projected_cache/` FP16 + `val_attention_cache/` đủ **24 tầng** gồm cả `attention.npy` `P_last` và `prior_q.npy` `Q` tại `img_end+1_newline`) đóng gói vào **ZIP #1 (`drivelm_val_caches.zip`)**; (2) chạy inference **3 config cân tải 2 GPU** (**GPU 0:** `Full_1536`, **GPU 1:** `L15_priortr_s_base` → nối tiếp `L15_priortr_s_plus_bias102`) đóng gói vào **ZIP #2 (`drivelm_val_outputs.zip`)** hoàn toàn **không chứa thông tin cá nhân**; và (3) tạo script đóng gói `submission.json` **100% offline trên máy cá nhân** nằm trong thư mục `local_drivelm_submit/` được chặn tuyệt đối khỏi git bằng `.git/info/exclude`.

**Architecture:** Package mới độc lập `internvl_drivelm_val/` (tái sử dụng read-only `internvl_benchmark.cache._native_extractor`, `internvl_benchmark.inputs.render_prompt`, `internvl_benchmark.adapter.fuse_and_compact`, `internvl_analysis.checkpoint.load_merged`/`prepare_model`, `internvl_analysis.collector.collect_replay_attention`, `internvl_topk_benchmark.config.GENERATION`, `internvl_bias_swap.selection`), 1 notebook duy nhất `notebooks/kaggle_internvl_drivelm_val_official.ipynb` (Cell 2 để trống `VAL_DATASET_INPUT = ''`, `VAL_CACHE_INPUT = ''`, `VAL_ATTN_INPUT = ''`), 1 bộ test CPU `tests/test_drivelm_val.py`, và 1 script offline nội bộ `local_drivelm_submit/pack_drivelm_submission.py` bị ignore cục bộ qua `.git/info/exclude`.

**Tech Stack:** Python 3.12, NumPy, PyTorch (`transformers==4.46.3`, `tokenizers==0.20.4`), `tqdm`, `pytest`, Kaggle T4 × 2.

## Global Constraints

- **Zero Legacy Edits:** Tuyệt đối KHÔNG sửa bất kỳ package hay file đã theo dõi nào trong repo (`internvl_benchmark/`, `internvl_analysis/`, `internvl_topk_benchmark/`, `internvl_bias_swap/`, `internvl_map_qcts/`, `internvl_router/`, `.gitignore`, `json/`, `router/`).
- **Strict Privacy & Git Exclusion:**
  - Trên Kaggle: tuyệt đối **KHÔNG** có trường `team`, `authors`, `email`, `institution`, `country` trong notebook hay trong bất kỳ file output/ZIP nào.
  - Trên máy cá nhân: toàn bộ script đóng gói & file nộp (`local_drivelm_submit/pack_drivelm_submission.py`, `local_drivelm_submit/submission_*.json`) đặt trong `local_drivelm_submit/` và thêm dòng `local_drivelm_submit/` vào `.git/info/exclude` (không sửa `.gitignore`) để **không bao giờ xuất hiện trong `git status` hay bị đẩy lên git**.
- **Official DriveLM Server Parity (`OpenDriveLab/DriveLM/challenge/evaluation.py:166-178`):**
  - Thứ tự QA trên mỗi frame: `perception + prediction + planning + behavior`, `id = f"{scene_id}_{frame_id}_{i}"`.
  - Mỗi phần tử trong `output_<config>.json`: `{"id": ..., "question": ..., "answer": ...}` (giữ nguyên `raw_question` gốc khi xuất `output.json`; bỏ `<image>\n` ở đầu nếu có trước khi gọi `render_prompt`).
  - `submission.json` offline (đúng `challenge/prepare_submission.py`): `{"method", "team", "authors", "email", "institution", "country", "results"}`.
- **Two Separate ZIPs:**
  - **ZIP #1:** `drivelm_val_caches.zip` (`ZIP_STORED` cho `.npy` để đóng gói siêu nhanh, chứa `val_projected_cache/` + `val_attention_cache/`).
  - **ZIP #2:** `drivelm_val_outputs.zip` (`ZIP_DEFLATED`, chỉ chứa `output_Full_1536.json`, `output_L15_priortr_s_base.json`, `output_L15_priortr_s_plus_bias102.json`, `swap_stats.json`, `run.json`).
- **2-GPU Load-Balanced Inference:**
  - **GPU 0:** `Full_1536` (`topk=False`).
  - **GPU 1:** `L15_priortr_s_base` (`K=64`, trước Block 0) → xong tự động chạy tiếp `L15_priortr_s_plus_bias102` (`K=64`, trước Block 0, +102 bias theo điểm `L17`).
- **GPU VRAM Hygiene:** Mọi bước chạy model trong process cha (cache projection / attention extraction) phải chạy trong subprocess hoặc dọn sạch `fused = None; model = None; gc.collect(); torch.cuda.empty_cache()` trong `finally:` để tránh OOM khi spawn 2 GPU worker.
- **No Auto-Commit:** Không tự commit/push trừ khi người dùng yêu cầu.

---

## File Structure

**Tracked (để push lên git cho Kaggle pull):**
- Create: `internvl_drivelm_val/requirements.txt`
- Create: `internvl_drivelm_val/__init__.py`
- Create: `internvl_drivelm_val/data.py` — tìm & parse `v1_1_val_nus_q_only.json` (hỗ trợ cả dict lồng chuẩn DriveLM lẫn list phẳng), map 6 camera chuẩn `CAMERAS`, resolve đường dẫn ảnh dưới `val_data/`/`nuscenes/`, tokenize prompt native + kiểm tra `92546` (1536 ảnh) & `92545` (`</img>`) + `prior_pos = img_end + 1`.
- Create: `internvl_drivelm_val/cache.py` — build/resume `val_projected_cache/` (`projected.npy` FP16 `(F, 6, 256, 2048)` + `index.json` + `cache_meta.json`) bằng `_native_extractor` trong subprocess GPU 0 sạch VRAM (hoặc load lại từ `VAL_CACHE_INPUT`).
- Create: `internvl_drivelm_val/attention.py` — trích xuất 1 lượt forward trên 2 GPU cho đủ **24 tầng (`0..23`)**, lưu `val_attention_cache/` (`attention.npy` `P_last` FP32 `(N, 24, 1536)`, `prior_q.npy` FP32 `(N, 24, 1536)`, `samples.jsonl`, `meta.json`) với resume nguyên tử theo batch (hoặc load lại từ `VAL_ATTN_INPUT`).
- Create: `internvl_drivelm_val/worker.py` — worker GPU chạy 1 hoặc nhiều config tuần tự (`--configs Full_1536` trên GPU 0; `--configs L15_priortr_s_base,L15_priortr_s_plus_bias102` trên GPU 1), hỗ trợ cả `topk=False` (`Full_1536`) và `topk=True` (`K=64`), resume nguyên tử từng batch, heartbeat.
- Create: `internvl_drivelm_val/runtime.py` — `prepare_val_run(...)` (build/load 2 cache + tạo `drivelm_val_caches.zip` + sinh `selection.npy` cho `L15_priortr_s_base` & `L15_priortr_s_plus_bias102`) và `run_val_benchmark(...)` (chạy song song GPU 0 vs GPU 1 với 3 thanh `tqdm` live, xuất 3 file `output_<config>.json` + `drivelm_val_outputs.zip`).
- Create: `notebooks/kaggle_internvl_drivelm_val_official.ipynb` — 5 cell chuẩn Kaggle T4×2 (Cell 2 để trống `VAL_DATASET_INPUT = ''`, `VAL_CACHE_INPUT = ''`, `VAL_ATTN_INPUT = ''`, Cell 5 hiển thị `FileLink` cho cả 2 ZIP).
- Create: `tests/test_drivelm_val.py` — unit test CPU đầy đủ (parser `scene_frame_i`, multi-config sequential worker, 2 ZIP riêng biệt, không chứa PII, AST notebook).

**Local-only (GIT-IGNORED qua `.git/info/exclude`, TUYỆT ĐỐI KHÔNG push lên git):**
- Append `local_drivelm_submit/` to `.git/info/exclude`
- Create: `local_drivelm_submit/pack_drivelm_submission.py` — script offline chạy trên máy cá nhân để đóng gói `output_<config>.json` + thông tin cá nhân thành `submission_<config>.json` chuẩn DriveLM.

---

### Task 1: Package scaffold & DriveLM Val Parser (`internvl_drivelm_val/data.py`)

**Files:**
- Create: `internvl_drivelm_val/requirements.txt`
- Create: `internvl_drivelm_val/__init__.py`
- Create: `internvl_drivelm_val/data.py`
- Test: `tests/test_drivelm_val.py`

**Interfaces:**
- Produces:
  - `CONFIG_NAMES = ('Full_1536', 'L15_priortr_s_base', 'L15_priortr_s_plus_bias102')`
  - `IMG_TOKEN_ID = 92546`, `IMG_END_TOKEN_ID = 92545`, `LAYERS = 24`, `VISUAL = 1536`
  - `find_val_json(val_dataset_input: str) -> Path`
  - `parse_val_questions(val_json_path: Path, image_root: Path) -> tuple[list[dict], list[list[str]]]`
  - `tokenize_val_rows(rows: list[dict], model_dir: str) -> list[dict]`

- [ ] **Step 1: Write failing unit tests for `find_val_json` and `parse_val_questions`**

Verify exact `id = f"{scene_id}_{frame_id}_{i}"` ordering (`perception + prediction + planning + behavior`), leading `<image>\n` stripping for `question` while preserving `raw_question`, `CAM_FRONT..CAM_BACK_RIGHT` canonical ordering, path resolution under `val_data/` / `nuscenes/` / filename fallback, and unique frame deduplication.

- [ ] **Step 2: Run test to verify failure**

Run: `D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_drivelm_val.py -v`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `requirements.txt`, `__init__.py`, and `data.py`**

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/test_drivelm_val.py -v`
Expected: PASS.

---

### Task 2: Reusable Visual Cache (`cache.py`) & Full 24-Layer Attention Cache (`attention.py`)

**Files:**
- Create: `internvl_drivelm_val/cache.py`
- Create: `internvl_drivelm_val/attention.py`
- Modify: `tests/test_drivelm_val.py`

**Interfaces:**
- Produces:
  - `build_or_load_val_cache(cache_dir: Path, unique_frame_abs_paths: list[list[str]], model_dir: str, *, val_cache_input: str = '', extractor_fn=None) -> Path`
    - If `val_cache_input` provided: validates `projected.npy` shape `(F, 6, 256, 2048)` FP16 & returns its path.
    - Else builds crash-resumably into `cache_dir` using `internvl_benchmark.cache._native_extractor` (running in a clean subprocess or cleaning `gc.collect(); torch.cuda.empty_cache()` in `finally:`), writes `projected.npy`, `index.json`, `cache_meta.json`.
  - `build_or_load_val_attention(attn_dir: Path, rows: list[dict], cache_dir: Path, model_dir: str, *, val_attn_input: str = '', batch_size: int = 4, num_gpus: int = 2, collector_fn=None) -> Path`
    - If `val_attn_input` provided: validates `attention.npy` & `prior_q.npy` shapes `(N, 24, 1536)` FP32 & returns its path.
    - Else launches 2-GPU sharded extraction (or `collector_fn` in CPU tests) running `collect_replay_attention(model, fused, prior_queries, image_positions=..., layer_ids=list(range(24)), query_groups={'last': last_queries})` in ONE pass over all 24 layers, merges shards atomically into `attention.npy` `(N, 24, 1536)` FP32, `prior_q.npy` `(N, 24, 1536)` FP32, `samples.jsonl`, `meta.json`.

- [ ] **Step 1: Write failing unit tests for `build_or_load_val_cache` and `build_or_load_val_attention` (with mock `extractor_fn` & `collector_fn`, verifying build, resume, and external input reuse)**

- [ ] **Step 2: Run test to verify failure**

- [ ] **Step 3: Implement `cache.py` and `attention.py`**

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/test_drivelm_val.py -v`
Expected: PASS.

---

### Task 3: Load-Balanced 2-GPU Worker & Runtime (`worker.py`, `runtime.py`) + 2 Separate ZIPs

**Files:**
- Create: `internvl_drivelm_val/worker.py`
- Create: `internvl_drivelm_val/runtime.py`
- Modify: `internvl_drivelm_val/__init__.py`
- Modify: `tests/test_drivelm_val.py`

**Interfaces:**
- Produces:
  - `generate_val_batch(model, tokenizer, rows, projected, *, topk: bool) -> list[dict]`
  - `execute_val_config(root, *, config_name, batch_size, rows, selection, model, tokenizer, projected_arr, attempt, rank=0, generate_fn=None, progress=...) -> int`
  - `prepare_val_run(output, *, val_dataset_input: str, val_cache_input: str = '', val_attn_input: str = '', merged_model_input: str = '', base_input: str = '', top_k: int = 64, batch_size_full: int = 4, batch_size_topk: int = 8, attn_batch_size: int = 4) -> dict`
    - Builds/loads both caches, creates **ZIP #1 (`drivelm_val_caches.zip`)** (`ZIP_STORED`), computes `s15 = compute_priortr_s_last(q15, p15)`, saves `configs/L15_priortr_s_base/selection.npy` and `configs/L15_priortr_s_plus_bias102/selection.npy` (`build_bias_mask()` 102 positions, L17-ranked), writes `swap_stats.json`, `inputs.jsonl`, `execution.json`, `run.json`.
  - `run_val_benchmark(output) -> dict`
    - Spawns **GPU 0** (`--configs Full_1536`) and **GPU 1** (`--configs L15_priortr_s_base,L15_priortr_s_plus_bias102`) in parallel with 3 live `tqdm` bars (`GPU 0 (Full_1536)`, `GPU 1 (L15_base -> L15_bias102)`, `Total`).
    - Calls `build_val_outputs(root)` to emit exact DriveLM `output_Full_1536.json`, `output_L15_priortr_s_base.json`, `output_L15_priortr_s_plus_bias102.json` and bundle **ZIP #2 (`drivelm_val_outputs.zip`)** (zero personal info!).

- [ ] **Step 1: Write failing unit tests for multi-config sequential GPU1 execution, exact `output_<config>.json` schema (`id, question, answer`), and both ZIPs (`drivelm_val_caches.zip` & `drivelm_val_outputs.zip`) containing zero PII**

- [ ] **Step 2: Run test to verify failure**

- [ ] **Step 3: Implement `worker.py`, `runtime.py`, and export `prepare_val_run` + `run_val_benchmark` in `__init__.py`**

- [ ] **Step 4: Run test to verify pass**

Run: `pytest tests/test_drivelm_val.py -v`
Expected: PASS.

---

### Task 4: Kaggle Notebook (`notebooks/kaggle_internvl_drivelm_val_official.ipynb`) & Git-Excluded Local Offline Packer (`local_drivelm_submit/pack_drivelm_submission.py`)

**Files:**
- Create: `notebooks/kaggle_internvl_drivelm_val_official.ipynb`
- Modify: `tests/test_drivelm_val.py`
- Modify (local-only, untracked): `.git/info/exclude` (append `local_drivelm_submit/`)
- Create (local-only, git-excluded): `local_drivelm_submit/pack_drivelm_submission.py`

- [ ] **Step 1: Write failing notebook AST & privacy test in `tests/test_drivelm_val.py`**

Verify 5 code cells, valid `ast.parse` on every cell, `VAL_DATASET_INPUT = ''`, `VAL_CACHE_INPUT = ''`, `VAL_ATTN_INPUT = ''`, `prepare_val_run`, `run_val_benchmark`, `drivelm_val_caches.zip`, `drivelm_val_outputs.zip`, and NO personal info fields (`email`, `institution`) anywhere in the notebook.

- [ ] **Step 2: Create `notebooks/kaggle_internvl_drivelm_val_official.ipynb`**

5 cells:
1. Cell 1: Git pull/clone, pip install `-r internvl_drivelm_val/requirements.txt` preserving CUDA torch, evict cached `internvl_drivelm_val` modules, check `transformers==4.46.3` & `tokenizers==0.20.4`.
2. Cell 2: User-filled `VAL_DATASET_INPUT = ''`, optional `VAL_CACHE_INPUT = ''`, `VAL_ATTN_INPUT = ''`, `MERGED_MODEL_INPUT = ''`, `BASE_INPUT = ''`, `ADAPTER_REPO`, `ADAPTER_REVISION`, `TOP_K = 64`, `BATCH_SIZE_FULL = 4`, `BATCH_SIZE_TOPK = 8`, `ATTN_BATCH_SIZE = 4`, `HF_TOKEN`.
3. Cell 3: `PREP = prepare_val_run(...)` — builds/loads Visual Cache + 24-layer Attention Cache, creates **ZIP #1 (`drivelm_val_caches.zip`)**, prints `swap_stats` & cache ZIP link.
4. Cell 4: `REPORT = run_val_benchmark(OUTPUT)` — GPU 0 runs `Full_1536`, GPU 1 runs `L15_priortr_s_base` → `L15_priortr_s_plus_bias102`, creates **ZIP #2 (`drivelm_val_outputs.zip`)**.
5. Cell 5: Displays summary table (config, count, elapsed_s, output JSON path) + `FileLink` for BOTH **`drivelm_val_caches.zip`** and **`drivelm_val_outputs.zip`**.

- [ ] **Step 3: Add `local_drivelm_submit/` to `.git/info/exclude` and create `local_drivelm_submit/pack_drivelm_submission.py`**

`pack_drivelm_submission.py` supports:
- `--input` (`output_<config>.json` or a folder/ZIP containing `output_*.json`)
- `--output` (`submission_<config>.json`)
- `--method`, `--team`, `--authors`, `--email`, `--institution`, `--country` (or editing constants at the top of the local script — safely git-excluded!).
- Validates every entry has `id`, `question`, `answer`, unique `id`s, non-empty list, writes exact DriveLM `submission.json`.

- [ ] **Step 4: Run full verification**

Run:
```powershell
D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m py_compile internvl_drivelm_val\*.py local_drivelm_submit\pack_drivelm_submission.py
D:\AntigravityData\antigravity\brain\135d280d-e558-4760-9394-775e215ffcc1\scratch\venv\Scripts\python.exe -m pytest tests/test_drivelm_val.py -v
git status --short
```
Expected: All tests PASS, `py_compile` exit 0, `local_drivelm_submit/` does NOT appear in `git status --short`, zero legacy files modified.
