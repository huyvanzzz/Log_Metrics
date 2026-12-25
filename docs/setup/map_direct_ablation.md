# MAP direct pruning: thuật toán và cách setup (Sum24 vs MAP-QCTS vs MAP-QCTS + diversity, 153 / 76 token)

- **Paper:** MAP ("MAPML"), [arXiv 2608.06411](https://arxiv.org/abs/2608.06411). Không có code, PDF không có phụ lục.
  Ablation này theo kiểu "Teacher Selection for Direct Pruning" (Fig. 5) của paper: chọn token thẳng từ attention
  của model đầy đủ, không có predictor.
- **Code ở đây:** `internvl_driving_pruners/direct.py` (điểm, chọn token, kiểm tra), `map_method.py` (Eq. 1, 2, 4),
  `teacher.py` (tính attention), `engine.py` (cắt trước layer 0 và sinh). Sum24 dùng lại `internvl_sum24.data.sum_layers`
  và export attention có sẵn (chỉ đọc, không sửa).
- **Code của team để đối chiếu:** `internvl_map_qcts` (JS và Eq. 4 được port và có test so khớp).
- Phần chung (input Kaggle, smoke, nhiều version, lỗi): [README.md](README.md).

---

## 1. Thuật toán

Ký hiệu: 6 camera × 256 = `N = 1536` token ảnh; 24 tầng LLM; ngân sách `K` = 153 (↓90%) hoặc 76 (↓95%).
Mọi config: **không có predictor hay MLP/router**; mỗi câu test có một vector điểm `s ∈ R^1536`; chọn `K` token trên
cả 6 camera cùng lúc (global); **cắt trước layer 0**.

### 1.1 Attention từng tầng
Có hai loại "query" để đo attention text → ảnh ở tầng `l`:

- **`mean` (MAP Eq. 1)**, code `map_method.layer_distribution` qua `engine.PruneContext.attention`:
  1. Tính lại xác suất attention của tầng `l` từ input của tầng (attention_norm → wqkv → RoPE, cùng mask causal và
     padding như forward), FP32, **trung bình theo head**.
  2. Lấy các hàng là **mọi token câu hỏi** (`common.question_positions`: sau ảnh cuối, trước `<|im_end|>`, bỏ token
     template), các cột là 1536 token ảnh.
  3. Trung bình theo token câu hỏi: `a^l` (khối lượng thô, `Σ a^l ≤ 1`), rồi chuẩn hóa L1: `p^l = a^l / Σ a^l`.
- **`meanraw`**: như `mean` bước 1–3 nhưng **không chuẩn hóa**, dùng `a^l`. Code `map_method.make_observer(store, raw)`
  ghi `attention[:, visual].mean(0)` ngay trước `layer_distribution`.
- **`last`** (query của Sum24): xác suất attention của **token cuối prompt** tới 1536 token ảnh ở từng tầng, lấy từ
  prompt-attention export có sẵn (collector `internvl_analysis.collector.collect_prompt_attention`).

### 1.2 Bốn kiểu điểm `s`
| Nguồn | Công thức | Paper |
|---|---|---|
| `sum24-last` | `s = Σ_{l=0..23} p^l_last` (đúng phép `internvl_sum24.data.sum_layers`) | Baseline Sum24 của nhóm |
| `sum24-mean` | `s = Σ_l p^l_mean` (mỗi tầng đã chuẩn hóa về tổng 1, 24 tầng trọng số bằng nhau) | Biến thể |
| `sum24-meanraw` | `s = Σ_l a^l_mean` (không chuẩn hóa, như `sum24-last`; chỉ đổi query từ token cuối sang trung bình token câu hỏi) | Biến thể |
| `qcts-mean` | `s = p^{l*}_mean`, `l* = argmax_l JS(p^l ‖ p^l_ref)` | **MAP Eq. 1 + Eq. 2** |
| `qcts-last` | như trên với `p^l_last` và tham chiếu `last` | Biến thể |

**QCTS (Eq. 2)**, code `map_method.qcts` / `js_divergence`:
1. Câu tham chiếu `REFERENCE_QUESTION` (mặc định "What is shown in these images?") chạy **một lần mỗi frame**
   (phase `teacher_ref`) để có `p^l_ref` cho cả 24 tầng.
2. Mỗi câu test (phase `teacher`) có `p^l` cho cả 24 tầng.
3. JS tính trong **FP64**, log tự nhiên, sau khi chuẩn hóa L1 từng tầng, bỏ số hạng `0·log0`:
   `JS(p, q) = ½ KL(p ‖ m) + ½ KL(q ‖ m)`, `m = (p + q)/2`.
4. `l* = argmax_l JS` (tầng khác câu tham chiếu nhiều nhất, tức phụ thuộc câu hỏi nhiều nhất); điểm `s = p^{l*}`.

### 1.3 Chọn token
- **Top-K** (`direct.top_k`): `K` điểm lớn nhất, sắp xếp ổn định (bằng nhau thì chỉ số nhỏ hơn trước). Cho cùng tập
  token với cách chọn của Sum24 gốc.
- **Eq. 4, có đa dạng** (`map_method.select`), với `v_i` = embedding ảnh đã chiếu (input của layer 0):
  1. Chọn `K0` token có điểm cao nhất (sắp xếp ổn định).
  2. `B` = cơ sở trực chuẩn của span các `v` đã chọn (QR; nếu thiếu hạng thì SVD, ngưỡng hạng tương đối).
     Phần dư `r_i = v_i − B Bᵀ v_i`.
  3. Lặp `K − K0` lần: chọn `j* = argmax_j s_j · ‖r_j‖` trong các token chưa chọn; thêm hướng `r_{j*}/‖r_{j*}‖` vào
     cơ sở (trừ hình chiếu khỏi mọi phần dư).

### 1.4 Cắt và sinh
`direct.make_plan` + `engine`: giữ `K` token ảnh đã chọn ngay **trước layer 0**; token giữ thứ tự gốc và vị trí RoPE
gốc; token text không cắt; mọi tầng và mọi bước decode chỉ thấy `K` token. Greedy, EOS, tối đa 512 token.

### 1.5 Các config
| Config (K = 153) | Điểm | Chọn |
|---|---|---|
| `direct_sum24-last_t0153` | `sum24-last` | Top-K |
| `direct_qcts-mean_t0153_topk` | `qcts-mean` | Top-K |
| `direct_qcts-mean_t0153_k0-0115` | `qcts-mean` | Eq. 4, K0 = 115 |
| `direct_sum24-mean_t0153` (nếu `SUM24_QUERIES` có `'mean'`) | `sum24-mean` | Top-K |
| `direct_sum24-meanraw_t0153` (nếu `SUM24_QUERIES` có `'meanraw'`) | `sum24-meanraw` | Top-K |
| `direct_qcts-last_t0153_topk` / `_k0-0115` (nếu `QCTS_QUERIES` có `'last'`) | `qcts-last` | Top-K / Eq. 4 |

Với K = 76: `_t0076`, K0 = 57 (`_k0-0057`).

---

## 2. Tham số và nguồn

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Eq. 1: trung bình head, rồi trung bình token câu hỏi, chuẩn hóa L1 | | Paper Eq. 1 |
| Câu tham chiếu | "What is shown in these images?" | Team (số nhiều vì 6 camera); paper: "What is shown in this image?" |
| `l*` | argmax JS trên 24 tầng | Paper Eq. 2 |
| JS | FP64, log tự nhiên, bỏ `0·log0` | Khớp hàm của `internvl_map_qcts` |
| Eq. 4 | top-K0 rồi tham lam `s · ‖v − BBᵀv‖`, `v` = embedding layer 0 | Paper Eq. 4 |
| K0 | `round(0.75·K)` = 115 / 57 | Team (48 với K = 64); paper không cho |
| Chế độ nhiều camera | global (chọn trên cả 1536) | Lựa chọn của nhóm |
| Tầng cắt | trước layer 0 | Paper |
| Sum24 | token cuối prompt, tổng 24 tầng | Sum24 gốc của nhóm |
| Sinh | greedy, 512 token, batch 8 | Giao thức chung |

## 3. Khác với paper
- Câu tham chiếu số nhiều.
- K0 lấy theo team vì paper không cho.
- Eq. 4: cơ sở bằng QR, chuyển sang SVD khi thiếu hạng, với **ngưỡng hạng tương đối** (`internvl_map_qcts` dùng ngưỡng
  tuyệt đối 1e-7, giữ lại hướng nhiễu FP32 khi có embedding trùng). Khi đủ hạng, tập token chọn ra trùng với code team.
- Paper không nói cách gộp nhiều camera: ở đây chọn global trên 1536 token.

## 4. Kiểm chứng (test trong `tests/`)
| Kiểm tra | Test |
|---|---|
| Top-K cho cùng tập token với cách chọn của Sum24 | `test_driving_pruners_integration.py::test_direct_top_k_matches_sum24_selection` |
| Cả pipeline: Sum24-mean bằng tổng các tầng Eq. 1, Sum24-meanraw bằng tổng attention thô, QCTS bằng tầng `l*`, mọi config giữ đúng K token | `test_direct_pipeline_end_to_end` (cần transformers 4.46.3) |
| `meanraw` = trung bình token câu hỏi trước chuẩn hóa; đường MAP không đổi khi không ghi raw | `test_observer_raw_is_question_mean_before_renormalisation` |
| Điểm `sum24-meanraw` lấy đúng `layer_sum_raw` của chunk teacher; chunk cũ thiếu trường này thì báo lỗi | `test_build_scores_writes_sum24_meanraw` |
| Tên config, validate, thêm config vào OUTPUT cũ | `test_direct_configs_and_validation`, `test_prepare_direct_writes_refs_spec_and_allows_added_configs` |
| JS khớp hàm của team | `test_driving_pruners_methods.py::test_qcts_js_matches_team_implementation` |
| Eq. 4 khớp code team (kể cả trùng điểm và embedding trùng); khớp phép chiếu tính thô | `test_diversity_matches_team_implementation_incl_ties_and_duplicates`, `test_map_select_matches_naive_projection` |
| Attention tự tính khớp attention eager gốc | `test_driving_pruners_engine.py::test_context_attention_matches_native_eager` |
| Cắt ở layer 0 khớp đường top-K có sẵn | `test_layer0_prune_matches_existing_topk_path` |
| Khi chạy (Cell 7): mỗi câu giữ đúng K, Top-K đúng bằng top-K của điểm, Eq. 4 chứa top-K0 và khác Top-K | `direct.check` |

---

## 5. Setup và chạy (notebook `notebooks/kaggle_internvl_direct_pruning.ipynb`)

**Input:**
- Cache (test-only hoặc all-split) và model, như [README.md](README.md).
- **Prompt-attention export** cho các nguồn `last` (gồm Sum24): dataset `attention-internvl` (`attention.npy`,
  `manifest.json`, `metadata.json`, `samples.jsonl`). Export phải tạo từ **cùng cache**; Cell 3 kiểm tra.
- Chỉ chạy MAP (không Sum24): `SUM24_QUERIES = []`, không cần export.

**Cell 2** (ngoài khối đầu vào chung):
```python
ATTENTION_INPUT = ''          # thư mục export; '' = tự tìm
TOTAL_TOKENS = [153, 76]
K0 = {153: 115, 76: 57}
SUM24_QUERIES = ['last']      # [] = bỏ Sum24; thêm 'mean' và/hoặc 'meanraw' nếu muốn
QCTS_QUERIES = ['mean']       # 'mean' = MAP Eq. 1
REFERENCE_QUESTION = 'What is shown in these images?'
SMOKE_ROWS = 200              # None = đủ 16,817 câu
RUN_CONFIGS = None            # None = tất cả, [] = chỉ teacher + điểm
PREVIOUS_OUTPUT = ''
```

**Thứ tự cell:**
| Cell | Làm gì |
|---|---|
| 3 | Chuẩn bị run; in mọi config với trạng thái `done` / `RUN` / `later` |
| 4 | `teacher_ref` (câu tham chiếu, mỗi frame một lần) rồi `teacher` (24 tầng Eq. 1 và attention thô cho mọi câu test; bỏ qua nếu không có nguồn `mean` / `meanraw`) |
| 5 | Tính điểm từng câu (CPU), in histogram `l*` theo tầng |
| 6 | Sinh câu trả lời cho `RUN_CONFIGS`, mỗi GPU một worker |
| 7 | Kiểm tra (`direct.check`) |
| 8–9 | Chấm điểm (`drivevqa_eval`), tạo zip |

**Chạy:**
1. Smoke `SMOKE_ROWS = 200` (OUTPUT `smoke200`), interactive. Không được chấm điểm; Cell 7 phải đạt.
2. Chạy đủ `SMOKE_ROWS = None` (OUTPUT `full`), chia version:
   - Version 1: `RUN_CONFIGS = []` (chỉ teacher và điểm), hoặc thêm 1–2 config.
   - Version sau: gắn output version trước,
     `PREVIOUS_OUTPUT = '/kaggle/input/<notebook>/internvl_direct_pruning_outputs/full'`, liệt kê config trong
     `RUN_CONFIGS` (tên lấy từ Cell 3). Teacher, điểm, config đã xong không chạy lại.
   - Mỗi version chấm và zip mọi config đã xong.

**Ví dụ chỉ đo Sum24 với trung bình token câu hỏi (có và không chuẩn hóa), không cần export:**
```python
SUM24_QUERIES = ['mean', 'meanraw']
QCTS_QUERIES = []
```
Vẫn chạy `teacher_ref` (189 frame, nhẹ) vì phase `teacher` tính luôn QCTS. Cell 4 chạy `teacher` trên mọi câu test
(prefill đủ 24 tầng + tính lại attention); thời gian chưa đo. Dùng **OUTPUT mới**: chunk teacher tạo trước thay đổi
này không có `layer_sum_raw`.

**Ví dụ chỉ chạy hai config MAP ở mức 153:**
```python
SUM24_QUERIES = []
RUN_CONFIGS = ['direct_qcts-mean_t0153_topk', 'direct_qcts-mean_t0153_k0-0115']
```

**Kiểm tra nhanh kết quả:** histogram `l*` ở Cell 5 cho biết QCTS chọn tầng nào; nếu gần như mọi câu chọn cùng một
tầng thì QCTS gần với "dùng một tầng cố định".
