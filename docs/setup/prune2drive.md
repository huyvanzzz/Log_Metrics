# Prune2Drive: thuật toán và cách setup (153 / 76 token)

- **Paper:** Prune2Drive, CVPR 2026, [arXiv 2508.13305](https://arxiv.org/abs/2508.13305) (kể cả phụ lục).
- **Code gốc:** [MinhaoXiong/Prune2Drive](https://github.com/MinhaoXiong/Prune2Drive), commit `af5b0ec` (repo chỉ
  có commit này, một nhánh `main`). File liên quan:
  `transformers/src/transformers/models/llama/modeling_llama.py` (`farway_point_sampling`, `fastv_forward`),
  `scripts/inference.py`, `scripts/drive_nni.py`, `scripts/run_drive_nni.py`, `llava/model/llava_arch.py`.
- **Code ở đây:** `internvl_driving_pruners/prune2drive.py` (T-FPS, chia token theo camera),
  `engine.py` (cắt trong LLM và sinh), `tpe.py` (tìm tỉ lệ), `bench.py` (benchmark).
- Phần chung (input Kaggle, smoke, chạy qua nhiều version, lỗi thường gặp): [README.md](README.md).

Prune2Drive có hai phần: (A) chọn token trong từng camera bằng T-FPS, (B) tỉ lệ giữ token riêng cho từng camera,
tìm offline bằng TPE. Chạy bằng hai notebook: tìm tỉ lệ (TPE) rồi benchmark.

---

## 1. Thuật toán

Ký hiệu: 6 camera, mỗi camera `M = 256` token ảnh (InternVL2.5-2B; DriveMM của paper có 729), tổng `N = 1536`.
Ngân sách `K` (153 hoặc 76) = tổng số token ảnh giữ lại, cộng cả 6 camera.

### 1.1 Số token mỗi camera: lúc tìm và lúc benchmark khác nhau
Code gốc `llava_arch.py` (đoạn `Use_redundancy`): `fastv_r[p] = fused[p]·0.1·6`, camera `p` giữ
`int(729·fastv_r[p])` (`modeling_llama.py` dòng 1047). Code ở đây: `tpe.search_counts` (lúc tìm),
`prune2drive.view_counts` → `common.allocate` (lúc benchmark).

- **Lúc tìm (TPE), không chuẩn hóa, theo code gốc:** `k_p = int(256 · α_p · 0.1 · 6)`, tối thiểu 1. Tổng
  `= 153.6·Σα`, thay đổi theo `α`, nên phạt `λ·Σα` có tác dụng thật. Ví dụ trial đầu (mọi `α = 0.9`):
  138 token/camera, 828 token. Mỗi camera giữ tối đa 153 token (α = 1).
- **Lúc benchmark, chuẩn hóa:** `k_p ∝ α_p`, `k_p ≥ 1`, `k_p ≤ 256`, `Σ k_p = K` đúng tuyệt đối (153 hoặc 76).
  Mỗi camera nhận trước 1 token, phần còn lại chia tỉ lệ `α`, làm tròn theo phần dư lớn nhất. Cùng một
  `best.json` dùng cho cả 153 và 76.

Lưu ý về nguồn (đã kiểm tra trong repo): đoạn `0.1·6` nằm trong khối `if Use_redundancy:` với
`Use_redundancy = False`, và phần entropy nó cần bị comment, nên trong bản phát hành tỉ lệ TPE không đi vào việc cắt
token ở đâu cả. Đây là đường nối duy nhất trong code giữa tỉ lệ TPE và số token. Paper (Sec. 3.2) gọi α là
"retention ratios" và không có hệ số `0.1·6`.

Với cùng bộ α, hệ số này nhân đều 6 camera nên không đổi tỉ lệ giữa các camera; nó chỉ đổi tổng số token mỗi trial
lúc tìm (và vì thế có thể đổi bộ α mà TPE chọn). Tỉ lệ được tìm ở tổng `153.6·Σα` nhưng dùng ở 153 / 76 token; nếu
`Σα` của bộ tốt nhất khác 1 nhiều thì có lệch (xem mục 3).

### 1.2 T-FPS trong một camera
Paper Sec. 3.1 (Fig. 3a); code gốc `farway_point_sampling`; code ở đây `prune2drive.farthest_point_sampling`.

Input: hidden state `X ∈ R^{256×2048}` của các token ảnh của camera đó, và số token cần giữ `k`.
1. Chuẩn hóa L2 từng hàng; ma trận khoảng cách `D = 1 − X̂ X̂ᵀ`; đường chéo `D_ii = +∞`.
   Tính **cùng dtype với hidden state** (FP16 trên GPU), như code gốc.
2. **Điểm đầu** = "điểm cô lập nhất": `i_1 = argmax_i min_j D_ij`.
   Paper viết điểm đầu ngẫu nhiên; code gốc dùng điểm cô lập nhất, ở đây theo code.
3. **Lặp** `k − 1` lần: với mỗi token chưa chọn `j`, `d_j = min_{i ∈ S} D_ij`; chọn `j* = argmax d_j`
   (bằng nhau thì lấy chỉ số nhỏ nhất, như `torch.argmax`).
4. Trả về `k` chỉ số đã chọn.

### 1.3 Cắt trong LLM và sinh câu trả lời
Code gốc `fastv_forward`; code ở đây `prune2drive.make_plan` + `engine.prefill` / `engine.decode_step`.
1. Prefill chạy bình thường đến **trước decoder layer 1** (`fastv_k = 1` trong `inference.py`). Layer 0 thấy đủ
   1536 token ảnh và lưu KV của tất cả.
2. Trước layer 1, với từng camera `p`, chạy T-FPS trên **hidden state đi vào layer 1** (output của layer 0, chưa
   norm) để giữ `k_p` token.
3. Bỏ các token ảnh còn lại khỏi chuỗi. Token giữ lại theo **thứ tự gốc** (`keep_indexs.sort()`) và giữ **vị trí
   RoPE gốc** (`position_ids = keep_indexs`). Token text không bị cắt.
4. Layer 1–23 chỉ chạy trên chuỗi đã rút gọn, mask causal trên chuỗi đó.
5. **Decode:** layer 0 vẫn dùng KV đầy đủ (1536 token ảnh), layer 1–23 dùng KV đã cắt. Vị trí của token mới
   sinh tính theo độ dài chuỗi gốc. Chỉ cắt ở prefill, không cắt lại khi decode.
6. Greedy, dừng ở EOS `<|im_end|>`, tối đa 512 token.

### 1.4 Tìm tỉ lệ từng camera bằng TPE
Paper Sec. 3.2 (Eq. 1–2) và Bảng 8 phụ lục; code gốc `run_drive_nni.py` / `drive_nni.py`; code ở đây
`tpe.py`, `runtime.prepare_tpe`.

Paper: `α* = argmax_α M(α; D_val, W)`, `M(α) = R(α) − λ·Σα`. Ở đây:
1. **Dữ liệu:** câu `train-500` … `train-999` của split train theo thứ tự trong file (code gốc:
   `data_all[500:1000]`). File train vốn đã xáo trộn: 500 câu này nằm trên 475 frame.
2. **Nhóm câu:** câu yes/no (luật `drivevqa_eval.build_key.assign_acc_types`, áp trên cả split train) → ACC;
   mọi câu khác → language. Với 500 câu này: 139 câu ACC, 361 câu language.
3. **Trial 0:** mọi `α_p = 0.9` (Bảng 8, "initial pruning ratio").
4. **Mỗi trial:** TPE đề xuất `α_p ∈ [0.01, 1]`; số token như 1.1 (lúc tìm); chạy 1.2–1.3 trên 500 câu; điểm:
   - `language = (BLEU-1 + BLEU-2 + BLEU-3 + BLEU-4)/4/3 + ROUGE-L/3 + CIDEr/10/3`, tokenize PTB, trên câu không
     phải yes/no. Trọng số theo `eval_language_score` của code gốc; thứ tự khóa của gói `language_evaluation` mà
     trọng số này dựa vào **chưa được xác minh**.
   - `ACC` = khớp chính xác `prediction == reference` trên câu yes/no.
   - `score = 0.5·language + 0.5·ACC − 0.05·Σα`.
5. 100 trial, **tuần tự** một worker (`trial_concurrency = 1` như code gốc). TPE của Optuna, tham số mặc định.
6. `best.json` (schema v2) = trial có `score` cao nhất, giữ **tỉ lệ thô** `α`, kèm `sum_ratios`,
   `search_tokens`, `reward`. Benchmark chuẩn hóa theo 1.1.

---

## 2. Tham số và nguồn

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Tầng cắt | trước layer 1 | Code gốc `inference.py` (`fastv_k=1`) |
| Khoảng cách T-FPS | `1 − cos`, FP16, đường chéo ∞ | Code gốc |
| Điểm đầu T-FPS | điểm cô lập nhất | Code gốc (paper ghi ngẫu nhiên) |
| Ngân sách benchmark | `K` token từ layer 1, cộng 6 camera; 153 (↓90%), 76 (↓95%) | Cách báo cáo của paper ("Retain 72 tokens per image"); mức 76 là lựa chọn của nhóm |
| Số token lúc tìm | `int(256·α·0.1·6)`, không chuẩn hóa | Code gốc `llava_arch.py` (khối `Use_redundancy`, đang bị tắt) |
| Dữ liệu tìm | `train-500` … `train-999` (thứ tự file) | Code gốc `data_all[500:1000]` (paper: lấy ngẫu nhiên từ train) |
| Số vòng / khoảng / khởi đầu | 100 / [0.01, 1] / 0.9 | Paper Bảng 8 |
| Reward | `0.5·language + 0.5·ACC`, ACC = câu yes/no | Trọng số code gốc; chọn câu ACC là lựa chọn của nhóm (xem mục 3) |
| Phạt λ | 0.05 · Σα | Paper Eq. 2 + Bảng 8 (code gốc 0.03) |
| Tầng cắt khi tìm | 1 | Giống lúc suy luận (code tìm gốc dùng 3, xem mục 3) |
| Thuật toán tìm | TPE Optuna, mặc định, tuần tự | Code gốc dùng TPE của NNI |
| Sinh | greedy, 512 token, batch 8 | Giao thức chung của mọi phương pháp |

## 3. Khác với paper / code gốc

| | Paper / code gốc | Ở đây | Lý do |
|---|---|---|---|
| Số token benchmark | `int(729·r_p)`, tổng tự do | Chuẩn hóa `Σ k_p = K` đúng, mỗi camera ≥ 1 | So công bằng với phương pháp khác ở cùng số token. Lệch: tỉ lệ tìm ở tổng `153.6·Σα` nhưng dùng ở 153 / 76 |
| Phạt | Paper `λ = 0.05`, code `0.03` | 0.05 | Theo paper |
| Đổi α ra số token lúc tìm | Paper: α là "retention ratios" (Sec. 3.2), không có hệ số; Bảng 8 gọi là "pruning ratio". Code: `α·0.1·6` | `int(256·α·0.1·6)` | Theo code gốc (khác paper) |
| Dữ liệu tìm | Paper: ngẫu nhiên từ train; code: `test_llama.json[500:1000]` | `train-500` … `train-999` của bộ này | Theo cách cắt của code; nội dung câu khác file của họ |
| Vòng / khoảng | Code: 1000 / [0.1, 1] | 100 / [0.01, 1] | Theo paper Bảng 8 |
| Tầng cắt khi tìm | Code tìm: `fastv_k = 3` | 1 | Script tìm phát hành thiếu `fastv_r`, `prune_method` mà code model cần, nên không chạy được; tìm và suy luận cùng điều kiện |
| Thư viện TPE | NNI mặc định: 20 trial ngẫu nhiên đầu, nhóm tốt `min(ceil(0.25·√N), 25)` | Optuna mặc định: 10 trial đầu, nhóm tốt `min(ceil(0.1·N), 25)` | Cùng thuật toán; cả hai xét từng camera độc lập |
| Accuracy trong reward | Paper: không có ACC. Code: câu có đáp án 1 chữ cái (câu trắc nghiệm A/B/C/D do `convert_data.py` của DriveLM tạo) | Câu yes/no | Bộ này không có câu A/B/C/D nào (0 / 341,381 câu train, 0 / 16,817 câu test, đã kiểm tra). Bộ chấm chính thức DriveLM (`evaluation.py`) cũng tính accuracy cho câu yes/no (tag 0) |
| Suy luận phát hành | `inference.py` chia đều `0.095`; đường dùng tỉ lệ tìm (`llava_arch.py`, `Use_redundancy = False`) bị tắt và còn trộn entropy mà paper không nhắc | Dùng tỉ lệ TPE | Paper (Bảng 1 trùng dòng "TPE" của Bảng 7) và MVPruner đều báo cáo Prune2Drive với tỉ lệ đã tìm |
| Sinh | `max_new_tokens = 1024`, batch 1 | 512, batch 8 | Giao thức chung |
| Model / dữ liệu / chấm | DriveMM (729 token/ảnh), leaderboard DriveLM | InternVL2.5-2B + LoRA (256 token/ảnh), `drivevqa_eval` | Không so trực tiếp với số trong paper |

**Lưu ý công bằng:** theo cách tính ngân sách của paper, layer 0 của Prune2Drive thấy đủ 1536 token, còn MAP direct
cắt trước layer 0. Cách tính này **có lợi cho Prune2Drive**.

## 4. Kiểm chứng (test trong `tests/`)

| Kiểm tra | Test |
|---|---|
| T-FPS cho đúng tập token như bản chép nguyên văn `farway_point_sampling`, ở FP32 và FP16 | `test_driving_pruners_methods.py::test_tfps_matches_official_code` |
| Mỗi camera giữ đúng `k_p` token | `test_prune2drive_plan_counts_per_view` |
| Chia ngân sách: tổng đúng, có trần, tỉ lệ | `test_allocate_sums_caps_and_is_proportional` |
| Engine không cắt khớp `model.generate`; cắt giữa LLM rồi decode có cache khớp tính lại từ đầu | `test_driving_pruners_engine.py::test_keep_all_plan_matches_native_generate`, `test_mid_layer_cached_decode_matches_recompute` |
| `total_tokens`, tên config; `best.json` v1 phải cùng ngân sách và layer; v2 dùng cho mọi ngân sách, phải cùng layer | `test_driving_pruners_integration.py::test_prune2drive_total_tokens_and_tpe_budget_check` |
| Số token lúc tìm = `int(256·α·0.1·6)`, không chuẩn hóa | `test_tpe_search_counts_follow_official_fastv_r` |
| Lấy đúng câu `train-500` … `train-999`; chỉ câu yes/no vào ACC | `test_prepare_tpe_takes_rows_500_to_1000_and_yes_no_acc` |
| Điểm TPE: language trên câu không ACC, ACC khớp chính xác, trừ `λ·Σα` | `test_tpe_score_split_by_acc_type` |
| TPE: trial đầu, chạy tiếp sau khi ngắt, `best.json` v1 và v2 (tỉ lệ thô) | `test_tpe_storage_resume_and_best`, `test_tpe_best_v2_keeps_raw_ratios` |
| Trên GPU khi chạy: engine không cắt phải sinh đúng từng token như HF (preflight) | `bench.preflight` |

Thứ tự camera: `camera_paths` trong dataset là dict có tên (`Front`, `Front-Left`, …); cache xếp theo
`internvl_benchmark/cache.py::CAMERAS` = Front, Front-Left, Front-Right, Back, Back-Left, Back-Right, và
`best.json` ghi nhãn theo đúng thứ tự đó.

---

## 5. Setup và chạy

### Bước 1: tìm tỉ lệ (notebook `notebooks/kaggle_internvl_prune2drive_tpe.ipynb`)
**Input:** cache **all-split** (bắt buộc, vì dùng câu train) và model.

**Cell 2** (ngoài khối đầu vào chung, để mặc định):
```python
LAYER = 1
ROWS = (500, 1000)
PENALTY = 0.05
TPE_TRIALS = 100
SEARCH_SPACE = (0.01, 1.0)
INITIAL_RATIO = 0.9
SPLIT = 'train'
SEED = 2026
PREVIOUS_OUTPUT = ''
```

**Chạy:** Save Version → Save & Run All. Một lần tìm, một GPU. Cell 3 phải in `rows train-500 ... train-999 |
yes/no (ACC): 139 | language: 361`. Thời gian: chưa đo; các trial đầu giữ nhiều token hơn (trial 0 giữ 828) nên
mỗi trial có thể lâu hơn lần chạy trước (khoảng 2.5 phút/trial ở 153 token).

**Kết quả** ở `/kaggle/working/internvl_driving_pruners_tpe/search/`:
- `best.json` (schema v2): `ratios` (thô), `sum_ratios`, `search_tokens`, `counts` (lúc tìm), `score`, `reward`,
  `language`, `accuracy`, `uniform_score`. Cell 4 in thêm số token mỗi camera sau khi chuẩn hóa về 153 và 76.
- `trials.json`, `tpe_journal.log`, `inputs.jsonl` (500 câu, có `acc_type`), `run.json`.

**Kiểm tra lệch tìm/dùng:** nếu `sum_ratios` khác 1 nhiều (`search_tokens` khác 153 nhiều), tỉ lệ được tìm ở số token khác xa 153 / 76. Nên chấm
lại bộ tỉ lệ đã chuẩn hóa trên chính 500 câu này để biết mức lệch (chỉ dùng train).

**Lần chạy cũ** (hai lần tìm riêng ở 153 và 76, tỉ lệ chuẩn hóa, không phạt, ACC trên 225 câu nhãn đóng của 500
câu ngẫu nhiên) không còn dùng: 153 cho `[41, 39, 9, 39, 22, 3]`, score 0.6864; 76 cho `[10, 19, 21, 20, 5, 1]`,
score 0.6367. Benchmark vẫn đọc được `best.json` v1 đó nếu cần.

**Không tìm lại TPE sau khi đã xem kết quả test.**

### Bước 2: benchmark (notebook `notebooks/kaggle_internvl_driving_pruners_benchmark.ipynb`)
**Input:** cache, model, và **output của notebook TPE**.

**Cell 2:**
```python
TPE_BEST = '/kaggle/input/<notebook-tpe>/internvl_driving_pruners_tpe/search/best.json'
CONFIGS = [
    dict(method='prune2drive', layer=1, total_tokens=153, ratios='tpe:' + TPE_BEST),
    dict(method='prune2drive', layer=1, total_tokens=76,  ratios='tpe:' + TPE_BEST),
]
LIMIT = 200            # smoke; sau đó None
PREVIOUS_OUTPUT = ''
```

**Chạy:**
1. Smoke `LIMIT = 200` (interactive). Cell 3 in `prune2drive_l01_t0153_tpe`, `prune2drive_l01_t0076_tpe`;
   Cell 4 chạy đến 200/200; Cell 5 không chấm (bình thường).
2. Chạy đủ `LIMIT = None`, Save & Run All. Ước tính khoảng 70–85 phút mỗi config, hai config song song.
3. Bị ngắt: version sau gắn output version trước,
   `PREVIOUS_OUTPUT = '/kaggle/input/<notebook-benchmark>/internvl_driving_pruners_outputs/benchmark'`, vẫn gắn output TPE.

**Kết quả:** Cell 5 in BLEU-1..4, METEOR, ROUGE-L, CIDEr, ACC-overall / yes_no / labels (kèm mốc majority) và
`final_tokens_per_view` (phải bằng số Cell 4 của notebook TPE in cho 153 / 76); Cell 6 tạo file zip.

**Tùy chọn, dòng tham khảo "chia đều"** (đúng như `inference.py` phát hành):
```python
    dict(method='prune2drive', layer=1, total_tokens=153),
    dict(method='prune2drive', layer=1, total_tokens=76),
```
