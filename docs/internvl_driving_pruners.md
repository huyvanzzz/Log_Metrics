# Prune2Drive, MVPruner và MAP trên InternVL2.5-2B (LoRA)

Package mới: [`internvl_driving_pruners/`](../internvl_driving_pruners). Branch `duong-ablation` (nhánh tối giản: chỉ giữ code mà các notebook dưới đây cần).

## Cái gì mới, cái gì dùng lại

**Viết mới hoàn toàn** (không sửa file nào có sẵn):

| File | Nội dung |
|---|---|
| `engine.py` | Chạy LLM từng layer, cắt visual token **bên trong LLM** tại layer chỉ định (batch có left padding). Layer trước điểm cắt giữ đủ KV cache, layer sau chỉ giữ token còn lại; RoPE position gốc. |
| `prune2drive.py`, `tpe.py` | T-FPS theo code chính thức + tìm tỉ lệ từng camera bằng TPE. |
| `mvpruner.py` | Hai stage DRA/CCTS và IRA/ITS. |
| `map_method.py`, `teacher.py` | MAP: teacher QCTS, predictor, chọn token Eq. 4, train. |
| `config.py`, `data.py`, `runtime.py`, `jobs.py`, `worker.py`, `bench.py`, `reporting.py` | Cấu hình, dữ liệu, chạy 2 GPU có resume, chấm điểm, ZIP. |
| `direct.py` | Prune trực tiếp (không predictor): điểm Sum24 / QCTS, chọn Top-K hoặc Eq. 4, kiểm tra smoke. |
| `scripts/build_internvl_driving_pruners_notebooks.py` | Sinh 4 notebook bên dưới. |
| `tests/test_driving_pruners_*.py` | 38 test. |

**Chỉ import để dùng lại, không sửa**: nạp model LoRA đã merge (`internvl_analysis.checkpoint`),
projected cache (`internvl_analysis.runtime/cache`, `internvl_benchmark.cache`), template prompt
(`internvl_benchmark.inputs`), `fuse_and_compact` (`internvl_benchmark.adapter`), bộ chấm
`drivevqa_eval/` (chép nguyên từ nhánh `internvl2-5-2b-benchmark`, không sửa: PTB COCOEvalCap BLEU1-4, METEOR,
ROUGE-L, CIDEr trên đủ 16,817 câu và ACC trên 7,525 câu nhãn đóng; chạy smoke thì không chấm vì bộ này cần đủ câu),
cell đồng bộ source Kaggle (`scripts/build_internvl_analysis_notebooks.setup`).
`internvl_cdpruner` **không** được dùng.

## Quy trình trên Kaggle (Internet + T4 x2)

1. [`kaggle_internvl_prune2drive_tpe.ipynb`](../notebooks/kaggle_internvl_prune2drive_tpe.ipynb)
   (tùy chọn) → `best.json` với tỉ lệ từng camera. Cần cache **all-split**.
2. [`kaggle_internvl_map_train.ipynb`](../notebooks/kaggle_internvl_map_train.ipynb)
   → `predictor/best.pt`. Cần cache **all-split**.
3. [`kaggle_internvl_driving_pruners_benchmark.ipynb`](../notebooks/kaggle_internvl_driving_pruners_benchmark.ipynb)
   → chạy toàn bộ test (16,817 câu) cho từng phần tử trong `CONFIGS`, ra `reports/summary.csv` và ZIP.

Mọi notebook đều resume được: chạy lại cell là nối tiếp. Đổi code hoặc tham số của một config đã
chạy thì bị từ chối (đổi `OUTPUT` hoặc đổi tên config); thêm config mới vào OUTPUT cũ thì được.
Trước khi benchmark, mỗi GPU kiểm tra engine (giữ hết token) sinh **đúng** token như `model.generate` gốc.

Mức giữ mặc định: trung bình **64 token/camera** (384/1536). Đổi bằng `tokens_per_view`.

## 1. Prune2Drive (bảng chính, 153 / 76 token)

Nguồn: [arXiv 2508.13305](https://arxiv.org/abs/2508.13305) (kể cả phụ lục),
[code chính thức](https://github.com/MinhaoXiong/Prune2Drive) commit `af5b0ec`.

**Chọn token** (theo code, có test so khớp với bản chép nguyên văn `farway_point_sampling`):
- Cắt trước decoder layer 1 (`fastv_k=1` trong `inference.py`), trên hidden state vào layer đó; layer 0 thấy đủ
  1536 token. T-FPS riêng từng camera, khoảng cách `1 − cos`, đường chéo = ∞, điểm đầu là "điểm cô lập nhất".
- **Ngân sách theo cách paper báo cáo** ("Retain 72 tokens per image"): `total_tokens=153` / `76` là số token giữ
  từ layer 1 trở đi, cộng cả 6 camera. Số token từng camera tỉ lệ với `ratios`, tổng đúng bằng ngân sách
  (code gốc dùng `int(729·r)`, tổng lệch vài token).
- `ratios='tpe:<best.json>'`: `best.json` v2 (cài từ 2026-12-24) giữ tỉ lệ thô của **một** lần tìm, được chuẩn
  hóa về ngân sách của từng config (153 và 76 dùng chung). `best.json` v1 cũ phải cùng ngân sách; cả hai phải cùng layer.

**Tìm tỉ lệ từng camera** (notebook TPE, **một lần tìm** cho mọi ngân sách). Chi tiết và cách kiểm tra:
[`docs/setup/prune2drive.md`](setup/prune2drive.md).

| | Paper (Bảng 8) | Code `run_drive_nni.py` / `drive_nni.py` | Dùng ở đây |
|---|---|---|---|
| Dữ liệu | 500 mẫu ngẫu nhiên từ **train** | `test_llama.json[500:1000]` | câu `train-500` … `train-999` (thứ tự file) |
| Số vòng | 100 | 1000 | 100 |
| Khoảng tỉ lệ | [0.01, 1] | [0.1, 1] | [0.01, 1] |
| Khởi đầu | 0.9 | — | trial đầu: mọi camera 0.9, tức chia đều |
| Phạt | λ = 0.05 | 0.03 | 0.05 · Σα |
| Số token lúc tìm | α là tỉ lệ giữ từng camera | `int(729·α·0.1·6)` (`llava_arch.py`, đoạn bị tắt) | `int(256·α·0.1·6)`, không chuẩn hóa (theo code) |
| Tầng cắt khi tìm | — | 3 (`fastv_k=3` trong `drive_nni.py`; `inference.py` dùng 1) | 1, giống lúc suy luận |
| Chạy trial | — | tuần tự (`trial_concurrency = 1`), NNI | tuần tự, 1 worker, Optuna |
| Reward | độ tương đồng ngôn ngữ, scale 0.5 | 0.5·language + 0.5·accuracy (câu đáp án 1 chữ cái) | 0.5·language + 0.5·ACC (câu yes/no) |

- language = BLEU1-4/4/3 + ROUGE-L/3 + CIDEr/10/3 (PTB), tính trên các câu không thuộc nhóm ACC, như code gốc.
- ACC = khớp chính xác trên các câu **yes/no** theo quy tắc của `drivevqa_eval` (áp lên toàn bộ split train).
  Accuracy gốc chỉ đếm đáp án một chữ cái (câu A/B/C/D), mà bộ dữ liệu này không có.
- TPE dùng Optuna (code gốc dùng NNI; cùng thuật toán TPE, chi tiết cài đặt khác). `best.json` ghi thêm điểm của
  trial chia đều (`uniform_score`) để so.
- Khoảng cách T-FPS tính bằng dtype của hidden state (FP16 trên GPU), giống code gốc.
- "Tầng cắt khi tìm": lúc tìm tỉ lệ, mỗi trial phải chạy model có cắt token để chấm điểm. Script tìm của họ
  (`drive_nni.py`) cắt trước layer 3, còn script suy luận (`inference.py`) cắt trước layer 1. Script tìm như bản
  phát hành cũng thiếu `fastv_r` và `prune_method` mà code model cần, nên có vẻ là bản cũ. Ở đây tìm và suy luận
  cùng cắt trước layer 1, để tỉ lệ tìm được dùng đúng điều kiện lúc chạy thật.
- Giữ khác code gốc để công bằng giữa các phương pháp: `max_new_tokens=512` (gốc 1024), batch 8 có padding (gốc 1).

## 2. MVPruner

Nguồn: [arXiv 2606.27660](https://arxiv.org/abs/2606.27660) (v2). **Không tìm thấy code chính thức**; cài sát
paper nhất có thể theo Sec. 3.4–3.6, Algorithm 1 và Sec. 4.1. Package `internvl_online_pruning` của team (nhánh
`internvl2-5-2b-benchmark`) là cách hiểu khác (relevance softmax dot, chia camera bằng softmax) và không được dùng.

Theo nguyên văn paper:
- DRA (Eq. 1–3): khoảng cách `1 − cos` trong từng camera, `S^u_{p,i}` = min theo `j ≠ i`, `S^u_p` = trung bình;
  `k_{1,p} = r1·P·Ŝ^u_p·M` với `Ŝ^u_p` chia cho tổng các camera, nên tỉ lệ giữ trung bình đúng bằng `r1`.
- CCTS (Algorithm 1, Eq. 4): `R_{p,i}` = trung bình cosine giữa token ảnh và từng token câu hỏi (Fig. 3:
  `cos` rồi `mean`), khởi tạo bằng `argmax R`, rồi lặp `argmax U·R`. Mặc định `relevance_norm='raw'`, tức dùng
  đúng giá trị cosine. `'minmax'` là tùy chọn lệch khỏi paper.
- IRA (Eq. 5–6): `S^r_p` = trung bình attention từ token câu hỏi tới các token của camera;
  `k_{2,p} ∝ k_{1,p}·(1 + Ŝ^r_p − Ŝ^u_p)`, với `Ŝ^r`, `Ŝ^u` chuẩn hóa theo camera ("compensatory normalization").
  ITS: giữ top-`k_{2,p}` theo `S^r_{p,i}`.
- Ngân sách (Sec. 4.1): cắt trước layer 0 và một layer sâu, tỉ lệ giữ `r` và `r²`, mức cắt tính bằng **số token
  trung bình qua mọi layer**. `total_tokens=153` cho K1 = 261 và K2 = 45; `total_tokens=76` cho K1 = 139 và K2 = 13
  (trung bình đúng 153.0 và 76.0, stage 2 ở layer 12). Vẫn đặt được `r1`, `r2` trực tiếp.

Chỗ paper không nói, mình chọn (đánh dấu `# CHOICE` trong code):
- Stage 2 ở layer 12 trên 24 layer (paper: 16 trên 32 hoặc 28; team cũng dùng 12). Đổi được bằng `stage2_layer`.
- Làm tròn: K1 làm tròn trước, K2 chọn sao cho trung bình gần `total_tokens` nhất; số token từng camera làm tròn
  theo phần dư lớn nhất để tổng đúng K1 và K2, mỗi camera trong `[1, k_{1,p}]`, phần vượt chia lại.
- Attention stage 2 = trung bình mọi head của layer đó, query là các token câu hỏi.
- Hòa điểm: chọn token có chỉ số nhỏ hơn (sort ổn định).
- Log mỗi câu (`mvpruner_budget` trong predictions): `k1`, `k2`, `diversity`, `view_relevance` và
  `relevance_negative_fraction` (tỉ lệ token có cosine âm ở stage 1; nếu cao thì chế độ `raw` có thể chọn token gần trùng).

## 3. MAP ("MAPML")

Nguồn: [arXiv 2608.06411](https://arxiv.org/abs/2608.06411). Không có code, PDF không có phụ lục.

Theo paper: teacher Eq. 1 (attention text→ảnh trung bình head và token câu hỏi, chuẩn hóa L1), QCTS Eq. 2
(câu tham chiếu "What is shown in this image?", `l* = argmax JS`), predictor Eq. 3 (MLP f_T/f_V, W_Q/W_K,
RoPE, softmax trên visual token), loss `KL(teacher ‖ dự đoán)`, chọn token Eq. 4 (top-K0 rồi tham lam
`p̂ · ‖v − BBᵀv‖`), cắt trước layer 0.

Mình chọn (tham số trong notebook): MLP 2 lớp GELU 2048→1024→1024, `d=128`, RoPE base 1e6 (của LLM),
AdamW lr 1e-4, 3 epoch, batch 16, `K0 = K/2`, 20k mẫu train và 2k mẫu val. Câu tham chiếu tính một lần cho mỗi frame.
Nhiều camera: `mode='global'` (chọn trên cả 1536 token) hoặc `'per_view'` (mỗi camera đúng K token).
Dữ liệu: `DATASET='drivelm'`; dataset khác cần thêm một adapter trong `data.py` và cache tương ứng.

## 4. Prune trực tiếp: Sum24 vs MAP-QCTS (Top-K) vs MAP-QCTS + diversity

Notebook [`kaggle_internvl_direct_pruning.ipynb`](../notebooks/kaggle_internvl_direct_pruning.ipynb).
**Không có predictor hay scorer học**: điểm của từng visual token lấy thẳng từ attention của model sau LoRA trên
chính mẫu test; chọn trên cả 1536 token của 6 camera; cắt trước layer 0. Đây là kiểu ablation
"Teacher Selection for Direct Pruning" (Fig. 5) của paper MAP. Không chạy config full (đã có số).

| Config (ví dụ K = 153) | Điểm | Chọn |
|---|---|---|
| `direct_sum24-last_t0153` | Tổng 24 tầng của attention token cuối prompt, lấy từ prompt-attention export cũ; đúng phép tính `internvl_sum24.data.sum_layers` | Top-K |
| `direct_sum24-mean_t0153` | Tổng 24 tầng của attention MAP Eq. 1 (chỉ khi `SUM24_QUERIES` có `'mean'`) | Top-K |
| `direct_qcts-mean_t0153_topk` | Attention MAP Eq. 1 tại l\* = argmax_l JS(p^l ‖ p^l_ref) (Eq. 2) | Top-K |
| `direct_qcts-mean_t0153_k0-0115` | như trên | Eq. 4: top-K0 rồi tham lam `p̂ · ‖v − BBᵀv‖`, v = embedding visual đã chiếu |
| `direct_qcts-last_t0153_topk` / `_k0-0115` | QCTS trên attention token cuối prompt (cùng query với Sum24; chỉ khi `QCTS_QUERIES` có `'last'`) | Top-K / Eq. 4 |

- `QCTS_QUERIES` mặc định `['mean']` = MAP Eq. 1: attention text→vision trung bình theo head, rồi theo **mọi token
  câu hỏi**, chuẩn hóa L1. Export cũ chỉ có token cuối prompt, nên chế độ này tính mới attention 24 tầng cho tập
  test (phase `teacher`). `'last'` lấy P_l thẳng từ export (giống Sum24 và `internvl_map_qcts` của team), không cần
  phase `teacher`.
- Câu tham chiếu `REFERENCE_QUESTION` mặc định **"What is shown in these images?"** (số nhiều, như team, vì có
  6 camera; paper ghi "What is shown in this image?"). Mỗi frame tính một lần ở phase `teacher_ref`, lưu cả bản
  Eq. 1 (cho `mean`) và bản token cuối prompt bằng đúng collector đã tạo export (cho `last`).
- JS tính chính xác trong FP64 (bỏ số hạng 0·log0), sau khi chuẩn hóa L1 từng tầng; khớp hàm của `internvl_map_qcts`.
- Eq. 4: top-K0 sắp xếp ổn định; cơ sở B0 bằng QR, chuyển sang SVD khi thiếu hạng, với ngưỡng hạng **tương đối**
  (`internvl_map_qcts` dùng ngưỡng tuyệt đối 1e-7, ngưỡng này giữ lại hướng nhiễu FP32 khi có embedding trùng).
  Khi đủ hạng, tập token chọn ra trùng với code của team (có test).
- Top-K sắp xếp ổn định, cho cùng tập token với cách chọn của Sum24 gốc (có test so khớp).
- `TOTAL_TOKENS = [153, 76]` (cắt 90% / 95%). `K0` là số tuyệt đối cho từng mức, mặc định `{153: 115, 76: 57}`
  = round(0.75·K), giống tỉ lệ của team (K0 = 48 với K = 64). Paper không cho K0.
- Thứ tự cell: teacher_ref → teacher (bỏ qua nếu không có nguồn `mean`) → scores (CPU) → benchmark → checks → điểm → ZIP. Notebook in histogram l\* theo tầng cho từng nguồn QCTS.
- Smoke: `SMOKE_ROWS = 200` (OUTPUT `smoke200`), kiểm tra mỗi mẫu giữ đúng K token, Top-K đúng bằng top-K của điểm,
  Eq. 4 chứa top-K0 và khác Top-K. Sau đó `SMOKE_ROWS = None` (OUTPUT `full`, 16,817 câu).
- **Chia lần chạy đủ thành nhiều version Kaggle:**
  - `RUN_CONFIGS`: các config sinh trong version này. `None` = tất cả, `[]` = chỉ teacher và điểm.
    Cell 3 in tên mọi config kèm trạng thái `done` / `RUN` / `later`.
  - `PREVIOUS_OUTPUT`: thư mục OUTPUT (có `run.json`) của version trước, gắn làm input. Thư mục này được chép
    sang `/kaggle/working`, nên config đã xong, teacher và điểm không phải chạy lại.
    Không chép bản ghi worker và ZIP; không bao giờ ghi đè một OUTPUT đã có run.
  - Mỗi version kiểm tra, chấm và đóng ZIP mọi config đã xong tới lúc đó, nên version cuối có đủ bảng.
  - Giữ nguyên commit và môi trường Kaggle giữa các version (Settings > Environment: pin to original), vì đổi
    code hay phiên bản thư viện thì run từ chối chạy tiếp.
- Thêm `'mean'` vào `SUM24_QUERIES` sau này vẫn dùng chung OUTPUT; teacher không phải chạy lại.
- Notebook đồng bộ thêm `internvl_sum24` và `internvl_topk_benchmark` (đọc export, phép tính Sum24).

## Kiểm chứng

- Engine (CPU, model InternLM2 tí hon, FP32): giữ hết token thì khớp `model.generate`; cắt ở layer 0
  khớp đường top-K hiện có; cắt ở hai layer giữa LLM rồi decode có cache khớp tính lại từ đầu; attention
  tự tính khớp attention eager gốc.
- Thuật toán: T-FPS khớp code chính thức; CCTS và Eq. 4 khớp bản brute-force.
- Prune trực tiếp: Top-K khớp cách chọn của Sum24; Sum24-mean bằng tổng các tầng Eq. 1; QCTS bằng tầng l\*; mọi config giữ đúng 153 hoặc 76 token; JS và Eq. 4 khớp bản port từ `internvl_map_qcts`.
- Chưa chạy trên GPU / dữ liệu thật: kết quả, tốc độ và VRAM cần xác nhận khi chạy Kaggle.
