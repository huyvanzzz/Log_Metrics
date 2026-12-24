# MAP có predictor: thuật toán và cách setup

> **Chưa chạy trên Kaggle.** Thuật toán viết theo code hiện có; cần xác nhận khi chạy lần đầu.

- **Paper:** MAP ("MAPML"), [arXiv 2608.06411](https://arxiv.org/abs/2608.06411). Không có code, PDF không có phụ lục.
- **Code ở đây:** `internvl_driving_pruners/map_method.py` (Eq. 1–4, predictor), `teacher.py` (teacher và train),
  `engine.py` (cắt và sinh), notebook `kaggle_internvl_map_train.ipynb` và notebook benchmark.
- Bản không có predictor (chọn thẳng từ attention của model): [map_direct_ablation.md](map_direct_ablation.md).
  Teacher (Eq. 1–2) và Eq. 4 dùng **chung code** với bản đó.
- Phần chung (input Kaggle, smoke, nhiều version, lỗi): [README.md](README.md).

---

## 1. Thuật toán

Ký hiệu: 1536 token ảnh (6 × 256), 24 tầng, embedding `D = 2048`.

### 1.1 Teacher (Eq. 1) và chọn tầng teacher (QCTS, Eq. 2)
Giống [map_direct_ablation.md](map_direct_ablation.md) mục 1.1–1.2, nguồn `mean`:
1. `p^l` = attention của tầng `l`, trung bình head, trung bình mọi token câu hỏi, chuẩn hóa L1 trên 1536 token ảnh.
2. Câu tham chiếu **"What is shown in this image?"** (chữ của paper, `map_method.REFERENCE_QUESTION`), mỗi frame một
   lần → `p^l_ref`.
3. `l* = argmax_l JS(p^l ‖ p^l_ref)` (FP64); teacher của câu đó là `p^{l*}`.

Phase `teacher_ref` (tham chiếu, cho mọi frame của train + val) rồi `teacher` (20k câu train + 2k câu val).

### 1.2 Predictor (Eq. 3)
`map_method.AttentionPredictor`, input lấy ở **input của layer 0** (`map_method.predictor_inputs`):
- `t_m` = embedding các token câu hỏi, `v_n` = embedding ảnh đã chiếu; mỗi token kèm vị trí RoPE gốc.
- `q_m = RoPE(W_Q f_T(t_m))`, `k_n = RoPE(W_K f_V(v_n))`; `f_T`, `f_V` là MLP 2 lớp
  (`Linear(2048→1024) → GELU → Linear(1024→1024)`), `W_Q`, `W_K`: `1024 → d = 128`, không bias.
- RoPE kiểu rotate-half như InternLM2, base `1e6`.
- `p̂_n = mean_m softmax_n(q_m · k_n / √d)`: softmax trên 1536 token ảnh cho từng token câu hỏi, rồi trung bình
  theo token câu hỏi.

### 1.3 Huấn luyện
`teacher.run_train`:
- Loss `KL(p^{l*} ‖ p̂)`, trung bình theo batch.
- AdamW, lr `1e-4`, weight decay 0, batch 16, 3 epoch, seed 2026 (thứ tự trộn theo `seed + epoch`).
- Sau mỗi epoch tính KL trên 2k câu val; lưu `best.pt` ở epoch có KL val thấp nhất. Có `last.pt` để chạy tiếp
  sau khi ngắt.

### 1.4 Chọn token (Eq. 4) và cắt
`map_method.make_plan` + `select`, **trước layer 0**:
- `mode='global'`: `K = total_tokens` token trên cả 1536 token; `K0 = int(k0_ratio · K)` (làm tròn xuống).
  Chọn top-K0 theo `p̂`, rồi tham lam `p̂_j · ‖v_j − BBᵀv_j‖` cho đến đủ `K` (giống direct mục 1.3).
- `mode='per_view'`: mỗi camera đúng `tokens_per_view` token, chọn như trên trong từng camera.
- `k0_ratio = 1.0`: top-K thuần, không đa dạng.
- Token giữ thứ tự và vị trí RoPE gốc; mọi tầng và mọi bước decode chỉ thấy `K` token.

---

## 2. Tham số và nguồn

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Teacher Eq. 1, QCTS Eq. 2, câu tham chiếu "this image" | | Paper |
| Predictor: MLP `f_T`, `f_V`, `W_Q`, `W_K`, RoPE, softmax trên token ảnh | | Paper Eq. 3 |
| Kích thước MLP 2048→1024→1024, `d = 128` | | **Lựa chọn của nhóm** (paper không cho) |
| RoPE base `1e6` | | Theo LLM InternLM2 |
| Loss `KL(teacher ‖ dự đoán)` | | Paper |
| AdamW, lr 1e-4, 3 epoch, batch 16, 20k train / 2k val | | **Lựa chọn của nhóm** |
| Eq. 4, cắt trước layer 0 | | Paper |
| K0 | `int(k0_ratio·K)`; mặc định `k0_ratio = 0.5` | **Lựa chọn** (paper không cho). Bản direct dùng `round(0.75·K)` |
| Nhiều camera | `global` / `per_view` | **Lựa chọn** |

## 3. Khác với paper / điểm cần lưu ý
- Mọi kích thước và siêu tham số huấn luyện là lựa chọn của nhóm.
- **Câu tham chiếu khác bản direct:** bản này dùng "this image" (chữ của paper), bản direct dùng "these images"
  (theo team). Muốn so hai bản với nhau thì nên thống nhất.
- **K0 khác bản direct:** `int(0.75·153) = 114` so với `round(0.75·153) = 115` ở bản direct.

## 4. Kiểm chứng (test trong `tests/`)
| Kiểm tra | Test |
|---|---|
| QCTS và hình dạng predictor | `test_driving_pruners_methods.py::test_map_qcts_and_predictor_shapes` |
| JS khớp code team; Eq. 4 khớp code team và phép chiếu tính thô | `test_qcts_js_matches_team_implementation`, `test_diversity_matches_team_implementation_incl_ties_and_duplicates`, `test_map_select_matches_naive_projection` |
| Teacher và một bước train | `test_driving_pruners_integration.py::test_map_teacher_and_training_step` |
| Ba phase end-to-end (CPU, model tí hon) | `test_map_phases_end_to_end` |
| Mọi phương pháp sinh được và giữ đúng ngân sách | `test_every_method_generates_with_expected_budgets` |

---

## 5. Setup và chạy

### Bước 1: train (notebook `notebooks/kaggle_internvl_map_train.ipynb`)
**Input:** cache **all-split** (bắt buộc) và model.

**Cell 2:**
```python
DATASET = 'drivelm'
TRAIN_SAMPLES = 20000
VAL_SAMPLES = 2000
SEED = 2026
PREDICTOR = dict(hidden_dim=1024, proj_dim=128, rope_base=1_000_000.0)
EPOCHS = 3
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.0
TRAIN_BATCH_SIZE = 16
```
**Chạy:** Save & Run All. Ba phase lần lượt `teacher_ref` → `teacher` → `train`; bị ngắt thì chạy lại cell phase.

**Kết quả:** `/kaggle/working/internvl_driving_pruners_map/predictor/best.pt`, `history.json` (KL train/val từng epoch,
histogram `l*` của tập train).

### Bước 2: benchmark (notebook `notebooks/kaggle_internvl_driving_pruners_benchmark.ipynb`)
**Input:** cache, model, output notebook train.

**Cell 2**, `CONFIGS`:
```python
PREDICTOR = '/kaggle/input/<notebook-train>/internvl_driving_pruners_map/predictor/best.pt'
CONFIGS = [
    dict(method='map', mode='global', total_tokens=153, k0_ratio=0.75, predictor=PREDICTOR),
    dict(method='map', mode='global', total_tokens=76,  k0_ratio=0.75, predictor=PREDICTOR),
]
```
Tên config: `map_global_t0153_div-k0-0.75`. Code kiểm tra `best.pt` không đổi kể từ lúc chuẩn bị run.

Chạy smoke (`LIMIT = 200`) rồi chạy đủ như [README.md](README.md).
