# HAWK: thuật toán và cách setup

> **Chưa chạy trên Kaggle.** Mới kiểm tra bằng test CPU trên model tí hon; thời gian chạy và kết quả chưa có.

- **Paper:** HAWK, [arXiv 2604.07812](https://arxiv.org/abs/2604.07812) (v1).
- **Code gốc:** [peppery77/HAWK](https://github.com/peppery77/HAWK), commit `3af2071`.
- **Code ở đây:** `internvl_driving_pruners/hawk.py`; dùng lại `engine.py` (cắt và sinh), `bench.py` (chạy, chạy tiếp),
  `runtime.py` (chuẩn bị run) làm hạ tầng.
- **Quy tắc:** người dùng chọn **ưu tiên code gốc khi paper và code khác nhau**.
- Phần chung (input Kaggle, smoke, nhiều version, lỗi): [README.md](README.md).

HAWK có hai giai đoạn: đo trọng số head một lần, rồi dùng trọng số đó để cắt token cho từng câu hỏi.

---

## 1. Thuật toán

### 1.1 Giai đoạn 1: trọng số head (Sec. 1, Eq. 3)
Code gốc chỉ có sẵn 28 trọng số của Qwen2.5-VL-7B (`src/hawk/config.py`), **không có script đo**. Phần này viết theo paper:
1. Model đầy đủ (không cắt token) trả lời `n` câu hỏi, được `S_base`.
2. Với mỗi head `i`: không cho head `i` nhìn token ảnh, trả lời lại cùng `n` câu, được `S_i`.
3. `ΔS_i = S_base − S_i`; `S'_i = ΔS_i − min_i ΔS_i`; `w_i = S'_i / Σ_i S'_i` (`head_weights`).

Paper lấy trung bình `w_i` qua nhiều dataset. Ở đây chỉ có DriveLM nên không có bước trung bình.

**Cách tắt head** (`ablate_head`): ở ma trận attention của head `i`, các **cột** ứng với token ảnh được gán số âm rất lớn
(`finfo.min`, cùng giá trị với mask sẵn có của model) trước softmax. Áp dụng cho mọi hàng query, cả lúc đọc prompt lẫn
từng bước sinh. Các head khác giữ nguyên. Không cắt token nào trong giai đoạn này.

**Hai phiên bản**, vì paper và code gốc đều không nói tắt ở layer nào
([issue 4](https://github.com/peppery77/HAWK/issues/4) hỏi câu này, chưa được trả lời khi kiểm tra ngày 2026-12-29):

| Phiên bản (`scope`) | Tắt head `i` ở | Số lượt chạy |
|---|---|---|
| `layer0` | chỉ layer 0, nơi HAWK lấy Q/K để chấm điểm | 16 |
| `all` | cả 24 layer (head cùng số thứ tự) | 16 |

Cộng một lượt gốc dùng chung: **33 lượt**. Head đánh số từ 0 đến 15.

### 1.2 Giai đoạn 2: chấm điểm và cắt token (Sec. 3.3, Eq. 4–7)
Làm trước layer 0, theo `src/hawk/pruning.py`:
1. Cho embedding qua LayerNorm đầu vào của layer 0, lấy `Q` của token câu hỏi và `K` của token ảnh. **Không dùng RoPE.**
   `K` của nhóm được lặp lại cho các head dùng chung (`layer0_query_key`; code gốc dòng 259–276).
2. Với head `i`: `c^i_k = mean_j(Q^i_j · K^i_k / √d)` trên các token câu hỏi `j`, không softmax (Eq. 5–6; dòng 96–98).
3. Chia `c^i` cho chuẩn L2 của nó trên 1536 token ảnh (dòng 104).
4. `I_k = Σ_i w_i · c^i_k` (Eq. 7; dòng 126–127).
5. Giữ `K` token có `I_k` cao nhất, chọn chung trên cả 6 camera (dòng 151). Bằng điểm thì lấy chỉ số nhỏ hơn.
6. Token giữ lại theo đúng thứ tự và vị trí RoPE gốc, rồi chạy 24 layer như thường.

Giai đoạn 2 luôn chấm điểm ở layer 0; hai phiên bản chỉ khác bộ trọng số `w`.

---

## 2. Tham số và nguồn

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Số token giữ | 153 và 76 trên 1536 | Người dùng chọn, cùng ngân sách với các phương pháp khác |
| Layer tắt head | `layer0` và `all` | Người dùng chọn đo cả hai; paper và code không nói |
| Phần bị che | cột token ảnh, cả prefill và decode | Người dùng chọn, theo chữ trong Sec. 1 |
| Dữ liệu đo | DriveLM **val** | Người dùng chọn; paper và code không ghi split |
| Số câu đo | 4,000, seed 2026 | Người dùng chọn; paper không ghi |
| Loại câu đo | câu có đáp án cố định (yes/no và 7 mẫu nhãn), tỉ lệ tự nhiên | Người dùng chọn |
| `S` | tỉ lệ trả lời khớp chính xác (ACC chung) | Đi theo lựa chọn câu có đáp án cố định |
| LayerNorm trước Q/K | có | Code gốc dòng 261; Eq. 4 không ghi |
| L2 từng head | có | Code gốc dòng 104; paper không có |
| Token câu hỏi | mọi token sau `</img>` cuối, trước `<\|im_end\|>` | Code gốc dòng 158–186 |
| Sinh câu trả lời | greedy, tối đa 512 token | Giao thức chung của nhóm |

Luật chọn câu có đáp án cố định là `drivevqa_eval.build_key.assign_acc_types`, áp dụng trên toàn bộ val.

## 3. Khác với paper / code gốc
- **Số token:** code gốc giữ `ceil(M × tỉ lệ)`, sẽ cho 154 / 77. Ở đây giữ đúng 153 / 76.
- **Dữ liệu đo:** paper đo trên MME, POPE, RealWorldQA. Ở đây đo trên val của DriveLM, không dùng đáp án test.
- **Kiểu số:** chấm điểm ở FP32. Model ở đây chạy FP16, tích `Q·K` có thể vượt 65504; khi đó `nan_to_num` của code gốc
  sẽ đổi điểm thành 0. Code gốc mặc định bfloat16 (`scripts/infer.py:39`) nên không gặp giới hạn này. Công thức không đổi.
- **Ký tự xuống dòng trước câu hỏi:** prompt InternVL có `\n` giữa `</img>` cuối và câu hỏi, nên theo đúng luật của code gốc
  nó cũng được tính vào trung bình câu hỏi. Prompt Qwen không có ký tự này.
- **Phần bị che:** Hình 2 (trái) tô các **hàng** vùng ảnh; chữ trong Sec. 1 nói head không truy cập được token ảnh, tức
  che **cột**. Ở đây che cột.
- **`S` tuyệt đối hay tỉ lệ:** Hình 2 vẽ `S_i / S_base`, Eq. 3 dùng hiệu. Với một dataset, hai cách cho cùng `w`.
- **Nhiều ảnh:** paper không nói; code gốc chọn top-K chung cho mọi ảnh, ở đây cũng vậy.

**Điểm cần lưu ý khi đọc kết quả**
- Tắt một head có thể chỉ làm ACC đổi rất ít. Cell 5 in số câu đổi từ đúng sang sai và ngược lại, cùng
  `split-half correlation`: tương quan mức giảm giữa hai nửa ngẫu nhiên của dữ liệu đo, trung bình 200 lần chia. Gần 1 là
  thứ hạng head lặp lại được, gần 0 là chủ yếu nhiễu. Chỉ số này là **kiểm tra thêm của nhóm**, không có trong paper.
- Trọng số không phản ánh câu trả lời tự do, vì chúng không nằm trong dữ liệu đo.
- Báo cáo cả hai phiên bản; không chọn phiên bản tốt hơn dựa trên điểm test.

## 4. Kiểm chứng (`tests/test_driving_pruners_hawk.py`)

| Kiểm tra | Test |
|---|---|
| Điểm token và tập top-K bằng hàm gốc chép nguyên văn (Q/K ở FP32, BF16, FP16) | `test_scores_match_official_function` |
| Tràn số FP16 không làm mất token điểm cao nhất | `test_fp16_overflow_does_not_zero_the_best_token` |
| Q/K đúng bằng Q/K của layer 0 trước RoPE, đúng thứ tự head | `test_layer0_query_key_are_the_native_projections_without_rope` |
| Tắt head bằng attention viết lại từ đầu, chỉ bỏ cột ảnh của một head | `test_ablation_hides_visual_columns_of_one_head` |
| Sinh từng bước dưới ablation bằng tính lại từ đầu; đúng layer; khôi phục model sau khi xong | `test_ablation_scope_cached_decode_and_restore` |
| Eq. 3 | `test_eq3_weights_and_split_half`, `test_build_weights_from_prediction_files` |
| Figure: tỉ lệ và khoảng tin cậy khớp cách tính trực tiếp từ từng câu | `test_figure_cell_draws_ratio_and_interval` |
| Chỉ lấy câu có đáp án cố định, lặp lại được theo seed | `test_closed_rows_keep_only_closed_answers` |
| Cả pipeline: đo, ghi trọng số, cắt đúng 153 / 76 token như tính tham chiếu độc lập | `test_pipeline_weights_then_benchmark` |

Các test chạy trên model cần `transformers==4.46.3`.

## 5. Setup và chạy trên Kaggle

Hai notebook, chạy theo thứ tự. Cả hai cần Internet, T4 x2 và model merge hoặc `ADAPTER_REPO`.

### 5.1 `kaggle_internvl_hawk_head_ablation.ipynb`: đo ảnh hưởng từng head
**Input:** projected cache bản **all-split** (bắt buộc, vì đo trên val).
1. **Smoke.** Giữ `SMOKE = True`, điền input ở Cell 2, chạy hết. Mỗi lượt chỉ 32 câu, trọng số **không có ý nghĩa**; notebook
   benchmark từ chối dùng chúng trên bản test đủ. Cell 5 in số giây mỗi câu và ước tính cho bản đủ.
2. **Chạy đủ.** `SMOKE = False`, Save & Run All. Nếu ước tính vượt 12 giờ, chia hai version: `SCOPES = ['layer0']` trước, rồi
   `SCOPES = ['all']` ở version sau với `PREVIOUS_OUTPUT = '/kaggle/input/<notebook>/internvl_hawk_head_ablation_outputs/full'`.
3. **Xem Cell 5 và Cell 6** trước khi sang notebook benchmark.

**Figure (Cell 6)**, mỗi phiên bản một hàng, giống Hình 2 (phải) của paper:
- Trái: ACC khi tắt head chia cho ACC gốc. Dưới 1 là tắt head làm điểm giảm. Vạch dọc là khoảng tin cậy 95%
  (xấp xỉ chuẩn, so từng câu giữa hai lượt chạy); chấm rỗng là khoảng đó còn chứa 1, tức chưa phân biệt được với nhiễu. Khoảng
  tin cậy là phần nhóm thêm. Có 16 head nên một vài chấm đặc vẫn có thể là ngẫu nhiên. Trục dọc hai hàng khác nhau.
- Phải: trọng số Eq. 3; nét đứt là mức chia đều 1/16.
- Cell này chỉ đọc `weights/*.json`, nên sửa hình rồi chạy lại không ảnh hưởng các lượt đo.

Kết quả ở `internvl_hawk_head_ablation_outputs/full/`: `weights/<scope>.json`, `figures/head_effect.png` và `.pdf`.

### 5.2 `kaggle_internvl_hawk_benchmark.ipynb`: benchmark trên test
**Input:** output của notebook trên, và projected cache (bản test hoặc all-split).
1. `WEIGHTS_INPUT` = thư mục `.../internvl_hawk_head_ablation_outputs/full/weights`.
2. Smoke với `LIMIT = 200`, rồi `LIMIT = None`.
3. Bốn config: `hawk_layer0_t0153`, `hawk_all_t0153`, `hawk_layer0_t0076`, `hawk_all_t0076`. Nếu không đủ thời gian, giảm `SCOPES`
   hoặc `TOTAL_TOKENS` rồi chạy phần còn lại ở version sau với `PREVIOUS_OUTPUT`.

Kết quả ở `internvl_hawk_benchmark_outputs/full/`.

| Lỗi | Nguyên nhân / cách xử lý |
|---|---|
| `need the LoRA all-split projected cache` | Đang gắn cache chỉ có test; dùng `internvl-cache-connector` |
| `every head has the same ACC, Eq. 3 is 0/0` | Tắt head nào điểm cũng như nhau; không suy ra được trọng số cho phiên bản đó |
| `the head weights were measured on a different model` | Trọng số đo trên model khác; đo lại |
| `head weights of a smoke run cannot be used` | `WEIGHTS_INPUT` đang trỏ tới thư mục `smoke`; dùng `full` |
| `SAMPLES … exceeds …` | Val không đủ số câu có đáp án cố định; giảm `SAMPLES` |
