# PruneSID-Dyn trên InternVL2.5-2B (LoRA)

Paper: "Prune Redundancy, Preserve Essence" (ICLR 2026, [arXiv 2603.09480](https://arxiv.org/abs/2603.09480)).
Code tác giả: [ZhengyaoFang/PruneSID](https://github.com/ZhengyaoFang/PruneSID), commit `4ef17d9`, bản Qwen2-VL
(`prunesid/prunesid_qwen/modeling_qwen2_vl.py`).

**Người dùng chọn (2026-12-31): làm theo nhánh 8B của nhóm** (`origin/drivelmm-o1`, commit `98b7769`,
`drivelmm_o1_select/prunesid.py`), để kết quả 2B và 8B cùng một cách cài. Nhánh đó viết theo bản Qwen2-VL của tác giả,
trừ các điểm ở mục 3.

## 1. Thuật toán

Đầu vào là đặc trưng **sau projector** của một frame, lấy từ projected cache: 6 camera × 256 = 1536 token. Không dùng câu
hỏi, nên mỗi frame chỉ chọn token một lần. Code: `internvl_driving_pruners/prunesid.py`.

| Bước | Công thức | Hàm |
|---|---|---|
| 1. Độ giống nhau của frame | ρ = trung bình cosine của mọi cặp token i < j (Eq. 4) | `similarity_mean` |
| 2. Số token của frame | N = round(s · (1 − ρ)); s được dò để trung bình **theo câu hỏi** gần 153 (76) nhất (Sec. 3.4, Eq. 7) | `dynamic_budgets` |
| 3. Chia nhóm (PSCA) | V = \|`pca_lowrank`(sigmoid(X)ᵀ, q = max(N // 4, 4))\|; token vào cột có giá trị lớn nhất | `components`, `select_frame` |
| 4. Lọc trùng (NMS) | Trong từng nhóm, xét từ V cao xuống; loại token có cosine với token đã giữ > max(18·N/1536, 1) · ρ | `suppress` |
| 5. Chia suất | Mỗi nhóm 1 token + phần tỉ lệ với số token sống sót, tối đa 5·ceil(N/64); giới hạn được nới khi chưa đủ N | `quotas` |
| 6. Lấy token | Theo thứ tự ở bước 4; khi thiếu thì lấy bù token đã bị loại, V cao trước | `select_frame` |
| 7. Cắt | Bỏ các token còn lại **trước layer 0**; token giữ lại theo thứ tự ảnh, giữ vị trí RoPE gốc | `make_plan`, `engine.py` |

Token được chọn trên CPU khi chuẩn bị run (Cell 3) và lưu ở `configs/<tên>/selection.json`. File này được khóa bằng
sha256: chạy tiếp hay đổi version đều dùng lại đúng tập token cũ, không tính lại.

## 2. Tham số và nguồn

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Số token trung bình | 153 và 76 | Mức chung của nhóm (cắt khoảng 90% và 95%) |
| Trung bình tính theo | câu hỏi của toàn bộ test | Nhánh 8B; paper chỉ nói khớp số token trung bình trên mỗi benchmark |
| Số nhóm | max(N // 4, 4) | Code tác giả dòng 51; paper N/4 |
| λ | max(18·N/T, 1), T = 1536 | Code tác giả dòng 67; paper N/32 |
| Tối thiểu 1, tối đa 5·ceil(N/64) mỗi nhóm | có | Code tác giả dòng 85–93; paper không có |
| Lấy bù token đã bị loại | có | Code tác giả; paper không nói |
| 6 camera | gộp thành một tập 1536 token | Nhánh 8B; paper và code không có trường hợp nhiều camera |
| Seed PCA | 0, đặt lại trước mỗi frame | Nhánh 8B |
| Sinh câu trả lời | greedy, tối đa 512 token | Giao thức chung của nhóm |

## 3. Khác với paper và code tác giả

| Điểm | Paper | Code tác giả (Qwen2-VL) | Ở đây (= nhánh 8B) |
|---|---|---|---|
| ρ | Trung bình các cặp | Trung bình cả ma trận gồm nửa bằng 0, còn khoảng một nửa | Paper |
| λ | N/32 | max(18·N/T, 1) | Code |
| Trừ trung bình | Theo các token (Eq. 1) | Theo từng token (`pca_lowrank` tự trừ) | Code |
| Số token mỗi ảnh | Có bản cố định và bản Dyn | Chỉ có bản cố định | Chỉ Dyn |
| Thứ tự token | Ghép theo nhóm | Theo vị trí ảnh khi N > 150, còn lại theo nhóm | Luôn theo vị trí ảnh |

**Lưu ý khi đọc kết quả**
- Ngưỡng lọc kết hợp λ của code với ρ của paper, nên không trùng hẳn ngưỡng của bên nào.
- Hệ số s được dò trên ảnh và số câu hỏi của tập test. Nó không dùng đáp án, nhưng cần biết cả tập trước khi chạy.
- 153 / 76 là **trung bình**; từng frame nhiều hoặc ít hơn. Các phương pháp như Sum24 hay HAWK giữ đúng 153 / 76 mỗi câu.
- `selection_seconds` trong bảng kết quả **không** gồm thời gian chọn token, vì bước đó chạy trước trên CPU. Thời gian này
  nằm ở `stats.seconds` trong `selection.json`. Không dùng các số này để so tốc độ với phương pháp khác.

## 4. Kiểm chứng (`tests/test_driving_pruners_prunesid.py`)

| Kiểm tra | Test |
|---|---|
| Tập token trùng với các bước của code tác giả (đổi ρ, seed, thứ tự như mục 3) ở N = 60, 76, 153, 166 | `test_choice_matches_the_official_steps` |
| ρ đúng bằng trung bình tính từng cặp | `test_similarity_is_the_mean_cosine_over_the_pairs` |
| Số token trung bình theo câu hỏi; ảnh đa dạng hơn được nhiều hơn | `test_budgets_average_over_the_questions` |
| NMS và chia suất tính tay | `test_suppress_and_quotas_by_hand` |
| Lặp lại được, không đổi seed chung | `test_choice_is_repeatable_and_leaves_the_global_seed` |
| Lưu một lần mỗi frame, chạy tiếp không tính lại, smoke dùng cùng tập token | `test_prepare_stores_one_choice_per_frame_and_reuses_it` |
| Cả pipeline; batch có số token khác nhau cho cùng câu trả lời như chạy từng câu | `test_benchmark_end_to_end` |

Test cuối cần `transformers==4.46.3`. Chưa chạy trên GPU với dữ liệu thật.

## 5. Setup và chạy trên Kaggle

Notebook: `notebooks/kaggle_internvl_prunesid_benchmark.ipynb`. Cần Internet và T4 x2.

**Input:** projected cache (bản test hoặc all-split), và model merge hoặc `ADAPTER_REPO`. Không cần train, không cần
trọng số head, không cần attention export.

1. **Smoke.** Điền input ở Cell 2, giữ `LIMIT = 200`, chạy hết. Cell 3 in số token ít nhất / trung bình / nhiều nhất, ρ
   trung bình và số token từng camera. Các số này tính trên **toàn bộ test**, nên bản đủ sẽ in giống hệt.
2. **Chạy đủ.** `LIMIT = None`, Save Version → Save & Run All. Hai config `prunesid_dyn_t0153` và `prunesid_dyn_t0076`, mỗi GPU một.
3. **Nếu không đủ thời gian.** Đặt `TOTAL_TOKENS = [153]` trước, rồi `[76]` ở version sau với
   `PREVIOUS_OUTPUT = '/kaggle/input/<notebook>/internvl_prunesid_benchmark_outputs/full'`.

Cell 5 kiểm tra mỗi câu giữ đúng tập token đã chọn cho frame rồi mới chấm. Kết quả ở
`internvl_prunesid_benchmark_outputs/full/`: `reports/summary.csv`, `configs/<tên>/selection.json` và file ZIP.

| Lỗi | Nguyên nhân / cách xử lý |
|---|---|
| `selection.json is missing or changed` | File token bị sửa hoặc thiếu khi chép output; dùng OUTPUT mới |
| `already exists with different settings` | Đổi `SEED` trên OUTPUT cũ; dùng OUTPUT mới |
| `budgets … are outside 1..1536` | ρ của các frame quá lệch nhau so với mức giữ; kiểm tra lại projected cache |
