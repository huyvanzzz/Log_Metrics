# Lấy mẫu DriveLM để đo latency

Chạy từ thư mục gốc repo với Python 3.10+, NumPy, SciPy >= 1.9 và Transformers.
Dùng tokenizer của backbone đo latency. Có thể truyền thư mục tokenizer local hoặc
model ID trên Hugging Face kèm `--revision`. Không cần GPU hay checkpoint router.

## Chạy bằng PowerShell

Thay đường dẫn trong hai biến đầu. Lệnh đầu chỉ cần tokenizer, có thể bỏ qua
khi đã có NLL. Mỗi lần chạy cần thư mục đầu ra mới hoặc trống.

```powershell
$tokenizer = 'C:\models\benchmark-tokenizer'
$nll = 'C:\datasets\official-test\router_nll.json'

.venv\Scripts\python.exe -m drivelm_analysis.latency_sampling --tokenizer $tokenizer --output data/latency_features

.venv\Scripts\python.exe -m drivelm_analysis.latency_sampling --tokenizer $tokenizer --nll $nll --output data/latency_2000
```

Khi thiếu `--nll`, chương trình chỉ ghi `features.csv` và `config.json`.
Lần chạy đầy đủ tự tính lại đặc trưng. Mặc định dùng `data/multi_frame/multi_frame_test.json`
và ánh xạ bộ sáu ảnh sang scene trong `data/QA_dataset_nus/v1_0_train_nus.json`.
Hai đường dẫn có thể thay bằng `--test` và `--scenes`. Độ dài Q và A được tính
trên văn bản gốc, không thêm special token và không cắt ngắn.

## Tái lập lần chạy InternVL2_5-2B

Lần chạy official dùng SentencePiece 0.2.3 và tokenizer native từ
`OpenGVLab/InternVL2_5-2B`. Thư mục local chứa `tokenizer.model`, `tokenizer_config.json`,
`added_tokens.json`, `special_tokens_map.json` và `tokenization_internlm2.py`.
Đối chiếu SHA-256 với manifest generation trong repo. Cờ `--internvl-tokenizer`
kiểm tra mã tokenizer theo hash cố định trước khi nạp. Với thư mục local,
`--revision` ghi nhận phiên bản trong manifest. Chọn thư mục trống để chạy lại.

```powershell
.venv/Scripts/python.exe -m drivelm_analysis.latency_sampling --tokenizer .cache/internvl-tokenizer-573169ee --internvl-tokenizer --revision 573169ee54df216786bb9a189e9a32a060a008cf --nll docs/router-result/data-router-generation/router-generation-official-test/router_nll.json --output data/latency_2000_repeat
```

Với file này, tại τ = 1 mean K lớn nhất là 241,4005. Khi báo cáo kết quả
ở mục tiêu 256, ghi rõ mean K thực tế của full test và subset.

## Đầu vào NLL

Dùng bản official test **16.817 QA** do notebook generation NLL xuất.
Không dùng file NLL train. Mỗi QA cần các số hữu hạn `nll_ref` và
`nll_8`, `nll_16`, `nll_32`, `nll_64`, `nll_128`, `nll_256`, `nll_512`.

- Ưu tiên `router_nll.json` dạng mảng [QA, camera_paths] theo thứ tự test gốc.
  Chương trình so khớp Q, A, question_type và đường dẫn ảnh theo từng dòng.
- `router_nll.jsonl` dùng trường `id` từ `test-0` đến `test-16816`.
  Có thể đảo thứ tự. Định dạng này chỉ xác minh được ID, cần dùng đúng phiên bản test.

## Quy trình và điều kiện xuất

1. [Oracle theo ngưỡng](../docs/router_tau_global_allocation.md) chọn K nhỏ nhất
   thỏa ΔNLL ≤ −ln(τ), dùng 512 khi không mức nào đạt. Tìm τ gần nhất cho mỗi
   mean K 64, 76, 163, 256 trên toàn bộ test rồi giữ nguyên trên mọi subset.
   Nếu không đạt đúng target, xem mean thực tế trong `thresholds.json`.
   Các sai lệch được tính so với mean thực tế này. Không dùng dự đoán của router.
2. Mặc định `--size 2000`. Chia quota theo phần dư lớn nhất thành 855 Perception,
   657 Prediction, 466 Planning và 22 Behavior. Làm tròn ngẫu nhiên có kiểm soát
   theo frame trong mỗi loại rồi lấy mẫu không hoàn lại.
3. Tạo `--candidates 1000` từ `--seed 42`, xếp theo tổng bình phương phần vượt
   ngưỡng đã chuẩn hóa, sau đó theo trung bình bình phương sai lệch chuẩn hóa.
   Dừng khi có nghiệm đạt trong `--top 20`. Mỗi ứng viên được thử tối đa
   `--swaps 10000` lượt đổi một hoặc hai QA cùng loại trong hoặc giữa các frame.
   Quota từng ô frame × type dùng để khởi tạo. Khi tối ưu vẫn giữ quota loại,
   độ phủ và giới hạn TVD theo frame.
4. Nếu chưa đạt, SciPy MILP tìm nghiệm khả thi với cùng các ràng buộc cuối
   (`--time-limit 120` giây cho solver). Hết thời gian chưa có nghiệm khác với
   chứng minh vô nghiệm. Xem `closest_errors.json` nếu có ứng viên heuristic.
5. Đọc lại dữ liệu, các ngưỡng và chỉ số QA, tính lại token và K. Chỉ ghi
   `selected_test.json` và `selected_manifest.json` khi cả 23 kiểm tra đạt.

| Nhóm | Điều kiện |
|---|---|
| Cấu trúc | Đúng kích thước và 4 quota, 189 frame, 35 scene, không trùng ID |
| Frame | TVD ≤ 0,05 |
| Token | Sai lệch mean Q, A ≤ 2% mỗi loại, KS ≤ 0,05 mỗi loại, sai lệch P95 A ≤ 5% theo nearest-rank |
| K | Sai lệch mean từng mức ≤ 1%, trung bình 4 sai lệch tuyệt đối tương đối ≤ 0,5% |
| Histogram K | TVD từng mức ≤ 0,03 |

## Dùng kết quả

- `selected_test.json` giữ cấu trúc và thứ tự tương đối của test. Nếu dùng cache test,
  lấy chỉ số gốc zero-based từ `selected_manifest.json` → `indices` để tra cache.
- Dùng cùng manifest cho mọi phương pháp. Lưu manifest cùng kết quả đo để truy
  nguyên seed, input SHA-256, tham số và các ngưỡng. MILP có thể trả nghiệm khác
  nhau giữa các phiên bản solver.
- `validation.json` ghi từng kiểm tra và thống kê gốc/subset. Các mảng mean K
  và histogram theo thứ tự 64, 76, 163, 256. Cột histogram theo K tăng dần,
  độ dài theo Q rồi A. `candidate_scores.csv` ghi sai lệch trước hoán đổi.
- Nếu thiếu NLL, thiếu quota hoặc kiểm tra thất bại, không dùng file trung gian
  làm manifest benchmark. Đánh giá accuracy trên full test để tránh ảnh hưởng
  của việc chọn mẫu theo NLL.

