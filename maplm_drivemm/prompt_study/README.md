# MAPLM v1.5 · DriveMM FP16 · P1

Chạy từ gốc repo trên nhánh `maplm-drivemm`. Dùng chung hàm `infer` của
baseline với ảnh gốc, giữ 100% patch, batch 4 theo frame, greedy, tối đa 48
token mới. Mỗi câu là một lượt độc lập. Job chạy một lần trên 1.500 frame
test × 4 câu (SCN, QLT, LAN, INT). Runner cũ vẫn có prompt riêng của job 2280.

### Điều kiện cố định

Ảnh và marker được xếp theo [Hình S4](https://arxiv.org/html/2412.07689v1/maplm1.png)
với thứ tự BEV, trước, sau trái, sau phải. Câu mô tả trong hình gọi góc cuối
là “camera right view”. File gốc là camera sau phải.
LAN chỉ có câu hỏi sau prefix. Ba nhóm còn lại có một dòng lựa chọn theo thứ tự
annotation, đánh số từ (1). Mỗi job dùng đúng một cấu hình P1.

### Chấm đáp án

LAN so giá trị nguyên với số làn trong options. Nếu câu có nhiều số nguyên khác nhau,
kết quả là `ambiguous`. Số ngoài tập lựa chọn được giữ để đối chiếu và tính sai.
Các câu chữ ưu tiên so toàn bộ nội dung sau khi chuẩn hóa chữ thường, khoảng trắng
và dấu câu cuối. Nếu cần tìm trong câu dài, chỉ chấp nhận một lựa chọn có ranh giới từ.
Mọi câu đều được tính vào mẫu số. Một frame đạt khi đúng cả bốn câu.

Trong thư mục báo cáo, `full/predictions.jsonl` lưu prediction gốc, `prompt` trước
conversation template, `matching_type` và `parsed_answer`. `full/metrics.json`
ghi số lượng và phần trăm theo từng task cho ('exact', 'fallback', 'ambiguous', 'no_match').
`full/scores.csv` chứa điểm bốn task và FRM, QNS, AVG.

### Đóng gói local

```bash
python -m maplm_drivemm.rtx4090_jobs.build --prompt-study .cache/prompt-jobs
```

Chỉ tạo script P1. Dùng thư mục đầu ra riêng để phân biệt với các gói cũ.
Giữ thư mục báo cáo ngoài scratch. Khi thoát hoặc nhận HUP, INT, TERM,
script kiểm tra thư mục tạm riêng của job trước khi dọn. Dự đoán từng batch
đã ghi nằm trong `full/receipts/`. SIGKILL hoặc mất node có thể để lại scratch.
