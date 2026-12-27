# MVPruner cho DriveMM FP16 trên MAPLM

Chạy từ thư mục gốc repo với [môi trường DriveMM của baseline](../README.md#setup),
CUDA và Transformers 4.46.3. Hai preset dùng chung prompt P1 và evaluator với
job 2332. Thứ tự ảnh và số patch trong mỗi mảng là BEV, trước, sau trái, sau phải.
Cache đã tạo theo thứ tự dataset được đổi thứ tự khi đọc. Ảnh gốc được encode
một lần cho mỗi frame. Mỗi câu có lựa chọn patch riêng.

Với LAN, MVPruner chỉ dùng câu hỏi gốc sau prefix. Ba task còn lại có danh sách
lựa chọn được đánh số. Cả hai bước pruning dùng các token từ đầu câu hỏi đến
hết nội dung user, bao gồm lựa chọn nếu có. Dùng thư mục output mới để tách
kết quả P1 khỏi job 2295. Chỉ resume trong cùng cấu hình.

## Chạy thử 8 frame, 32 câu cho mỗi cấu hình

```bash
python -m maplm_drivemm.mvpruner --config mvpruner_90 --split test --limit 8 --batch-size 4 --output runs/mvpruner-smoke
python -m maplm_drivemm.mvpruner --config mvpruner_95 --split test --limit 8 --batch-size 4 --output runs/mvpruner-smoke
```

Để chạy đủ 1.500 frame, bỏ `--limit 8` và đổi sang `--output runs/mvpruner-full`.
Thêm `--model-dir` để dùng lại checkpoint đã tải và `--dataset-dir` để dùng
snapshot chứa `data/test/test.json` cùng các ảnh. Có thể dùng `--feature-cache`
trỏ đến cache bốn ảnh đã chiếu qua projector, trước khi chèn `image_newline`.
Chạy lại cùng lệnh để tiếp tục từ các câu đã ghi nhận.

## Cấu hình và cách kiểm tra

| Tên | Hệ số giữ mỗi bước | Nguồn |
|---|---:|---|
| `mvpruner_90` | 0,169 | Preset DriveMM của tác giả |
| `mvpruner_95` | 0,0916079783 | Suy ra từ (r + r²)/2 = 0,05 |

Tỷ lệ cắt tính trung bình trên 32 layer, áp dụng cho 4 × 729 patch. Mỗi ảnh
nhận ngân sách riêng, làm tròn xuống và giữ tối thiểu một patch. Nếu bốn ảnh
có trọng số bằng nhau ở cả hai bước, số patch tổng lần lượt là 492 → 80 và
264 → 24. Số thực tế thay đổi theo ảnh và câu hỏi.

Trước layer 0, dùng độ đa dạng từng ảnh để chia ngân sách và tích vô hướng
với embedding câu hỏi để chọn patch. Trước layer 16, dùng attention tại layer 15
trung bình trên các head và các token của câu hỏi cùng lựa chọn nếu có.
Giữ vị trí RoPE gốc qua cả hai lần cắt và khi
decode, theo cách của nhánh drivelmm-o1. KV cache có độ dài riêng cho hai nhóm
layer. Các token văn bản và token `image_newline` của bốn ảnh luôn được giữ.

Tham khảo [script DriveMM](https://github.com/CHD-ZhanwenLiu-Group/MVPruner/blob/53ecc443fd7664a92e71ab6213f5611ef1ec5c7d/scripts/inference.py#L33-L36)
và [thuật toán chọn patch](https://github.com/CHD-ZhanwenLiu-Group/MVPruner/blob/53ecc443fd7664a92e71ab6213f5611ef1ec5c7d/transformers/src/transformers/models/llama/modeling_llama_mvpruner.py#L990-L1138).

Trong thư mục con mang tên cấu hình, `predictions.jsonl` ghi `stage1_counts` và
`stage2_counts` theo thứ tự 4 ảnh, cùng prompt, dự đoán gốc và kết quả parse.
`scores.csv` ghi điểm theo cùng evaluator P1. `metrics.json` ghi trung bình từng ảnh và điểm
MAPLM. `resources.json` ghi thời gian và đỉnh bộ nhớ. Để tính tỷ lệ giữ patch
thực tế, cộng cả 8 giá trị trung bình của hai bước rồi chia cho 5.832.

```bash
python -m pytest -q maplm_drivemm/mvpruner
```
