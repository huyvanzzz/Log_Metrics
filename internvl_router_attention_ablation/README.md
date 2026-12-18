# Ablation router với attention layer 17

Hai notebook trong thư mục notebooks nhúng mã của package này. Chạy `python internvl_router_attention_ablation/build.py` để tạo lại cả hai dựa trên phần cài đặt đã ghim của notebook bốn router. Không cần push nhánh hiện tại lên GitHub để chạy trên Kaggle.

## Huấn luyện

Chạy [notebook train](../notebooks/kaggle_layer17_attention_ablation_train.ipynb) với Internet, T4 ×2, [attention train](https://www.kaggle.com/datasets/cinminhcit/internvl-router-attention-34000), [cache all-splits](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector) và dataset Generation NLL có router_nll.json, export.json, manifest.json. Giữ nguyên tên file. Để trống đường dẫn nếu chỉ có một bộ phù hợp.

| ID | Đầu vào để dự đoán đường cong suy giảm |
|---|---|
| E0 | Câu hỏi |
| E0.2 | CurveRouter gốc với câu hỏi và ảnh |
| E1 | 29 thống kê attention |
| E2 | CLS câu hỏi ghép với vector attention 64 chiều |
| E3 | CLS ảnh và câu hỏi ghép với vector attention 64 chiều |

Dữ liệu Generation có cùng thứ tự QA với lần chạy bốn router. `reference.py` lưu split lấy từ chỉ số val và test của lần chạy đó. Train gồm các hàng còn lại. Không dùng GT NLL để huấn luyện. Bộ đọc kiểm tra checksum, mã frame, độ dài prompt và sự tách biệt frame giữa các split.

Chia attention cho tổng trên 1.536 visual token. Entropy toàn ảnh chia cho log(1536). Entropy từng camera tính sau khi chuẩn hóa nội bộ và chia cho log(256), bằng 0 nếu mass bằng 0. Gini dùng thang từ 0 đến 1 − 1/1536. Coverage là tổng K điểm đầu sau khi sắp giảm dần. Gap là hiệu giữa hạng K và K+1. Chuẩn hóa từng đặc trưng bằng trung bình và độ lệch chuẩn chỉ trên train. Thứ tự đặc trưng và hệ số nằm trong scaler.json.

Huấn luyện bằng Soft BCE trên bảy giá trị suy giảm từ Generation NLL. Dùng 10 epoch, batch 64, seed 42, chọn checkpoint có validation MSE thấp nhất rồi đến validation Soft BCE nếu bằng nhau. R² là trung bình của bảy R². CVaR95 là trung bình mức suy giảm trong nhóm 5% cao nhất. Dùng 40 λ của notebook bốn router cho Pareto, cùng đường Fixed K và Oracle. FLOPs tính riêng từng kiến trúc và LLM prefill, bỏ qua chi phí tạo attention, trích thống kê, ViT, connector và decode. Đây là thí nghiệm dùng teacher attention có sẵn. Chưa thể dùng các số này để kết luận về tốc độ end-to-end.

## Official test

Chạy [notebook test](../notebooks/kaggle_layer17_attention_ablation_test.ipynb) với attention_train.zip từ phiên train cuối, cache và [attention test](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl). Mỗi biến thể dùng dự đoán không nhãn của 16.817 QA để hiệu chỉnh λ theo chi phí prefill, mục tiêu Mean K = 64. Mọi cấu hình dùng chung ranking layer 17 sau khi chọn K.

Nếu cần chia phiên, đặt `VARIANTS` thành một tuple con, ví dụ `('E0', 'E0.2')`. Gắn output đã lưu của phiên trước và trỏ `RESUME_ROOT` tới thư mục attention_train hoặc attention_test chứa version.json. Chọn lại đủ năm cấu hình ở phiên cuối để tổng hợp. Khi tiếp tục test dùng thư mục output đầy đủ có các batch, vì ZIP gọn chỉ phục vụ tải kết quả. Khi tiếp tục train chỉ sử dụng checkpoint do bạn tạo.

## Kiểm thử

Chạy pytest cho test_ablation.py với torch và các module InternVL đã ghim trong notebook trên PYTHONPATH. Kiểm tra đặc trưng, đối chiếu E0.2 với CurveRouter gốc, chạy thử năm mô hình, nạp best checkpoint và kiểm tra journal với generation mô phỏng.
