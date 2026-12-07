# Chạy MVPruner và V2Drop trên Kaggle

Mở `notebooks/kaggle_internvl_mvpruner_v2drop_benchmark.ipynb`, bật Internet và T4 x2. Cần push mã nguồn lên nhánh `internvl2-5-2b-benchmark` trước khi chạy Cell 1; thay đổi trong workspace chưa được tự động push.

Cell 1 đồng bộ nguồn, giữ Torch/torchvision CUDA của Kaggle, cài các gói inference đã ghim cùng `pycocoevalcap==1.2` và Java; không biên dịch FlashAttention. Không refresh nguồn khi worker còn chạy. Cell 2 điền `ADAPTER_REPO` và `ADAPTER_REVISION` (ưu tiên commit SHA), hoặc `MERGED_MODEL_INPUT` trỏ tới model đã merge. Để trống đường dẫn merged được nếu đã điền repo và revision. Với repo riêng tư, tạo Kaggle Secret `HF_TOKEN`; token không được in ra.

Gắn projected cache đầy đủ dưới dạng thư mục đã giải nén và điền `PROJECTED_CACHE_INPUT`. `BASE_INPUT` và `PREPARED_INPUT` là đầu vào tùy chọn. Chạy Cells 1-8 rồi **Save Version > Save & Run All**. Cell 3 xác thực và chuẩn bị, Cell 4 khởi chạy, Cell 5 hiển thị tqdm, Cells 6-8 hoàn tất, chấm điểm và tải ZIP cùng `summary.json`.

Hai GPU dùng cùng model LoRA đã merge; mỗi phương pháp chạy toàn bộ 16.817 câu hỏi. GPU 0 chạy MVPruner 1536 -> 256 trước layer 0 -> 64 trước layer 15, dùng attention layer 14. GPU 1 chạy V2Drop 1536 -> 384 trước layer 3 -> 128 trước layer 13 -> 32 trước layer 18. Đây là ngân sách điều chỉnh cho benchmark này, không phải tuyên bố tái hiện nguyên trạng cấu hình paper. Không chạy baseline base model, tác vụ bổ sung, hình vẽ hoặc nhận file attention đầu vào.

Forward và KV dùng FP16. MVPruner DRA/CCTS stage 1 dùng FP16; QK attention FP16, softmax nội bộ FP32 rồi cast FP16, trung bình heads/queries FP16. V2Drop L2 dùng FP16; logits head tại token cuối dùng FP32. Sinh greedy, dừng EOS tự nhiên, tối đa 512 token mới. Thời gian online bao gồm chọn token. `BATCH_SIZE=8` cho mỗi GPU có thể chỉnh tay; OOM dừng và không tự giảm batch. Không bảo đảm dung lượng VRAM hoặc thời gian chạy trên T4.

`RUN_MODE='auto'` kiểm tra trạng thái đã lưu và bỏ qua worker khi kết quả hoàn tất. Để chỉ dựng báo cáo, đặt `RUN_MODE='report'`, chạy Cell 1, Cell 2 rồi Cells 3-8; chế độ này không chuẩn bị model/cache hay khởi chạy/chờ GPU. Các bước hoàn tất, chấm điểm và ZIP đọc kết quả đã lưu độc lập với đầu vào model.

Để tiếp tục một lần chạy gián đoạn, lưu và khôi phục **toàn bộ thư mục OUTPUT**, giữ nguyên trạng thái và cấu hình rồi dùng `auto` hoặc `resume`. ZIP kết quả hoàn tất là bản để chia sẻ, không thay thế toàn bộ trạng thái của lần chạy dở. Gián đoạn Cell 5 có thể để worker tiếp tục chạy; không chạy Cell 1 để pull mã nguồn cho tới khi worker kết thúc.

Có thể tái tạo notebook bằng `python scripts/build_internvl_online_pruning_notebook.py`. Notebook sinh ra không chứa output hoặc execution count.
