# Benchmark Top-K trước LLM từ attention export

Dùng `notebooks/kaggle_smolvlm_topk_benchmark.ipynb`. Cấu hình nằm tại
`configs/smolvlm_topk_benchmark.json`, hoặc đặt `EXPERIMENT_CONFIG` trong cell đầu
trỏ tới một file JSON riêng trên Kaggle. Đây là nguồn duy nhất cho K/layer list:

```json
{
  "top_k": 16,
  "layer_indices": [9, 10, 11, 15, 16, 17, 21, 22, 23, 27]
}
```

Đổi `top_k` thành 32 hoặc số nguyên 1–384 cho run mới. Layer là zero-based index
0–29, không trùng; thứ tự trong JSON được giữ nguyên. Không phải vị trí prune:
score của layer đó dùng chọn token, còn gather luôn diễn ra trước block 0.

Mặc định một lượt: GPU 0 chạy 9,10,11,15,16; GPU 1 chạy 17,21,22,23,27.
Mỗi GPU chạy tuần tự configs của mình, mỗi config chạy đủ 16.817 mẫu test.
Không thêm baseline unpruned. Giữ FP32/no TF32, batch 64/GPU, greedy và tối đa
512 token mới. Không có training hoặc xuất attention mới.

Cell đầu pull fast-forward trước import rồi đọc JSON và in settings/lịch GPU.
Nếu sửa JSON trong repo local, cần tự publish lên GitHub trước khi Kaggle pull;
hoặc dùng file JSON riêng ngoài source checkout qua `EXPERIMENT_CONFIG`.
Không pull khi workers còn chạy. Không tự reset tracked edits.

Output mặc định là `OUTPUT_ROOT/top16` hoặc `OUTPUT_ROOT/top32`, theo K đã đọc.
Đổi K/layer list trong output đang có sẽ bị từ chối trước generation/scoring.
Muốn chạy layer list khác với cùng K, chọn `OUTPUT_ROOT` mới. Không sửa run cũ.
Resume dùng cùng settings và toàn bộ output, gồm selection và batch journals.
Workers đọc settings đã lưu trong run, không đọc lại JSON ngoài giữa chừng.

Dùng lại full-test base attention export `[16817,30,384]` đúng identity hiện tại.
Không cần xuất lại attention, train lại hoặc đổi vision cache. Top-K stable,
ties ưu tiên visual index nhỏ, rồi gather theo source order. K=384 là all-keep.

Summary ghi đúng K/layer; không có baseline thì `baseline_available=false`
và không tính delta. ZIP giữ kết quả hoàn chỉnh/provenance, không chứa weights,
vision cache, attention nguồn hoặc các batch journals chưa finalize.

Các caller legacy và combined vẫn dùng defaults Top-32/lịch riêng. Không migration
artifacts cũ. CPU fixtures không xác minh VRAM, thời gian hoặc chất lượng trên
Kaggle; lỗi OOM không tự giảm batch hay đổi precision.
