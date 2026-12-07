# Sweep layer/Top-K InternVL sau LoRA

Notebook mới: `notebooks/kaggle_internvl_layer_topk_sweep.ipynb`.
Nguồn phải được push lên nhánh `internvl2-5-2b-benchmark` trước khi chạy Kaggle Cell 1.
Các thay đổi local này chưa được push và chưa chạy GPU Kaggle.

Bật Internet và T4 x2. Gắn thư mục projected cache tương thích và attention export
**prompt cuối**, đủ 24 layer; không dùng attention của generated token. Điền
`ATTENTION_INPUT` và `PROJECTED_CACHE_INPUT` ở Cell 2. `MERGED_MODEL_INPUT` là tùy
chọn: có thể tái tạo model merged từ provenance base/adapter của export. Private
repository dùng Kaggle Secret `HF_TOKEN`; notebook không in token.

Chọn Run All sau khi điền đường dẫn. GPU 0 chạy layer 16 lần lượt K=32,128,256;
GPU 1 chạy layer 17 cùng thứ tự. Layer là chỉ số zero-based. Mỗi cấu hình chạy đủ
16.817 câu hỏi test, không có BASE, không chia test giữa các cấu hình. Attention
chọn global Top-K từng mẫu; giữ thứ tự token nguồn và prune trước decoder block 0.
Model FP16, greedy, dừng EOS tự nhiên, tối đa 512 token mới, mặc định batch 8 mỗi
GPU. OOM dừng, không tự giảm batch. Thay layer/K/batch cần OUTPUT mới.

Cell 1 đồng bộ source có guard worker; Cell 3 chuẩn bị và kiểm tra provenance,
mapping, selection. Cell 4 launch; Cell 5 theo dõi worker. Ngắt Cell 5 không dừng
worker: chạy lại cell để kết nối. Giữ toàn bộ OUTPUT để resume batch còn thiếu.
Hai worker đều phải qua preflight trước full generation.

Chỉ khi mọi cấu hình hoàn tất và worker đã thoát mới finalize và chấm corpus:
BLEU-1/2/3/4, METEOR, ROUGE-L, CIDEr. Thiếu dependency/tài nguyên scorer sẽ báo lỗi,
không thay bằng metric gần đúng. Summary CSV/JSON có sáu dòng cùng thời gian production,
throughput, độ dài, lý do dừng và peak VRAM. Thời gian tạo attention và chuẩn bị
selection offline bị loại khỏi production. Không cộng thời gian hai GPU thành wall
time; run qua nhiều lần resume không được coi là benchmark liên tục.

Cell 8 tạo ZIP_STORED chỉ gồm run/mapping, selections, predictions, metrics,
receipts timing, summary và provenance. Không đưa model, projected cache,
attention tensor hay batch journals vào ZIP. ZIP là kết quả hoàn tất, không phải
bản backup để resume dở. Có thể giải nén sang thư mục khác rồi chạy Cells 1,2
(`RUN_MODE='report'`, `OUTPUT` trỏ vào thư mục đó),6,7,8; không cần GPU hay payload
model/cache/attention. Checksums bảo vệ prediction, metric và timing đã lưu.

Tái tạo notebook: `python -m scripts.build_internvl_topk_sweep_notebook`.
