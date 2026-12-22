# Router data generation · DriveLM α = 0,7

Để đo latency trên official test, xem [lấy mẫu 2.000 QA theo bốn mức mean K](latency_sampling.md).

Đăng file train JSON đã chọn lên cùng repo DriveLM tại
`multi_frame/data-input-data-generation-router.json`. Giữ nguyên cấu trúc
`[QA, camera_paths]` của EM‑VLM4AD. Nếu không đăng Hugging Face, gắn JSON
như Kaggle Input và điền `SUBSET_INPUT` ở cả hai notebook. Với Hugging Face,
đặt `SUBSET_REVISION` thành commit chứa file để hai lượt dùng đúng cùng dữ liệu.

Hai notebook dùng cùng JSON subset. Bật Internet và chọn GPU T4 ×2.
`GPU_COUNT = 'auto'` dùng tối đa hai GPU, còn `GPU_COUNT = 2` yêu cầu phải
thấy đủ hai GPU. Model gốc, tokenizer và LoRA mặc định tự tải từ Hugging Face.

| Notebook | Kaggle Add Input khi JSON subset đã ở Hugging Face |
| --- | --- |
| [1. Visual cache và target](../notebooks/kaggle_router_alpha07_cache_target.ipynb) | Cache all-splits là tùy chọn. Tên hiển thị **internvl_lora_cache**, tác giả **huynguyn12123**. [Link trực tiếp](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector). Nếu thiếu cache phù hợp, để `PROJECTED_CACHE_INPUT` trống. Notebook tải ảnh từ Hugging Face và tạo cache cho 3.673 keyframe. |
| [2. Dữ liệu NLL](../notebooks/kaggle_router_alpha07_nll.ipynb) | Output `target_last_sum24` từ Notebook 1 **và đúng cache mà Notebook 1 đã dùng**. Nếu Notebook 1 tạo cache mới, attach thư mục `projected_cache` do nó xuất. |

Trong Add Input, tìm theo **internvl_lora_cache** và lọc tác giả
**huynguyn12123**. Có thể gắn version 1 từ editor bằng
`kagglehub.dataset_download("huynguyn12123/internvl-cache-connector/versions/1")`
và dùng thư mục trả về làm `PROJECTED_CACHE_INPUT`. Index all-splits đã đối
chiếu phủ đủ 3.673 keyframe train. Trước khi chạy, notebook xác minh model,
index, shape và checksum.

Nếu muốn gắn một artifact chứa cả target và cache mới, giữ hai thư mục con
`target_last_sum24` và `projected_cache` tách riêng để hai manifest không
trùng tên. Hai notebook tự tìm input đã gắn khi các đường dẫn cấu hình để trống.

Notebook 1 lưu FP32 `targets.npy` có shape `[34138, 1536]`, bảng
`samples.jsonl` và manifest. Target là attention từ token hợp lệ cuối cùng
của native prompt, mean heads rồi sum đủ 24 layer, giữ mẫu số softmax trên
tất cả causal key hợp lệ. Cache fallback giữ `projected.npy`, `index.json`
và `manifest.json` trong `projected_cache`. Ảnh gốc tải khi fallback nằm
trong vùng tạm của phiên chạy.

Notebook 2 đọc mỗi chunk cache vào RAM một lần, chạy batch riêng cho full
và từng mức k, giữ vị trí RoPE gốc và tính logits tại các vị trí dự đoán
token GT. Chạy parity với full logits và single-sample trước khi đo. Kết quả
`router_nll.jsonl` có đúng các cột `id`, `nll_ref`, `nll_8`, `nll_16`,
`nll_32`, `nll_64`, `nll_128`, `nll_256`, `nll_512`. ID nối về bảng
`samples.jsonl` của Notebook 1.

Khi có T4 ×2, mỗi GPU chạy một process và nhận một shard cân bằng theo số
QA, giữ toàn bộ câu hỏi của mỗi keyframe trên cùng GPU. Nếu phải tạo cache,
hai worker cũng chia nhau keyframe để chiếu ảnh vào cache dùng chung. Target
và NLL được ghép về thứ tự QA gốc. `TARGET_BATCH` và `BATCH_SIZES` là số
mẫu **trên mỗi GPU**. Thanh tiến độ hiển thị QA từng GPU và ETA tổng.
Giữ nguyên số GPU, batch size và thư mục output để resume từ batch target
hoặc chunk NLL đã ghi.

Hai notebook nhúng mã Router thuộc nhánh Nguyệt. Khi chạy, chúng tải code
InternVL làm dependency ở commit `21b0740edef0247b8725f5209791ebaddb87bdee`
của nhánh benchmark. Không cần đẩy mã Router lên GitHub để import notebook.
Sau khi sửa mã Router, tạo lại notebook bằng
`python scripts/build_router_kaggle_notebooks.py`.

## Kiểm định Confidence Ratio trên validation

[Notebook validation](../notebooks/kaggle_router_validation_confidence.ipynb)
nhận cache InternVL all-splits qua Add Input, và lấy split validation đã
ghim từ Hugging Face. Chạy đủ **19.784 QA có đáp án** trên 210 keyframe
(`val-10049` có GT rỗng). Notebook đo target và NLL riêng cho validation,
sinh câu trả lời bằng greedy native EOS với cùng checkpoint và giới hạn
generation cho full và các ngưỡng **0,950 / 0,980 / 0,988 / 0,995**.

Thực nghiệm ghi `validation_report.json` với BLEU‑1–4, METEOR, ROUGE‑L,
CIDEr, chi phí token, số fallback, và thay đổi metric so với full. Một
probe 2.048 QA theo task kiểm tra tương quan ở từng mức cố định 64/128/256.
`worse_given_pass_rate` là tỷ lệ QA có metric thấp hơn full trong nhóm
đạt ngưỡng Ratio. SPICE bật bằng `INCLUDE_SPICE` nếu runtime có bộ scorer
và dependency tương ứng.

Dùng `VALIDATION_LIMIT=64`, `PROBE_COUNT=16` và thư mục output riêng để
smoke test. Để tính lại metric từ một lần chạy đã lưu, gắn run đó, đặt
`RUN_GPU_STAGES=False` và trỏ `SAVED_RUN_INPUT` vào thư mục gốc của run.
