# InternVL2.5-2B: benchmark thời gian Base và Top-K

Implementation nằm trên branch `internvl2-5-2b-benchmark`, worktree
`D:\AD\Visualize-InternVL2_5-2B`. Source SmolVLM được lưu riêng tại
`reference/smolvlm/` để tham khảo; luồng InternVL không phụ thuộc phần này.

## Chạy trên Kaggle

1. Push branch mới lên GitHub, rồi upload notebook
   `notebooks/kaggle_internvl2_5_2b_timing_benchmark.ipynb`.
2. Bật **Internet** và **GPU T4 x2**.
3. Chạy chín code cells theo thứ tự, hoặc Save Version → Save & Run All.
   Cell đầu clone/pull đúng branch mới. Nếu kernel đã import một phiên bản
   Transformers khác, restart kernel sau khi cài dependencies rồi chạy lại.
4. Không cần attach cache SmolVLM. Mặc định notebook tải checkpoint/prepared test
   đã ghim và chỉ 1.134 ảnh test, xây projected cache InternVL một lần.
5. Tải ZIP cache tại cell 5; tải results ZIP và summary tại cells 8–9.

Các đường dẫn tùy chọn ở cell 2:

| Biến | Ý nghĩa |
|---|---|
| `CHECKPOINT=''` | Tải checkpoint gốc đã ghim; path local phải khớp hashes gốc |
| `PREPARED_INPUT=''` | Tải đúng test.jsonl đã ghim; không tải train/val |
| `IMAGE_INPUT=''` | Tải đúng ảnh test thiếu; path local phải chứa đủ ảnh được yêu cầu |
| `PROJECTED_CACHE_INPUT=''` | Xây/dùng lại cache mặc định; path explicit phải là cache hoàn chỉnh đã giải nén |
| `IMAGE_DOWNLOAD_WORKERS=8` | Tám luồng tải ảnh thiếu, dùng chung backoff khi HTTP 429 |
| `RUN_MODE='auto'` | Chạy mới, resume hoặc report theo output hiện có |

Output mặc định: `/kaggle/working/internvl2_5_2b_benchmark_outputs/`.

Batch là **16/GPU cố định**, không điều chỉnh qua biến notebook để đổi phép đo.
OOM/preflight thất bại thì dừng; không tự hạ batch hoặc precision.

## Đang chạy và chạy lại

- Tqdm hiển thị download/hash, chuẩn bị prompts, xây cache, worker preparation,
  generation từng GPU/tổng, scoring và ZIP.
- Download ảnh dùng một thanh tổng, cập nhật theo ảnh thực sự tải xong; ẩn các
  progress bar riêng lẻ. Repo gốc không có archive ảnh, nên mỗi ảnh vẫn là một file
  tải riêng. Không tải thêm ảnh ngoài test và không tải lại ảnh local đã có.
- Generation hiển thị samples/batches đã commit, quota, batch age, elapsed và ETA
  ước tính theo số generation iterations của các batch. Không cập nhật từng token.
- Preflight/stress có thể lâu; preparation bar vẫn hiện stage/heartbeat/elapsed.
- Ngắt cell 7 chỉ ngắt việc chờ. Chạy lại cell này để reconnect.
- Không chạy cell pull khi worker còn sống.
- Giữ **toàn bộ output folder** để resume qua session, gồm batch files, run config,
  inputs, attempts và cache progress. Results ZIP là export hoàn chỉnh, không phải
  toàn bộ partial-resume state. Cung cấp lại paths artifacts/cache sau khi chuyển session.
- `RUN_MODE='report'`: chạy cells 1,2,8,9. Không cần model/cache payload/GPU;
  cần mapping, run config và committed batches trong output. ZIP kết quả hoàn chỉnh
  cũng chứa predictions/metrics/summary để đọc trực tiếp.

## Hai cấu hình giống nhau ở đâu

Model là `OpenGVLab/InternVL2_5-2B`, revision
`573169ee54df216786bb9a189e9a32a060a008cf`. Dùng 16.817 câu test prepared revision
`d2a6914f681dbb9148c4ac11e6fa92452010506e`.

Sáu camera theo thứ tự Front, Front-Left, Front-Right, Back, Back-Left, Back-Right.
Mỗi ảnh một tile 448×448 → 256 visual tokens. Base giữ 1.536; Top-K lấy ngẫu nhiên
32 vị trí trên toàn bộ sáu camera, seed 42 gắn với sample ID bằng SHA-256, rồi sort
về thứ tự prompt. Giữ mọi non-visual tokens và original RoPE positions; KV slots
được compact. Không có attention selector hoặc training.

Cả hai GPU chạy Base trên shards 8.409/8.408, rồi cùng chạy Top-K. Mỗi GPU nạp
LLM một lần. Mỗi cấu hình có 526 batches/GPU, batch cuối 9/8. Không phân nhóm theo
độ dài hoặc đổi batch membership. Vision/projector không có trong worker benchmark.

Model/hidden states/KV dùng FP16; native logits cuối dùng FP32. Adapter lấy hidden
state cuối trước LM head, dùng SDPA tương thích native packed QKV/GQA, sửa rotary
lookup cho original positions và giữ native GenerationMixin.

Quota = `min(reference content token count + 1 EOS, 512)`. Reference không được
đưa vào prompt hoặc teacher forcing. Greedy chặn chat EOS `<|im_end|>` trước quota,
ép EOS ở bước cuối; các hàng hoàn tất được padding `</s>` tới quota lớn nhất batch.
Đây là **sinh có ràng buộc độ dài**, không phải natural-EOS quality evaluation.

## Timing và metrics

Config wall time đo từ controller start gate tới GPU cuối hoàn tất: đọc projected
features → fusion/compaction → generation → decode → atomic commit predictions.
Không cộng elapsed của hai GPU. Base và Top-K dùng cùng adapter và output quotas.

Download/cache, setup/load, numerical preflight, warm-up, scoring và ZIP được ghi
riêng. Scoring/ZIP không chạy đồng thời benchmark. Summary lưu useful quota tokens,
padded slots, generation iterations, throughput, peak allocated/reserved VRAM và
backend/environment. Nếu resume, timing theo attempt và không được gọi là một lượt
wall-clock liên tục. `wall_seconds=null` nếu không có đủ bằng chứng lượt chạy sạch.

Corpus BLEU-1–4, METEOR, ROUGE-L, CIDEr dùng pipeline cũ trên đủ predictions/config;
không mean metric theo batch. Java/METEOR không có fallback âm thầm.

Thời gian sau fine-tune chỉ kỳ vọng gần khi giữ cùng kiến trúc, precision, backend,
batch membership và quotas. Selector mới, unmerged LoRA hoặc vision/projector thay đổi
cần tính riêng hoặc tạo lại cache tương ứng.

## Hai ZIP

- `internvl2_5_2b_projected_test_cache.zip`: FP16 `projected.npy`, index, manifest,
  hashes, preprocessing/source identity và README. Giải nén trước khi dùng memmap.
  Chỉ có **189 frames test**, không phải training dataset. Training từ cache này
  yêu cầu đóng băng vision/projector; train/val cần cache riêng.
- `internvl2_5_2b_results.zip`: predictions, mapping/quotas/selections, metrics,
  summary JSON/CSV, timing/preflight/memory evidence, provenance và archive hashes.
  Không chứa weights, ảnh, cache payload hoặc work batches.

## Kiểm chứng

```powershell
$files = Get-ChildItem tests/test_internvl_*.py | ForEach-Object FullName
& D:\AD\Visualize\.venv\Scripts\python.exe -m pytest $files -q
```

Notebook tái sinh bằng:

```powershell
D:\AD\Visualize\.venv\Scripts\python.exe scripts/build_internvl_notebook.py
```

Tests dùng native source/decoder nhỏ và fixtures, không tải full weights/ảnh.
Máy local hiện không có CUDA. Full checkpoint loading, kernel T4, VRAM batch 16
và tốc độ thực tế phải được notebook preflight kiểm chứng trước full test.
Preflight chạy FP16 eager/SDPA parity, cached/uncached, all-keep, batched/single,
last-position head, actual efficient-kernel dispatch và batch-16/quota-512 stress
cho cả hai cấu hình. Sai lệch hoặc OOM làm dừng, không đổi phép đo để chạy tiếp.

`TOP_K=64` is editable in Cell2. Start a fresh output directory when changing K; existing selections and journals remain tied to the saved K.
