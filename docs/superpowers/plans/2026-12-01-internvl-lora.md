# Cache InternVL2.5-2B trên Kaggle và train LoRA trên Colab

## 1. Cấu hình và những điểm đã sửa sau rà soát

Triển khai tại worktree **`D:\AD\Visualize-InternVL2_5-2B`**, branch `internvl2-5-2b-benchmark`. Giữ nguyên các thay đổi cleanup đang có và pipeline benchmark hiện tại.

Tạo hai notebook: một notebook Kaggle xây/publish cache và một notebook Colab train, resume, đánh giá.

| Thành phần | Thiết kế chốt |
|---|---|
| Model | `OpenGVLab/InternVL2_5-2B`, bản thường, không MPO |
| Vision encoder và connector | Đóng băng |
| LoRA | Rank 32, alpha 64, dropout 0,05, bias `none` |
| Target modules | `attention.wqkv`, `attention.wo`, `feed_forward.w1`, `feed_forward.w2`, `feed_forward.w3` |
| Phạm vi LoRA | Đủ 24 decoder layers |
| Tham số trainable | **31.457.280** |
| Epochs | **2** |
| Precision train | Base weights BF16; LoRA và optimizer states FP32 |
| Effective batch | 64 câu hỏi/optimizer step, trừ phần cuối epoch |
| Sampler | Shuffle seed 42 như repo 256M, không length bucketing hoặc packing |
| Loss train | Mean loss từng microbatch rồi trung bình qua cửa sổ gradient accumulation |
| Chọn best | Full validation answer loss thấp nhất |
| GPU train | Một A100 40 GB, A100 80 GB hoặc G4/RTX PRO 6000 Blackwell thực tế của Colab |

Những điểm cần sửa rõ so với plan trước:

- Cache khoảng **23,86 GiB**, không dựa vào `/kaggle/working` và Save Version để lưu payload.
- Không dùng adapter inference hiện tại làm training forward.
- Không coi `use_fast=True` là bằng chứng tokenizer đã hỗ trợ offsets.
- Không tự đổi microbatch khi resume: với cách mean loss đã chọn, đổi microbatch có thể đổi trọng số đóng góp của các câu.
- Không mặc định native gradient checkpointing của remote model hoạt động đúng với PEFT và Torch mới.
- Không hứa FlashAttention có wheel phù hợp Blackwell hoặc microbatch cụ thể trước khi kiểm tra GPU thật.
- Không coi rename trên Drive là bảo đảm ghi checkpoint hoàn chỉnh; cần checksum và marker hoàn tất.

Không thêm training connector, pruning, attention experiments, predictor, quantization hoặc tìm kiếm nhiều bộ hyperparameter.

## 2. Kaggle: tải đúng ảnh, xây và publish cache

### Ghim nguồn và kiểm tra coverage

Dùng các nguồn đã khảo sát:

| Artifact | Revision |
|---|---|
| Model `OpenGVLab/InternVL2_5-2B` | `573169ee54df216786bb9a189e9a32a060a008cf` |
| Prepared `huyvanzzz/prepared_data` | `d2a6914f681dbb9148c4ac11e6fa92452010506e` |
| Ảnh `minhdang0901/drivelm-nuscenes-v1-0` | `6c4336a5279eaba3f3dfc5b525cc6ba57d55d61a` |

Xác minh hashes prepared files và toàn bộ mapping trước khi tải ảnh:

| Split | Câu hỏi | Nhóm sáu camera |
|---|---:|---:|
| Train | 341.381 | 3.673 |
| Validation | 19.785 | 210 |
| Test | 16.817 | 189 |
| Tổng | **377.983** | **4.072** |

Kiểm tra trùng nhóm giữa các split, dense feature indices và **24.432 ảnh duy nhất dự kiến**; sai coverage thì dừng, không tự lọc mẫu.

Camera order giữ nguyên:

**Front → Front-Left → Front-Right → Back → Back-Left → Back-Right.**

### Tải ảnh từ HF

Bám luồng `storage.py` của repo 256M:

- Lập danh sách ảnh cần dùng một lần từ prepared data và metadata HF đã ghim.
- Dùng `hf_hub_download`, tối đa **8 download đồng thời**, xử lý kết quả bằng `as_completed`.
- Chỉ tải file thiếu hoặc không khớp metadata; không tải lại ảnh đã xác thực.
- Retry có backoff, tôn trọng phản hồi giới hạn request; lỗi cuối cùng phải chỉ rõ file.
- Không tải toàn bộ repository hoặc tự tạo archive nguồn trước khi tải. Nguồn hiện cung cấp JPEG riêng lẻ nên vẫn có request từng file, nhưng các request được chạy song song có giới hạn.
- Hiển thị tqdm tổng số ảnh hoàn tất và tốc độ; không in hàng chục nghìn progress bars riêng.

Preflight dung lượng tính trên filesystem thực sự chứa ảnh, weights, cache và staging trước khi bắt đầu tải lớn.

### Xây projected cache

- Chỉ nạp vision encoder và projector trong process xây cache.
- RGB, resize bicubic 448×448, normalization native; không dynamic tiling, thumbnail hoặc square padding.
- Mỗi camera có 256 projected tokens, hidden size 2.048.
- Output FP16 memmap **`[4072,6,256,2048]`**, payload **23,859375 GiB**.
- Cache chứa đủ train/validation/test để tái sử dụng khi đánh giá.

Hai T4 chia các feature rows không trùng nhau. Preflight thử batch **1 → 2 → 4 nhóm sáu camera/GPU**, kiểm tra parity, VRAM và throughput; chọn cấu hình nhanh nhất trong các cấu hình đạt. Ghi lựa chọn vào provenance, giữ nguyên khi resume.

Workers ghi vào vùng rows riêng của một memmap dùng chung, có khóa theo shard. Sau mỗi batch thành công:

1. Kiểm tra shape, dtype và giá trị hữu hạn.
2. Flush/fsync payload.
3. Ghi checksum batch.
4. Publish receipt/progress atomic.

Chỉ các rows có receipt hợp lệ được coi là đã hoàn tất. Resume xác minh checksum; rows chưa commit được tính lại. Final manifest chỉ xuất hiện sau khi coverage đầy đủ và hash payload cuối đã được tính.

### Publish Kaggle Dataset

Dùng lại cách làm đã có trong repo 256M:

- Payload nằm trong scratch; staging hardlink trên cùng filesystem, tránh nhân đôi file 23,86 GiB.
- Preflight Kaggle credentials/quyền publish từ đầu; credentials lấy từ Secrets và không xuất ra log.
- Publish **public Kaggle Dataset** gồm payload, index, manifest và README; không đưa Q/A hoặc tokenized inputs vào dataset.
- Ghi dataset handle và version cụ thể để Colab tải đúng bản.
- Nếu dataset đã tồn tại và identity khớp thì dùng lại; khác identity thì báo lỗi, không tự ghi đè.
- Kiểm tra trạng thái publish, metadata và kích thước từ xa. Colab sẽ kiểm tra SHA-256 payload sau khi tải.

Không tạo thêm ZIP payload trên scratch. Kaggle Dataset là bản cache bền vững; README giải thích cache chỉ phù hợp khi vision/projector đóng băng. Partial cache chưa publish chỉ resume được nếu scratch của session còn tồn tại.

## 3. Colab: dữ liệu, model và training

### Chuẩn bị dữ liệu trước khi train

- Cache Kaggle và tokenized inputs được đưa về **local disk Colab** để đọc trong training.
- Drive lưu tokenized inputs đã chuẩn bị và checkpoints; không đọc ngẫu nhiên projected memmap trực tiếp qua Drive mount. Cách này phù hợp khuyến nghị giảm I/O trên Drive của [Colab](https://research.google.com/colaboratory/faq.html).
- Có thể chọn cache đã tải từ Drive làm nguồn, nhưng vẫn copy về local trước khi sử dụng.
- Xác minh full payload SHA-256 một lần mỗi bản local; các process sau dùng receipt tương thích.
- Prepared Q/A được lấy riêng từ HF revision đã ghim.

Tokenize một lần rồi lưu bản có fingerprint trên Drive:

- Dùng native `internvl2_5` conversation/system template và sáu camera labels như benchmark hiện tại.
- Giữ nguyên câu hỏi, câu trả lời, IDs và camera paths.
- Reference chỉ đi vào supervised answer khi train; validation/test inference không đưa reference vào prompt.
- Dùng native slow tokenizer làm oracle. Nếu dùng fast tokenizer để lấy offsets, phải nạp đúng class và kiểm tra **toàn bộ corpus** khớp IDs native, không chỉ dựa vào cờ `use_fast=True`.
- Labels chỉ gồm answer text và chat EOS `<|im_end|>`; mask system, question, camera labels, image positions, padding và phần định dạng ngoài answer.
- Lưu compact arrays, tái sử dụng prefix cố định thay vì lặp lại 1.536 image-token IDs trong mọi record.
- Kiểm tra độ dài toàn corpus trước khi nạp model train; ngưỡng 4.096 token là guard. Vượt ngưỡng thì báo mẫu gây lỗi, không truncate hoặc bỏ mẫu.

### Model và loss

Tạo package training riêng, không thay đổi inference adapter của benchmark:

- Strict-load language weights từ model revision đã ghim.
- Ghép projected features vào đúng image positions.
- Dùng packed QKV/GQA và RoPE đúng InternLM2; không dùng nguyên attention adapter Llama.
- Đóng băng embeddings, LM head, vision và projector; kiểm tra đúng 120 LoRA target modules và số tham số trainable.
- Training `use_cache=False`; validation loss không giữ KV cache.

Tối ưu LM head bằng cách chọn **hidden states dự đoán các answer/EOS labels trước phép chiếu vocabulary**. CE tính FP32. Đường tối ưu phải khớp loss và LoRA gradients của native full-logits oracle trên fixture trước khi dùng.

Loss gradient accumulation giữ đúng lựa chọn của bạn:

\[
L_{\mathrm{update}}
=\frac{1}{m}\sum_{i=1}^{m}L_{\mathrm{microbatch},i}
\]

`m` là số microbatches thực tế trong cửa sổ; xử lý đúng cửa sổ cuối epoch. Không đổi thành token-weighted mean trên cả effective batch. Validation dùng tổng loss theo supervised tokens chia tổng số supervised tokens.

### Recipe cố định

- AdamW: learning rate **4e-5**, weight decay **0,01**, betas `(0.9, 0.999)`, epsilon `1e-8`.
- Cosine scheduler, warmup **3% optimizer steps**.
- Gradient clipping norm **1,0**.
- Seed 42, hai epochs.
- Full validation sau mỗi epoch; lưu best theo validation loss.

LR, weight decay và scheduler tham khảo [recipe LoRA InternVL2.5-2B chính thức](https://raw.githubusercontent.com/OpenGVLab/InternVL/main/internvl_chat/shell/internvl2.5/2nd_finetune/internvl2_5_2b_dynamic_res_2nd_finetune_lora_coco.sh). Rank, epochs, batching và preprocessing dùng các quyết định riêng đã chốt; không khẳng định đây là hyperparameters tối ưu tuyệt đối.

DataLoader dùng compact inputs, read-only memmap, hai persistent workers, pinned CPU buffers và bounded prefetch; chuyển GPU non-blocking. Không tokenize hoặc đọc lại toàn bộ JSONL trong hot path.

## 4. Backend, profile GPU, resume và notebooks

### FlashAttention và lựa chọn microbatch

Giữ CUDA Torch của Colab. Kiểm tra GPU, VRAM, compute capability, Python/Torch/CUDA trước khi chọn backend.

- Dùng FlashAttention đã có hoặc official wheel khớp Python, Torch, CUDA, ABI và kiến trúc GPU.
- Không tự compile từ source hoặc thử tải hàng loạt wheels.
- Nếu không có wheel phù hợp, dùng PyTorch SDPA fused đã kiểm chứng **cả forward và backward**.
- Không chấp nhận âm thầm chạy math fallback nặng trong full training.
- Không dùng FA3 dành cho Hopper để mặc định giải quyết A100 hoặc RTX PRO Blackwell. Việc có support trong source không chứng minh wheel đã chứa kernel phù hợp. Tham chiếu [FlashAttention chính thức](https://github.com/Dao-AILab/flash-attention).

Training right padding chỉ được dùng đường causal không explicit padding mask nếu loss/gradient trên các vị trí hợp lệ đã khớp oracle; generation left padding vẫn phải xử lý mask riêng.

Nếu cần activation checkpointing, dùng wrapper từng decoder layer với `use_reentrant=False` và giữ RNG cho dropout. Không phụ thuộc cờ native đang bỏ qua checkpoint function được cấu hình; không monkeypatch toàn cục. [PyTorch checkpoint](https://docs.pytorch.org/docs/2.15/checkpoint.html)

Calibration trên GPU thật:

- Thử microbatch tăng dần trong `{4,8,16,32,64}`, GAS bằng `64/microbatch`.
- Dùng batch dài thực tế, có backward; không cập nhật weights.
- So sánh checkpointing tắt/bật khi cần, giải phóng graph và khôi phục RNG sau probe.
- Dừng thử sau tối đa ba phút và chọn cấu hình nhanh nhất **đã kiểm tra đạt**, không gọi đó là tối ưu toàn cục.
- Nếu batch 4 không vừa, thử 2 rồi 1; vẫn lỗi thì dừng.
- Xuất bảng GPU/backend/microbatch/GAS/checkpointing/VRAM/throughput để **bạn duyệt trước full training**, đúng yêu cầu đã chốt.

Sau khi bắt đầu run, microbatch/GAS và loss policy được đóng vào identity. OOM thì dừng; không tự giảm batch hoặc đổi precision.

### Resume qua Colab sessions

Lưu checkpoint tại optimizer boundary, khoảng 15 phút, cuối epoch và khi nhận yêu cầu dừng:

- LoRA weights, optimizer, scheduler.
- RNG Python/NumPy/Torch/CUDA.
- Epoch, committed sampler cursor, optimizer step.
- Best validation loss, cấu hình, dữ liệu/cache identity và execution provenance.

Cursor phản ánh dữ liệu đã optimizer-step thành công, không dùng cursor DataLoader đã prefetch.

Ghi checkpoint local trước, copy sang thư mục version riêng trên Drive, xác minh hashes rồi ghi marker hoàn tất cuối cùng. Giữ hai resume checkpoints hoàn chỉnh gần nhất và best adapter. Checkpoint thiếu marker hoặc sai hash bị từ chối; dùng bản hoàn chỉnh trước đó.

Đổi GPU khi resume giữ nguyên microbatch/GAS và semantic configuration; kiểm tra backend lại và ghi attempt mới. Không hứa kết quả bitwise giống nhau giữa GPU/backends.

Worker training riêng và cell wait có thể reconnect. Ngắt wait không tự hủy training; lệnh stop riêng yêu cầu lưu và dừng tại optimizer boundary.

### Hai notebook

**Kaggle cache:**

Pull/setup → cấu hình và Secrets → kiểm tra nguồn/dung lượng → tải ảnh → preflight cache → xây/verify → publish Dataset và link.

**Colab LoRA:**

Pull/setup → mount Drive → chuẩn bị/reuse inputs → tải cache về local → kiểm tra backend/calibration → duyệt profile → train/resume → best adapter → test tùy chọn → ZIP.

Cả hai có tqdm cho download, hashing, preprocessing và workload chính. Training hiển thị epoch, optimizer steps, samples committed, loss, LR, elapsed/ETA; validation hiển thị riêng. Không đồng bộ CUDA hoặc kéo tensor về CPU từng token chỉ để cập nhật tiến độ.

Helper pull nhận diện worker mới và chặn cập nhật source khi worker liên quan còn chạy.

Test tùy chọn dùng **best adapter**, đủ 16.817 câu, greedy, natural EOS, tối đa 512 tokens. Không dùng GT quota của benchmark timing cũ. Chấm corpus BLEU-1–4, METEOR, ROUGE-L và CIDEr sau generation.

ZIP kết quả gồm best adapter, latest resume checkpoint, config/provenance, logs và test results nếu có; không chứa base weights, cache hoặc ảnh.

## 5. Kiểm chứng và điều kiện hoàn thành

Triển khai tests theo từng phần trước khi nối workflow:

- **Cache:** đúng ảnh/camera/splits, native projection parity, FP16 shape, disjoint writes, resume, checksum hỏng, manifest cuối và publish allowlist.
- **Inputs:** native tokenizer parity, answer/EOS masks, reference không lọt vào inference prompt, không mất mẫu hoặc truncate.
- **Training:** packed QKV/GQA đúng; đủ LoRA modules; frozen weights không đổi; answer-only head khớp native loss/gradients; checkpointing có LoRA gradients và giữ dropout RNG.
- **Batching/resume:** đúng mean-microbatch loss, accumulation tail, seeded shuffle, committed cursor và không double-count sau interruption.
- **Backend/GPU:** fused forward/backward thật, profile dài thực tế, ghi sai số parity và peak VRAM; không âm thầm đổi batch/backend khi lỗi.
- **Đầu ra:** best adapter tải lại được, optional test dùng best, coverage đủ, corpus metrics đúng và ZIP không chứa artifacts lớn ngoài phạm vi.
- **Regression:** notebook parse và tái sinh khớp builder; pipeline benchmark InternVL hiện tại giữ nguyên phép đo và fingerprint.

Các API nội bộ tách theo nhiệm vụ: build/validate/publish cache, prepare inputs, calibrate, train/resume và evaluate/export. Cache schema mới không ghi đè cache test-only hiện tại.

**Nghiệm thu:** Kaggle tạo và publish cache đủ 4.072 nhóm; Colab dùng cache local để train LoRA hai epochs, resume qua session, lưu best adapter và chạy test tùy chọn. Bằng chứng hiện có mới gồm khảo sát source/metadata và probe tokenizer; throughput, VRAM, FlashAttention và microbatch phù hợp phải được xác nhận bằng preflight trên GPU thật.
