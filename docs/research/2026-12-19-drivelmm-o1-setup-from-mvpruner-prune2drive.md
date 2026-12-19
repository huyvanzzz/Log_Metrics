# Setup model và dữ liệu DriveLMM-o1 theo MVPruner và Prune2Drive

Ngày 2026-12-19. Chỉ đọc mã nguồn và đối chiếu, chưa chạy model, chưa viết code mới.

**Quy ước nguồn.** `[Code]` là file thật đã clone, ở `D:/AD/Repo_code/MVPruner` (commit 53ecc44) và `D:/AD/Repo_code/Prune2Drive` (commit af5b0ec). `[Bài báo]` là PDF trong `D:/AD/Paper/`. `[HF/GitHub]` là trang web đọc qua công cụ tóm tắt, **chưa kiểm chứng bằng file**. `[Đo]` là số tôi tự tính từ file. `[Ước]` là ước tính, chưa đo.

> **Cập nhật 2026-12-19 (sau khi chốt thiết kế):** các mục 7–9 bên dưới là bản nháp trước khi chốt. Thiết kế đã chốt và cài đặt nằm ở nhánh orphan `drivelmm-o1`
> (worktree `D:/AD/Visualize-DriveLMMo1`, xem `README.md` trong đó). Các điểm khác bản nháp: chạy bằng code LLM gốc của checkpoint (không dùng bản MVPruner đã vá),
> attention SDPA thay vì eager/flash, transformers 4.46.3 trên Python 3.13, chấm Accuracy cho câu trắc nghiệm và COCO metrics trên Final Answer cho câu còn lại
> (judge để sau), lưu attention từng layer (last-query và mean-query sau `</img>`), Phần A chạy fp16 trên Kaggle T4.
> Phát hiện thêm khi cài đặt: `modeling_internvl_chat.py` gốc của checkpoint bị `TabError` ở dòng 75 trên Python 3 (MVPruner đã sửa dòng này trong bản của họ).

## 1. Tóm tắt

1. **Chỉ MVPruner có code DriveLMM-o1.** Prune2Drive không có. `[Code]` Trong cây Prune2Drive, ngoài README không file nào nhắc DriveLMM-o1 hay InternVL. Đường chạy duy nhất là DriveMM/LLaVA (`scripts/inference.py`, `llava/model/`). README còn ghi "Release Inference and Evaluation Code" chưa tick. Số DriveLMM-o1 của Prune2Drive chỉ có trong bài báo (Bảng 2, 4, 6).
2. **Model** là `ayeshaishaq/DriveLMMo1`, fine-tune từ `OpenGVLab/InternVL2_5-8B`, bf16, 16.2 GB. `[HF/GitHub]`
3. **MVPruner chạy DriveLMM-o1 bằng 6 tile 448×448 riêng, tổng 1536 token ảnh.** `[Code]` Repo gốc DriveLMM-o1 lại dùng **một ảnh ghép** sáu view mỗi mẫu, `.png` đặt tên theo `idx`. `[HF/GitHub]` Hai cách dựng input khác nhau. Điều này cần kiểm tra trước khi tin con số baseline (mục 6).
4. **Dữ liệu test nhỏ.** 4634 câu hỏi trên 539 frame, 3234 ảnh jpg, thuộc 18 log nuScenes. `[Đo]` Không cần tải cả nuScenes 70 GB.
5. **Có một bẫy lớn trong code pruning của MVPruner:** khi chạy với flash-attn, Stage 2 có thể không dùng attention (mục 4.3). Cần xác minh trước khi lấy MVPruner làm đối chứng.

## 2. Dựng model

| Mục | Giá trị | Nguồn |
|---|---|---|
| Checkpoint | `huggingface-cli download ayeshaishaq/DriveLMMo1 --local-dir ckpt/DriveLMMo1-MVPruner` | `[Code]` `MVPruner/drivelmm-o1/README.md` |
| Revision HF | sha `b3a76fe5…e983` (sửa lần cuối 2025-03-17). README của MVPruner **không ghim revision** | `[HF/GitHub]` |
| Kích thước | 8,113,114,112 tham số, BF16, 4 shard, tổng 16,226,452,646 byte; tổng các file liệt kê 16,228,926,757 byte | `[HF/GitHub]` |
| Cài code pruning | `python scripts/prepare_model_code.py --model-dir ckpt/...` chép 9 file `modeling/*.py` đè vào thư mục checkpoint, rồi nạp bằng `trust_remote_code=True` | `[Code]` `scripts/prepare_model_code.py` |
| Môi trường | Python 3.10; `transformers==4.37.2`, `tokenizers==0.15.1`, `numpy==1.26.4`, `peft==0.10.0`, `timm==0.9.12`, `accelerate<1`, `torch>=2`. **Không có flash-attn trong requirements** | `[Code]` `requirements.txt` |
| Nạp | `AutoModel.from_pretrained(..., torch_dtype=bfloat16, low_cpu_mem_usage=True, use_flash_attn=True, trust_remote_code=True, device_map=split_model('InternVL2_5-8B'))`, tokenizer `use_fast=False` | `[Code]` `evaluation/inference.py:79-93` |
| Chia GPU | `split_model` với 1 GPU đặt toàn bộ 32 layer lên GPU0. Với 2 GPU chia lớp, nửa đầu GPU0 nhẹ hơn | `[Code]` `inference.py:16-77` |
| Hình học LLM | 32 layer, hidden 4096, 32 head, 8 KV head. Suy ra từ comment shape trong `modeling_internlm2_mvpruner.py` (ví dụ `[1,272,8,6,128]`, `[1,32,272,128]`), **chưa đọc `config.json`** | `[Code]` (suy ra) |
| Template hội thoại | không cố định trong code, lấy từ `model.config.template` (in ra `[test] template`). Tên cụ thể **chưa biết** | `[Code]` |

**Hệ quả so với repo này.** Mã `internvl_benchmark/adapter.py` đang hardcode hình học InternVL2.5-2B (24 layer, hidden 2048, 16 head). Dùng cho 8B phải đổi hình học, template và `EOS`/`PAD`. Token ảnh sau projector có chiều 4096 thay vì 2048.

## 3. Dựng dữ liệu

### 3.1 Cấu trúc file `[Code]` + `[Đo]`

- `DriveLMMo1_TEST.jsonl`: 4634 dòng, khoá `id`, `image` (tên `.png` ghép), `conversations` (người hỏi, `gpt` là đáp án).
- `DriveLMMo1_TEST.json`: 4634 phần tử, khoá `idx`, `image` (**danh sách 6 đường dẫn jpg** theo thứ tự FRONT_LEFT, FRONT, FRONT_RIGHT, BACK_RIGHT, BACK, BACK_LEFT), `question`, `final_answer`, `steps`, `lidar`.
- `id` của jsonl khớp `idx` của json ở cả 4634 dòng. Inference có assert này.
- 539 frame khác nhau, 3234 file jpg khác nhau (539 mỗi camera), 18 log nuScenes. Mỗi frame có khoảng 8.6 câu hỏi.
- Hậu tố `idx` từ 1 đến 10, số câu theo hậu tố: 1:521, 2:479, 3:497, 4:502, 5:515, 6:483, 7:405, 8:398, 9:387, 10:447. Câu trắc nghiệm có hậu tố {2,3,4,5,8}, tức 479+497+502+515+398 = 2391 câu. Còn lại là câu mở.
- Câu trắc nghiệm có dạng "Choose from the following answers only A) … F) None of the options."

### 3.2 Ảnh

- `IMAGE_ROOT` phải chứa `samples/CAM_*/…jpg`. Chỉ cần **3234 file** đã liệt kê trong `DriveLMMo1_TEST.json`. `[Đo]`
- Ảnh test thuộc 18 log nuScenes. Tôi so tên file với hai tập DriveLM có sẵn trong repo này (`router/router_nll.json`: 22038 file; `data/drivelm_attention_v1`: 21240 tham chiếu) và **không trùng file nào**. `[Đo]` Chưa so với toàn bộ 4072 frame của bộ DriveLM đầy đủ, nên chưa kết luận có tái dùng được ảnh đã tải hay không.
- File `DriveLMMo1_TEST.json` trong MVPruner nặng 7,581,260 byte, bản trên HF nặng 7,511,749 byte. **Khác 69,511 byte**, chưa rõ lý do (thêm trường hay thay đổi nội dung). Cần so hash/nội dung trước khi coi hai bản là một.

### 3.3 Prompt và tiền xử lý `[Code]` `inference.py`

- Prompt: chuỗi dài "When answering the question based on the provided image, follow a structured and logical reasoning process. … Reasoning Steps: (step by step reasoning) Final Answer: (final answer) \n Question: " (`inference.py:256-262`). Câu đưa vào model: `prompt + '\n<image>\n' + question`. Giống chuỗi trong repo gốc DriveLMM-o1. `[HF/GitHub]`
- Ảnh: `Resize((448,448), BICUBIC)` + ImageNet mean/std, **mỗi camera một tile**, không dynamic tiles, không thumbnail. `torch.stack` 6 tile cho `pixel_values` `[6,3,448,448]`, đưa bf16.
- Trong `chat()`, một `<image>` được thay bằng `<img>` + `<IMG_CONTEXT>` × (256×6) + `</img>`. Tức **một khối 1536 token liền nhau**, khác prompt 2B của repo này (6 khối `CAM:<image>` riêng, `internvl_benchmark/inputs.py:render_prompt`).
- Sinh: `num_beams=1`, `do_sample=False`, `max_new_tokens=2000`, `min_new_tokens=1`, batch 1 (assert). `[Code]`

## 4. Cách MVPruner cắm pruning vào DriveLMM-o1

### 4.1 Cấu hình `[Code]` `inference.py:95-122`, `README.md`

`model.config.fastv_config` là dict, `pruning_ratio` chỉ nhận 0.9 hoặc 0.75:

| ratio | stage_keep_ratio | stage1_layer | attention_layer | stage2_layer | tokens_per_view |
|---|---:|---:|---:|---:|---:|
| 0.9 | 0.167 | 0 | 15 | 16 | 256 |
| 0.75 | 0.3660254 | 0 | 15 | 16 | 256 |

Các khoá `fastv_k`, `fastv_r`, `fastv_random`, `farwaypoint`, `prune_method` vẫn được truyền nhưng **không được đọc ở đâu trong `modeling/`** (grep không có kết quả). Chỉ là di sản từ DriveMM.

### 4.2 Thuật toán `[Code]` `modeling_internlm2_mvpruner.py:952-1180, 1257-1330` (hàm Stage 1 ở dòng 1032, Stage 2 ở dòng 1098)

- Chỉ chạy lúc prefill (`hidden_states.shape[1] > 1`).
- **Stage 1** tại layer 0, trước khi layer 0 chạy: mỗi view tính độ đa dạng (khoảng cách cosine gần nhất trung bình giữa 256 token), softmax sang ngân sách theo view, rồi chọn token bằng lấy mẫu có hướng dẫn bởi câu hỏi (khoảng cách tới tập đã chọn nhân độ liên quan với text).
- **Stage 2** tại layer 16: dùng attention text→ảnh lấy ở layer 15 để tính độ quan trọng từng view và chọn token theo điểm attention.
- Token giữ lại **giữ RoPE gốc**: `position_ids = keep_indices` (`_mvpruner_apply_keep_mask`). Khớp quy ước repo này.
- KV cache có độ dài khác nhau giữa layer 0 đến 15 (sau Stage 1) và layer 16 trở đi (sau Stage 2).
- `text_start` / `text_end` / `image_start_index` tính trong `chat()` bằng cách tìm vị trí token id **364** (và `92544`) trong `input_ids`, lấy các phần tử `[-2]`, `[-3]`, `[-4]` rồi quy ra chỉ số âm. Cách này phụ thuộc đúng số lần xuất hiện của token 364 trong prompt. **Chưa biết 364 là token gì** (chưa tải tokenizer). Rất dễ gãy nếu đổi prompt.

### 4.3 Bẫy flash-attn (cần xác minh) `[Code]`

- `InternLM2FlashAttention2.forward` ép `output_attentions = False` và trả `attn_weights = None` (`modeling_internlm2_mvpruner.py:557, 606`).
- Stage 2 chỉ dùng attention khi `attention_weights is not None`; ngược lại rơi về lấy mẫu điểm xa nhất (`_mvpruner_stage2_ira_its`, nhánh `else`).
- `inference.py` mặc định `use_flash_attn=True`. Nếu flash-attn được cài, `att_weights` sẽ là `None` và Stage 2 **không dùng attention** như bài báo mô tả. Nếu flash-attn không được cài (đúng như `requirements.txt`), mô hình tự rơi về `eager` và attention có thật.
- Chưa biết tác giả chạy cấu hình nào khi ra số trong bài. Phải chạy `--log-pruning` ở cả hai chế độ và so sánh số token giữ lại và kết quả trước khi coi một chế độ là "MVPruner chuẩn".

### 4.4 "Pruning 90%" nghĩa là gì

Stage 1 giữ trung bình khoảng 16.7% token mỗi view ở layer 0 đến 15. Stage 2 lại nhân thêm khoảng 0.167 ở layer 16 đến 31. Suy ra số token cuối nhỏ hơn 10% rất nhiều, nên "90%" có thể là mức trung bình theo layer chứ không phải số token sau cùng. **Đây là suy luận**, chưa đo. Bài báo ghi 153 token cho 10% (`[Bài báo]` Prune2Drive Bảng 4). Cần chạy `--log-pruning` để biết số token thực.

## 5. Cách chấm `[Code]` `evaluation/evaluation_script.py`

- GPT-as-judge, mặc định `gpt-4o-mini`, `temperature=0`, `max_tokens=500`, schema JSON chặt, 13 khoá điểm: Faithfulness-Step, Informativeness-Step, Risk Assessment Accuracy, Traffic Rule Adherence, Scene Awareness & Object Understanding, Repetition-Token, Hallucination, Semantic Coverage-Step, Commonsense Reasoning, Missing Step, Relevance, Missing Details, Overall Score.
- Overall Score do LLM trả về, không tính lại trong code. Chuẩn hoá `× 10` để ra phần trăm.
- Trắc nghiệm: chỉ hậu tố `idx` trong {2,3,4,5,8}. Lấy chữ cái đầu tiên khớp `([A-F])\)` của đáp án chuẩn và của câu trả lời (sau khi cắt theo các marker "Final Answer", "Answer", …).
- Cần `OPENAI_API_KEY`, `OPENAI_BASE_URL`. Số điểm phụ thuộc phiên bản `gpt-4o-mini` và có tốn tiền (4634 lần gọi cho một lượt đánh giá đầy đủ).
- Bản MVPruner đã sửa vài lỗi của bản gốc (tên khoá `Commonsense` và `Commonsense Reasoning` lệch nhau, đường dẫn cứng, khoá API để trống). `[HF/GitHub]` cho bản gốc.

## 6. Đối chiếu bài báo và các điểm chưa khớp

| Mục | Kết quả |
|---|---|
| Baseline 100% | MVPruner Bảng 5: 74.37. Prune2Drive Bảng 4: 74.2. Hai nguồn lệch nhau 0.17 điểm; chưa rõ do phiên bản judge hay cách chạy |
| Số token | 1536 token (6×256) ở cả hai bài. Khớp 6 tile 448 trong code MVPruner |
| Model | InternVL2.5-8B fine-tune DriveLMM-o1. Khớp `ayeshaishaq/DriveLMMo1` |
| Metric | Bài MVPruner nêu 5 metric reasoning + Overall. Code trả 13 khoá. Cần xác định 5 metric nào nằm trong 13 khoá |
| **Ảnh vào model** | **Không khớp giữa các nguồn.** Repo gốc DriveLMM-o1 nạp một ảnh ghép đặt tên `<hash>_<hash>.png`; layout và kích thước ảnh ghép **không có trong repo**. MVPruner nạp 6 jpg riêng, mỗi cái 448×448. Chưa biết model được fine-tune với dạng nào |
| Số mẫu test | HF tóm tắt 4,633 câu và 539 frame. File MVPruner có 4634 câu và 539 frame (`[Đo]`). Chênh 1 câu, chưa rõ lý do |

Hệ quả: **không được giả định** baseline không prune của MVPruner đạt 74 điểm với 6 tile riêng. Việc đầu tiên là chạy baseline 1536 token trên chính file `DriveLMMo1_TEST.*` và xem điểm.

## 7. Tài nguyên (disk, RAM, VRAM)

Chưa đo gì. Chỉ có số từ metadata.

| Hạng mục | Disk | Nguồn |
|---|---:|---|
| Checkpoint 8B (bf16) | 16.23 GB (cộng thêm vài chục MB thư mục `.cache` của HF) | `[HF/GitHub]` |
| Chú thích test (`.json` + `.jsonl`) | 10.1 MB | `[Đo]` |
| Ảnh test 3234 jpg | khoảng 0.6 đến 1.3 GB | `[Ước]` (giả định 200 đến 400 KB mỗi ảnh nuScenes 1600×900) |
| Môi trường Python (torch, transformers 4.37.2, v.v.) | vài GB | `[Ước]` |
| Cache đặc trưng sau projector (nếu muốn bỏ ViT như repo này) | 4634 mẫu thì chỉ cần 539 frame × 1536 × 4096 × 2 B ≈ 6.8 GB | `[Ước]` tính từ hình học, chưa kiểm tra chiều 4096 trong config |

- **VRAM:** trọng số bf16 là 16.2 GB nên vừa RTX 4090 24 GB, còn chừa khoảng 7 GB cho kích hoạt và KV với chuỗi dài khoảng 2.3k đến 2.6k token. Đường eager với `output_attentions` ở layer 15 tạo ma trận `32 × L × L`. `[Ước]` Cần đo thật.
- **RAM:** `low_cpu_mem_usage=True` giúp, nhưng đỉnh RAM khi nạp 4 shard chưa biết. Cần đo.
- Mục tiêu của bạn là chia disk/RAM/VRAM cho RTX 4090. Cách đo nên theo `drivemm_baseline` ở nhánh `drivemm-7b`: đo từng giai đoạn (tải model, tải ảnh, prepare, chạy) và ghi `resources.json`.

## 8. Kế hoạch tích hợp (chưa code)

Nguyên tắc: package mới, không sửa package cũ; router và phương pháp của bạn giữ tổng quát, DriveLMM-o1 chỉ là testbed.

1. **Quyết định đường dựng input** (cần bạn chọn): (a) bám MVPruner, 6 tile riêng, để so công bằng với MVPruner và Prune2Drive; hay (b) bám repo gốc DriveLMM-o1 (ảnh ghép). Khuyến nghị (a) nếu mục tiêu là so với hai bài, vì cả hai bài dùng 1536 token. Nhưng phải làm bước 3 để biết (a) có suy giảm sẵn so với (b) hay không.
2. **Tái lập chính xác MVPruner trước, không sửa:** dùng đúng `requirements.txt`, đúng commit, chạy vài chục mẫu có `--log-pruning`, ghi số token thực, và chạy cả chế độ có và không có flash-attn (mục 4.3).
3. **Baseline không prune** 1536 token trên 4634 câu. Đối chiếu 74.2 đến 74.4. Nếu lệch lớn, kiểm tra thêm ảnh ghép.
4. **Package `internvl_drivelmm_o1/`** (sau khi 1 đến 3 xong), gồm: nạp model theo mục 2, đọc dữ liệu theo mục 3, hook cắm phương pháp của bạn ở prefill (có thể tái dùng ý `fuse_and_compact` của `internvl_benchmark/adapter.py`), chấm bằng một script judge cấu hình được, đo tài nguyên theo giai đoạn. Có test CPU riêng và notebook Colab.
5. **Ràng buộc môi trường:** `transformers==4.37.2` và `tokenizers==0.15.1` không có wheel cho Python 3.13 (đã làm hỏng một lần chạy DriveMM trên Kaggle, xem memory). Vì vậy dự kiến chạy trên Colab Python 3.10 hoặc 3.11. Phải kiểm tra cài đặt và import cục bộ với đúng minor trước khi giao notebook.
6. **GPT-judge:** cần khoá API và có chi phí. Có thể tách thành bước riêng, chạy suy luận trước, chấm sau.

## 9. Việc cần bạn quyết định hoặc xác nhận

1. Bám 6 tile riêng của MVPruner (a) hay ảnh ghép của repo gốc (b)?
2. Có chạy GPT-judge thật không, và dùng khoá API nào?
3. Đo tài nguyên trên Colab L4 hay máy khác? Có tải trước checkpoint 16.2 GB và 3234 ảnh, và ảnh lấy từ đâu (nuScenes chính thức hay bộ DriveLM đã có)?

## 10. Chưa kiểm chứng

- Nội dung `config.json` của checkpoint (template, `torch_dtype`, hình học thật), tokenizer id 364.
- Layout và kích thước ảnh ghép của DriveLMM-o1 gốc, và liệu model fine-tune trên ảnh ghép hay 6 tile.
- Sự khác nhau 69,511 byte giữa hai bản `DriveLMMo1_TEST.json`.
- Số token thực sau pruning và nghĩa chính xác của "pruning 90%".
- Chế độ (flash-attn hay eager) mà tác giả MVPruner dùng để ra số trong bài.
- Mọi con số tài nguyên mục 7 ngoài kích thước checkpoint.
