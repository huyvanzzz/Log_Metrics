# Benchmark hiện tại chấm như thế nào

Tài liệu mô tả cách benchmark InternVL2.5-2B trên DriveLM-nuScenes sinh dự đoán và chấm điểm,
và các thư mục cần đọc để hiểu bản chất. Mọi chi tiết dưới đây đã đối chiếu với code trong repo;
chỗ chưa kiểm được nằm ở mục 8.

## 1. Tóm tắt

- Một tập test cố định gồm **16.817 câu hỏi** trên **189 frame** (mỗi frame 6 camera).
- Mô hình sinh câu trả lời tự dừng (greedy, tối đa 512 token), ghi mỗi câu một dòng JSONL.
- Bộ chấm duy nhất cho mọi thực nghiệm mới là package **`drivevqa_eval/`**:
  - Chỉ số ngôn ngữ BLEU-1..4, METEOR, ROUGE-L, CIDEr theo giao thức `COCOEvalCap` có **PTB tokenizer**
    (giống DriveLM gốc và EM-VLM4AD), tính một lần trên đủ 16.817 câu.
  - **ACC** (so chuỗi chính xác) trên 7.525 câu có đáp án thuộc một tập nhãn đóng, kèm baseline.
- Bộ chấm cũ (`internvl_benchmark/scoring.py`, không PTB, không ACC) vẫn còn trong code cũ nhưng không dùng cho thực nghiệm mới.

## 2. Dữ liệu test

- File: `test.jsonl` của HF dataset `huyvanzzz/prepared_data`, revision
  `d2a6914f681dbb9148c4ac11e6fa92452010506e`, sha256
  `0459b3120bcacd35044613ae89c653d01671344ae5bff28e701bd160cfc5c112`
  (hằng số `PREPARED_SHA256` trong `internvl_benchmark/config.py` và `drivevqa_eval/build_key.py`).
- Mỗi dòng có `sample_id` (`test-0` … `test-16816`), `eval_id` (0 … 16816, dày và đúng thứ tự),
  `question`, `answer` và đường dẫn 6 camera.
- Câu hỏi có thể chứa thẻ tọa độ dạng `<c1,CAM_FRONT,39.2,440.0>` (đối tượng, camera, x, y).
- Tập test là 189 frame, tức 1.134 ảnh; xem `docs/internvl2_5_2b_benchmark.md`.

## 3. Sinh dự đoán

Pipeline tham chiếu cho kiểu sinh tự dừng là `internvl_topk_benchmark/` (các package SGPrune, bias_swap,
online_pruning, topk_sweep ghi cùng dạng hàng):

- Prompt: 6 camera theo thứ tự Front, Front-Left, Front-Right, Back, Back-Left, Back-Right, mỗi camera
  256 visual token (tổng 1.536), rồi câu hỏi (`render_prompt` trong `internvl_benchmark/inputs.py`).
- Mô hình: InternVL2.5-2B, revision `573169ee54df216786bb9a189e9a32a060a008cf`, sau LoRA đã gộp
  (`docs/internvl_attention_topk.md`, `docs/internvl_lora.md`).
- Sinh: `GENERATION` trong `internvl_topk_benchmark/config.py`: greedy (`do_sample=False`, `num_beams=1`),
  `max_new_tokens=512`, dừng ở EOS `<|im_end|>` (id 92542), không ép độ dài theo đáp án.
- Giải mã: `tokenizer.decode(ids, skip_special_tokens=True)` (`internvl_topk_benchmark/generation.py`).
- Mỗi hàng ghi ra: `sample_id`, `eval_id`, `question`, `reference`, `prediction`, `generated_ids`,
  `generated_length`, `stop_reason` (`eos` hoặc `length`).

Không dùng: hàng có trường `quota`. Trường này do benchmark thời gian `internvl_benchmark/worker.py` ghi:
nó ép độ dài sinh bằng độ dài đáp án GT để so thời gian công bằng, nên không phải đánh giá chất lượng.
Bộ chấm từ chối các hàng đó.

## 4. Chấm điểm: `drivevqa_eval`

Gọi `score_rows(rows)` (`from drivevqa_eval.score import score_rows`) hoặc
`python -m drivevqa_eval --predictions predictions.jsonl --output metrics.json`.
Mỗi hàng chỉ bắt buộc có `sample_id` và `prediction`. GT lấy từ file đáp án chuẩn
`drivevqa_eval/data/test_key.jsonl`; nếu hàng có `question`, `reference` hoặc `eval_id` thì phải khớp.
Thiếu, thừa, trùng `sample_id` đều báo lỗi; không bỏ batch cuối, không bỏ câu dài.

### 4.1 Chỉ số ngôn ngữ

Đúng thân `COCOEvalCap.evaluate()` của `pycocoevalcap==1.2`, bỏ SPICE, tính một lần trên cả tập:

1. `PTBTokenizer` (Stanford CoreNLP 3.4.1): chữ thường, tách token, **bỏ các token dấu câu**
   (`. , ? ! : ; - -- ... ' '' \` ``).
2. `Bleu(4)`, `Meteor`, `Rouge`, `Cider` trên văn bản đã tokenize.
3. Các ký tự điều khiển hoặc ngắt dòng trong văn bản được đổi thành dấu cách trước khi tokenize
   (tokenizer Java đọc mỗi câu một dòng nên chúng làm lệch dòng); sau đó kiểm mỗi id ra đúng một câu.

Hiển thị `metrics_display`: không nhân 100, CIDEr chia 10. Giá trị gốc ở `metrics`.

Cách PTB tách thẻ tọa độ: `<c1,CAM_FRONT,39.2,440.0>` thành 5 token `< c1 cam_front ,39.2,440.0 >`.
Dấu phẩy giữa chữ bị tách rồi bị xóa; dấu `.` và `,` nằm trong số (`39.2,440.0`) được giữ.
Đây là hành vi của PTB gốc, không phải quy ước riêng của repo.

### 4.2 ACC

So chuỗi chính xác `prediction == reference` (không PTB, không đổi chữ hoa/thường) trên **7.525 câu** có
`acc_type` trong `test_key.jsonl`. Nhóm câu theo **mẫu câu** (thay thẻ tọa độ bằng `<OBJ>`):

| `acc_type` | số câu | đáp án |
|---|---|---|
| `yes_no` | 4.882 | `Yes.`/`No.` (mọi mẫu có GT chỉ gồm hai giá trị này, 122 mẫu) |
| `future_state` | 672 | 9 nhãn |
| `observed_status` | 672 | `Moving.`/`Stationary.` |
| `moving_status` | 354 | `Going ahead.`, `Turn left.`, `Turn right.` |
| `traffic_signs_pair` | 378 | 6 câu cố định |
| `traffic_signal` | 189 | 11 nhãn |
| `target_action` | 189 | 5 nhãn |
| `traffic_element_front` | 189 | 3 câu cố định |

Câu còn lại (9.292, đáp án tự do, tọa độ, hành vi, xác suất va chạm…) chỉ vào chỉ số ngôn ngữ.
Báo cáo gồm `overall`, `yes_no`, `labels` (bảy loại còn lại) và `by_type`. Mỗi mục có `correct`, `count`,
`acc` và `majority_baseline`: độ chính xác nếu với mỗi mẫu câu luôn trả lời đáp án GT phổ biến nhất của mẫu đó.

### 4.3 Kiểm tra tự động

- sha256 của `test_key.jsonl` phải khớp `data/manifest.json`; sai thì dừng ("Answer key was modified").
- `scoring_identity` trong kết quả ghi phiên bản thư viện, sha256 các file scorer và jar, Java, sha256 file đáp án.
- `drivevqa_eval/data/test_key.jsonl` và `manifest.json` sinh bằng `python -m drivevqa_eval.build_key`.

## 5. Ví dụ trên một file dự đoán

Cùng một file (`json/predictions.jsonl`), để thấy khác biệt giữa hai bộ chấm:

| | BLEU-4 | METEOR | ROUGE-L | CIDEr (gốc) |
|---|---|---|---|---|
| Bộ cũ (không PTB) | 0,4900 | 0,3581 | 0,7455 | 3,376 |
| `drivevqa_eval` (PTB) | 0,4715 | 0,3494 | 0,7586 | 3,439 |

ACC 0,8367 so với baseline 0,7244 (7.525 câu).

BLEU-4 thấp hơn chủ yếu vì hệ số phạt độ dài (0,844 xuống 0,807; PTB tách tham chiếu thành nhiều token
hơn dự đoán), độ chính xác trung bình hình học của n-gram thực ra tăng nhẹ (0,580 lên 0,585).
Trên các câu văn bản thường, PTB cho BLEU-4 cao hơn (0,527 lên 0,546); trên 1.403 câu có thẻ tọa độ nó thấp
hơn (0,411 xuống 0,367). METEOR thấp hơn ở cả hai nhóm; jar METEOR đã tự chuẩn hóa dấu câu (`-norm`),
nên PTB chỉ thêm việc bỏ token dấu câu.

## 6. Bộ chấm cũ và rào chắn

`internvl_benchmark/scoring.py` (`score_rows`): chuỗi thô, không PTB, không ACC, nhân 100 mọi chỉ số.
32 file hiện dùng nó (danh sách trong `tests/test_scorer_guard.py`); các báo cáo của những package đó
vẫn tính bằng bộ cũ, nên khi cần số theo giao thức mới hãy chấm lại file `predictions.jsonl` của chúng
bằng `drivevqa_eval`. `tests/test_scorer_guard.py` báo lỗi nếu file nào ngoài danh sách đó import
`internvl_benchmark.scoring` hoặc `internvl_benchmark.report`.

## 7. Thư mục nên đọc, theo thứ tự

| # | Đường dẫn | Để hiểu |
|---|---|---|
| 1 | `drivevqa_eval/` (`README.md`, `score.py`, `build_key.py`, `data/manifest.json`) | bộ chấm hiện hành: PTB, ACC, kiểm đầu vào |
| 2 | `docs/evaluation.md` | quy ước dùng bộ chấm và rào chắn |
| 3 | `tests/test_drivevqa_eval.py`, `tests/test_scorer_guard.py` | hành vi được kiểm: khớp `COCOEvalCap`, ký tự ngắt dòng, ACC |
| 4 | `internvl_topk_benchmark/` (`config.py`, `generation.py`, `reporting.py`) | cách sinh tự dừng và ghi hàng predictions |
| 5 | `internvl_benchmark/` (`inputs.py`, `artifacts.py`, `config.py`, `scoring.py`, `worker.py`) | prompt, dữ liệu ghim, bộ chấm cũ, và benchmark thời gian có `quota` |
| 6 | `docs/internvl2_5_2b_benchmark.md` | benchmark thời gian Base/Top-K (sinh có ràng buộc độ dài, không phải chất lượng) |
| 7 | `docs/internvl_attention_topk.md`, `docs/internvl_lora.md` | mô hình sau LoRA và benchmark Top-K theo attention |
| 8 | `json/` | ví dụ file predictions (15 file) để chạy thử bộ chấm |

## 8. Chưa kiểm hoặc giới hạn

- Adapter LoRA của từng lần chạy: các pipeline ghi commit adapter trong export của chúng; các file trong
  `json/` không ghi cấu hình hay adapter, nên không rõ chúng ứng với cấu hình nào.
- Mô tả sinh ở mục 3 đã kiểm cho `internvl_topk_benchmark/`; các package khác tự định nghĩa cấu hình sinh,
  chỉ giống ở dạng hàng predictions.
- DriveLM gốc dùng thư viện `language_evaluation`; tôi đọc bản 0.1.0 và chưa kiểm xem DriveLM có ghim
  phiên bản khác không. DriveLM chỉ lấy BLEU, ROUGE_L, CIDEr, không lấy METEOR.
- Nguyên nhân điểm BLEU-4 của nhóm câu có thẻ tọa độ giảm khi qua PTB (0,411 xuống 0,367) chưa được tách riêng.
