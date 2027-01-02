# Repo Visualize-DriveLMMo1 đang làm gì

Ngày 2027-01-02, nhánh `drivelmm-o1`, commit `f34e559`. Các bảng số được tính lại từ file kết quả gốc. Không chạy lại GPU và không gọi API; phần nào chỉ dựa vào ghi chú cũ thì có ghi rõ.

## 1. Tóm tắt

Repo này là **bộ thí nghiệm cắt token ảnh cho DriveLMM-o1** (InternVL2.5-8B + LoRA). Mỗi câu hỏi có 6 ảnh camera, tức 1.536 token ảnh. Repo giữ lại khoảng 5–10% số token đó, rồi đo ba thứ:

1. **Chất lượng:** ACC trên 2.391 câu trắc nghiệm, và điểm LLM judge.
2. **Tốc độ:** thời gian prefill, decode, FLOPs, KV cache trên RTX 4090.
3. **Cách chọn token nào tốt hơn:** so các baseline đã công bố với các cách xếp hạng bằng attention của chính model.

Dữ liệu là toàn bộ tập test: 4.634 câu trên 539 frame, 10 loại câu hỏi.

**Kết luận chính từ số liệu hiện có**

- Cắt khoảng 90% không làm giảm ACC thấy rõ: 6 run giữ 153 token và `prune2drive_109` đều không khác base quá mức nhiễu. Nhưng judge cho thấy FastV và HAWK thấp hơn base khoảng 5 điểm, nên ACC không phản ánh hết.
- Ở 76 token, kết quả phụ thuộc cách chọn. Prune2Drive, MVPruner và PruneSID giữ được ACC; FastV, `div_76` và ba trong bốn cách dùng attention trung bình trên câu hỏi giảm khoảng 2–3,4 điểm.
- Prefill giảm từ 188 ms xuống 44–54 ms (nhanh hơn 3,5–4,3 lần). Decode chỉ nhanh hơn khoảng 1,1 lần.
- ACC và judge 100 câu chỉ tách được nhóm tốt với nhóm kém, **không đủ để xếp hạng các phương pháp đứng gần nhau** (mục 5).
- Repo **chưa có phương pháp riêng và chưa có router**. Nó đang ở bước chuẩn bị: có baseline, có thước đo, và đang tìm cách xếp hạng token làm target.

## 2. Cấu trúc

```
ảnh 6 camera
  -> [Part A, Kaggle T4]  ViT + mlp1 -> cache fp16 [539 frame, 1536 token, 4096]
  -> [chọn token]         trước LLM, hoặc ở giữa LLM
  -> [Part B, RTX 4090]   LLM 32 layer sinh câu trả lời -> predictions.jsonl
       |-> ACC offline        -> acc.json
       |-> LLM judge          -> results/judge/...
  -> [đo riêng]           latency, FLOPs, KV cache -> summary.json
```

| Package | Việc nó làm | File chính |
|---|---|---|
| `drivelmm_o1` | Nền: dữ liệu, prompt, nạp model và gộp LoRA, cache ảnh, chạy base, xuất attention, judge | [drivelmm_o1/runner.py:68](../../drivelmm_o1/runner.py#L68), [drivelmm_o1/judge.py:516](../../drivelmm_o1/judge.py#L516) |
| `drivelmm_o1_prune` | MVPruner, FastV, và **bộ máy cắt token** mà các package sau dùng lại | [drivelmm_o1_prune/engine.py:201](../../drivelmm_o1_prune/engine.py#L201) |
| `drivelmm_o1_select` | Mọi cách chọn token còn lại: Sum32, QCTS, diversity, Prune2Drive, HAWK, PruneSID | [drivelmm_o1_select/config.py:65](../../drivelmm_o1_select/config.py#L65), [drivelmm_o1_select/runner.py:77](../../drivelmm_o1_select/runner.py#L77) |
| `drivelmm_o1_efficiency` | Đo latency; phương pháp mới chỉ cần đăng ký một adapter | [drivelmm_o1_efficiency/runner.py:60](../../drivelmm_o1_efficiency/runner.py#L60), [drivelmm_o1_efficiency/adapters.py:142](../../drivelmm_o1_efficiency/adapters.py#L142) |

Phần phụ trợ:

- `scripts/rtx_4090/submit_*.sh`: mỗi file là một job trọn gói (clone repo, tải checkpoint và cache, chọn token, sinh, tính ACC).
- `scripts/colab_*.sh`, `vm_backup.py`, `restore_run.py`: chạy base trên Colab L4 và khôi phục khi mất runtime.
- `notebooks/`: tạo cache ảnh và vẽ attention theo layer trên Kaggle.

## 3. Đường đi của một câu hỏi

1. **Đọc dữ liệu.** [drivelmm_o1/data.py:28](../../drivelmm_o1/data.py#L28) đọc 4.634 câu và kiểm sha256. Trắc nghiệm là các câu có đuôi id 2, 3, 4, 5, 8 ([drivelmm_o1/data.py:15](../../drivelmm_o1/data.py#L15)).
2. **Tạo prompt.** Câu chỉ dẫn + `<image>` + câu hỏi ([drivelmm_o1/prompt.py:12](../../drivelmm_o1/prompt.py#L12)). `<image>` được thay bằng một khối liền 1.536 token; token thứ `i` thuộc camera `i // 256`.
3. **Lấy đặc trưng ảnh.** [drivelmm_o1/runner.py:52](../../drivelmm_o1/runner.py#L52) đọc `[1536, 4096]` từ cache, không chạy lại ViT.
4. **Tìm vị trí.** [drivelmm_o1_prune/positions.py:19](../../drivelmm_o1_prune/positions.py#L19) trả về vị trí token ảnh, toàn bộ câu hỏi, và token cuối của prompt.
5. **Cắt.** [drivelmm_o1_prune/engine.py:154](../../drivelmm_o1_prune/engine.py#L154) bỏ token không được chọn trước layer đã định. Token còn lại **giữ nguyên vị trí RoPE gốc**, và mỗi layer có KV cache với độ dài riêng ([drivelmm_o1_prune/engine.py:90](../../drivelmm_o1_prune/engine.py#L90)).
6. **Sinh câu trả lời.** bf16, greedy, tối đa 2.000 token ([drivelmm_o1_prune/config.py:24](../../drivelmm_o1_prune/config.py#L24)). Mọi câu trong cả 26 run đều dừng bằng EOS, không câu nào bị cắt ngang.
7. **Lưu.** `predictions.jsonl` (câu trả lời) và `stages.jsonl` (token đã giữ). Run bị ngắt sẽ chạy tiếp, và `run.json` chặn việc trộn hai cấu hình ([drivelmm_o1_prune/runner.py:65](../../drivelmm_o1_prune/runner.py#L65)).
8. **Chấm.** ACC dùng đúng luật của MVPruner trên mọi câu trắc nghiệm ([drivelmm_o1_prune/acc.py:15](../../drivelmm_o1_prune/acc.py#L15)). Judge gửi câu hỏi, đáp án chuẩn và câu trả lời cho LLM; LLM cho điểm 12 tiêu chí và một điểm tổng ([drivelmm_o1/judge_prompt.py:268](../../drivelmm_o1/judge_prompt.py#L268)).

## 4. Các phương pháp

Layer đánh số từ 0. "Cắt trước layer 0" nghĩa là LLM không hề thấy token bị bỏ.

### 4.1 Baseline đã công bố

| Phương pháp | Chọn token bằng gì | Cắt trước layer | Phụ thuộc câu hỏi |
|---|---|---|---|
| **MVPruner** | Bước 1: chia token cho camera theo độ đa dạng, rồi chọn token vừa liên quan câu hỏi vừa khác nhau. Bước 2: theo attention của câu hỏi ở layer 15 | 0 và 16 | Có |
| **FastV** | Attention của token cuối prompt ở layer 1, lấy top-k | 2 | Có |
| **Prune2Drive** | Trong mỗi camera, lần lượt lấy token xa nhất so với các token đã chọn. Số token mỗi camera cố định, camera trước nhiều nhất | 1 | Không |
| **HAWK** | Độ khớp query/key của layer 0 giữa chữ và ảnh, có trọng số cho từng head | 0 | Có |
| **PruneSID (Dyn)** | Nhóm token bằng PCA, bỏ token trùng trong nhóm. Ảnh đa dạng hơn được nhiều token hơn | 0 | Không |

Code: [drivelmm_o1_prune/selection.py:67](../../drivelmm_o1_prune/selection.py#L67), [drivelmm_o1_prune/selection.py:119](../../drivelmm_o1_prune/selection.py#L119), [drivelmm_o1_prune/selection.py:147](../../drivelmm_o1_prune/selection.py#L147), [drivelmm_o1_select/tfps.py:21](../../drivelmm_o1_select/tfps.py#L21), [drivelmm_o1_select/hawk.py:40](../../drivelmm_o1_select/hawk.py#L40), [drivelmm_o1_select/prunesid.py:75](../../drivelmm_o1_select/prunesid.py#L75).

Khác với bản gốc, theo ghi chú trong code:

- **MVPruner:** dùng toàn bộ câu hỏi, còn code gốc chỉ lấy phần cuối ở 1.993 câu ([drivelmm_o1_prune/positions.py:12](../../drivelmm_o1_prune/positions.py#L12)). Giữ vị trí gốc, còn code gốc đánh số lại sau bước 2 ([drivelmm_o1_prune/engine.py:22](../../drivelmm_o1_prune/engine.py#L22)).
- **Prune2Drive:** tỉ lệ camera lấy từ một dòng bị comment trong file tác giả đăng trên GitHub, không tìm lại bằng TPE ([drivelmm_o1_select/config.py:16](../../drivelmm_o1_select/config.py#L16)).
- **HAWK:** tác giả không công bố trọng số cho model này, nên repo tự đo trên 1.500 câu train bằng mức tăng loss khi che ảnh khỏi từng head ([drivelmm_o1_select/hawk_weights.py:142](../../drivelmm_o1_select/hawk_weights.py#L142)).
- **PruneSID:** phần số token theo từng ảnh được viết từ công thức, vì code công bố không có ([drivelmm_o1_select/prunesid.py:26](../../drivelmm_o1_select/prunesid.py#L26)).

### 4.2 Các cách xếp hạng dùng để tìm target

Nhóm này chạy **model đầy đủ 1.536 token trước** để lấy attention, rồi mới chọn 76 token và cắt trước layer 0. Vì vậy chúng trả lời câu "token nào đáng giữ", không phải cách tăng tốc dùng ngay được; repo cũng không đo latency cho chúng.

| Cấu hình | Cách xếp hạng | Attention lấy từ |
|---|---|---|
| `sum32_76` | Cộng attention của cả 32 layer | Token cuối prompt |
| `sum32_mean_q_76` / `_qa_76` | Như trên | Trung bình câu hỏi / câu hỏi + các lựa chọn |
| `qcts_76` | Chỉ dùng một layer: layer có attention khác nhất so với câu hỏi chung "What is shown in these images?" | Token cuối prompt |
| `qcts_mean_q_76` / `_qa_76` | Như trên | Trung bình câu hỏi / câu hỏi + các lựa chọn |
| `qcts_mean_q_57_div19` | 57 token tốt nhất + 19 token khác biệt nhất | Trung bình câu hỏi |

Code: [drivelmm_o1_select/scores.py:30](../../drivelmm_o1_select/scores.py#L30), [drivelmm_o1_select/scores.py:45](../../drivelmm_o1_select/scores.py#L45), [drivelmm_o1_select/question_mean.py:34](../../drivelmm_o1_select/question_mean.py#L34), [drivelmm_o1_select/diversity.py:30](../../drivelmm_o1_select/diversity.py#L30).

QCTS chọn layer rất khác nhau tùy query. Với token cuối, 2.650/4.634 câu chọn layer 3. Với trung bình câu hỏi, 4.057 câu chọn layer 11 hoặc 12.

### 4.3 Các phép thử đối chứng

| Cấu hình | Để trả lời câu hỏi |
|---|---|
| `div_76`, `div_raw_76` | Chỉ cần token đa dạng, không cần câu hỏi, có đủ không? |
| `tfps_pre_76` | Prune2Drive còn tốt không nếu chọn trên đặc trưng ảnh, trước LLM? |
| `prune2drive_76_pre` | Dùng đúng token của `prune2drive_76` nhưng cắt trước LLM thì sao? |
| `hawk_*` và `hawk_all_*` | Trọng số head đo ở layer 0 hay ở mọi layer có khác nhau không? |

## 5. Kết quả

### 5.1 ACC (2.391 câu trắc nghiệm)

Khoảng trong ngoặc là bootstrap 95% của chênh lệch theo từng cặp câu. **Đậm**: khoảng này không chứa 0. Có 25 phép so và chưa hiệu chỉnh cho so sánh nhiều lần, nên các trường hợp sát 0 chưa chắc chắn.

| Run | Token TB mỗi layer | ACC (%) | So với base |
|---|---|---|---|
| `sum32_76` | 76,0 | 62,90 | +1,46 [−0,46; 3,30] |
| `prunesid_dyn_153` | 153,0 | 62,65 | +1,21 [−0,71; 3,05] |
| `prune2drive_30` | 77,1 | 62,15 | +0,71 [−1,21; 2,55] |
| `prune2drive_153` | 196,2 | 62,07 | +0,63 [−1,30; 2,38] |
| `mvpruner_153` | 153,5 | 61,86 | +0,42 [−1,30; 2,17] |
| `fastv_153` | 239,4 | 61,82 | +0,38 [−1,46; 2,18] |
| `prune2drive_109` | 153,6 | 61,69 | +0,25 [−1,51; 2,05] |
| `prune2drive_76` | 121,6 | 61,56 | +0,13 [−1,80; 1,97] |
| `mvpruner_76` | 77,0 | 61,52 | +0,08 [−1,71; 1,76] |
| `base` | 1536,0 | 61,44 | – |
| `prune2drive_76_pre` | 76,0 | 61,31 | −0,13 [−2,05; 1,71] |
| `prunesid_dyn_76` | 76,0 | 61,23 | −0,21 [−2,05; 1,76] |
| `tfps_pre_76` | 76,0 | 61,19 | −0,25 [−2,13; 1,59] |
| `hawk_153` | 153,0 | 60,98 | −0,46 [−2,22; 1,38] |
| `hawk_all_153` | 153,0 | 60,94 | −0,50 [−2,43; 1,30] |
| `div_raw_76` | 76,0 | 60,85 | −0,59 [−2,55; 1,38] |
| `qcts_76` | 76,0 | 60,43 | −1,00 [−2,97; 1,00] |
| `qcts_mean_q_76` | 76,0 | 59,72 | −1,71 [−3,55; 0,17] |
| `hawk_all_76` | 76,0 | 59,72 | −1,71 [−3,72; 0,21] |
| `qcts_mean_q_57_div19` | 76,0 | 59,64 | **−1,80 [−3,68; −0,04]** |
| `hawk_76` | 76,0 | 59,51 | −1,92 [−3,93; 0,04] |
| `qcts_mean_qa_76` | 76,0 | 59,35 | **−2,09 [−3,89; −0,33]** |
| `sum32_mean_q_76` | 76,0 | 59,31 | **−2,13 [−3,89; −0,29]** |
| `fastv_76` | 167,2 | 58,80 | **−2,63 [−4,69; −0,67]** |
| `div_76` | 76,0 | 58,47 | **−2,97 [−4,81; −1,13]** |
| `sum32_mean_qa_76` | 76,0 | 58,05 | **−3,39 [−5,23; −1,59]** |

- Cả 25 `acc.json` đều khớp khi tính lại từ câu trả lời gốc.
- Base chạy trên Colab L4, các run cắt token chạy trên RTX 4090. MVPruner và FastV dùng batch 4, các run còn lại batch 8.
- `sum32_76` có ACC cao nhất, nhưng cả mức tăng ACC lẫn mức giảm judge (3,2 điểm) đều nằm trong nhiễu. Chưa đủ để kết luận nó tốt hơn.

### 5.2 Judge Nemotron (100 câu cố định)

"So với base" tính trên các câu cả hai cùng có điểm.

| Run | Số câu | Điểm tổng | So với base |
|---|---|---|---|
| `prune2drive_76` | 100 | 53,0 | +0,3 [−5,3; 5,6] |
| `base` | 100 | 52,7 | – |
| `prune2drive_153` | 99 | 52,7 | −0,2 [−4,0; 3,7] |
| `prune2drive_76_pre` | 99 | 52,4 | −0,3 [−5,4; 4,8] |
| `prunesid_dyn_153` | 100 | 52,4 | −0,3 [−5,1; 4,2] |
| `mvpruner_153` | 100 | 51,7 | −1,1 [−5,2; 3,0] |
| `prune2drive_109` | 100 | 51,1 | −1,7 [−6,5; 2,9] |
| `prune2drive_30` | 99 | 50,8 | −1,9 [−7,9; 3,9] |
| `mvpruner_76` | 100 | 50,8 | −2,0 [−6,8; 2,8] |
| `sum32_76` | 99 | 49,7 | −3,1 [−8,4; 2,3] |
| `qcts_mean_q_57_div19` | 100 | 49,3 | −3,4 [−9,0; 1,9] |
| `tfps_pre_76` | 100 | 49,3 | −3,4 [−8,8; 1,7] |
| `sum32_mean_q_76` | 99 | 49,4 | −3,7 [−8,5; 0,8] |
| `prunesid_dyn_76` | 99 | 48,9 | −3,8 [−8,9; 1,2] |
| `qcts_mean_qa_76 (chấm lại)` | 100 | 48,4 | −4,4 [−9,2; 0,3] |
| `qcts_mean_qa_76` | 100 | 48,0 | **−4,8 [−9,4; −0,4]** |
| `fastv_153` | 100 | 47,8 | **−4,9 [−9,4; −0,4]** |
| `qcts_mean_q_76` | 99 | 47,9 | **−5,1 [−10,0; −0,2]** |
| `div_raw_76` | 100 | 47,6 | **−5,1 [−10,4; −0,1]** |
| `hawk_all_76` | 100 | 47,4 | −5,4 [−10,9; 0,2] |
| `hawk_153` | 100 | 47,3 | −5,5 [−11,2; 0,4] |
| `hawk_all_153` | 99 | 47,2 | **−5,9 [−11,0; −0,7]** |
| `hawk_76` | 100 | 46,9 | −5,9 [−11,6; 0,2] |
| `fastv_76` | 100 | 46,8 | **−6,0 [−11,0; −0,9]** |
| `sum32_mean_qa_76` | 100 | 45,6 | **−7,2 [−12,0; −2,2]** |
| `div_76` | 98 | 45,6 | **−7,5 [−12,9; −2,1]** |
| `qcts_76` | 99 | 45,2 | **−7,8 [−13,4; −2,6]** |

Độ phân giải của thước đo này:

- Chấm lại **cùng một bộ câu trả lời** (`qcts_mean_qa_76`), điểm trung bình chỉ đổi +0,4 điểm, nhưng từng câu lệch trung bình 4,8 điểm.
- Khoảng tin cậy khi so hai phương pháp rộng khoảng ±5 điểm. Chênh lệch nhỏ hơn mức đó thì 100 câu không phân biệt được.

| So sánh | Số câu | Chênh lệch |
|---|---|---|
| `hawk_all_153` trừ `hawk_153` | 99 | −0,1 [−5,0; 4,9] |
| `hawk_all_76` trừ `hawk_76` | 100 | +0,5 [−3,3; 4,5] |
| `prunesid_dyn_153` trừ `fastv_153` | 100 | +4,6 [−0,1; 9,2] |
| `mvpruner_153` trừ `fastv_153` | 100 | +3,8 [−0,5; 8,4] |
| `prune2drive_109` trừ `mvpruner_153` | 100 | −0,6 [−5,3; 4,2] |
| `prune2drive_30` trừ `mvpruner_76` | 99 | +0,1 [−5,2; 5,5] |
| `qcts_mean_q_57_div19` trừ `qcts_mean_q_76` | 99 | +1,5 [−2,9; 5,9] |
| `sum32_mean_q_76` trừ `qcts_mean_q_76` | 98 | +1,2 [−2,8; 5,6] |
| `prune2drive_76` trừ `qcts_76` | 99 | **+7,5 [2,5; 12,6]** |
| `prune2drive_76` trừ `sum32_76` | 99 | +3,4 [−2,0; 8,6] |

### 5.3 Judge gpt-4o-mini (đủ 4.634 câu)

| Run | Điểm tổng | So với base |
|---|---|---|
| `base` | 75,02 | – |
| `mvpruner_153` | 73,94 | **−1,08 [−1,63; −0,54]** |

Đây là phép so chất lượng chắc nhất hiện có: MVPruner 153 thấp hơn base khoảng 1 điểm và khoảng tin cậy không chứa 0. Hai judge khác thang điểm nên không so chéo với bảng 5.2.

### 5.4 Latency (RTX 4090, batch 1, 4.634 câu, chỉ tính LLM)

| Run | Token TB mỗi layer | Prefill (ms) | Nhanh hơn | Trong đó chọn token (ms) | Decode (ms/token) | FLOPs | KV cache (MB) |
|---|---|---|---|---|---|---|---|
| `base` | 1536,0 | 188,48 | 1,00x | 0,00 | 21,22 | 100,0% | 213,2 |
| `mvpruner_153` | 153,5 | 46,73 | 4,03x | 5,81 | 18,67 | 18,1% | 40,4 |
| `fastv_153` | 239,4 | 51,71 | 3,64x | 0,64 | 18,95 | 23,1% | 51,2 |
| `prune2drive_153` | 196,2 | 49,53 | 3,80x | 2,30 | 18,93 | 20,6% | 45,8 |
| `prune2drive_109` | 153,6 | 44,27 | 4,26x | 1,83 | 18,80 | 18,2% | 40,4 |
| `hawk_all_153` * | 153,0 | 44,19 | 4,27x | 1,51 | 19,48 | – | 40,4 |
| `prunesid_dyn_153` * | 153,0 | 54,40 | 3,46x | 11,92 | 18,98 | – | 40,4 |

- Hai dòng có dấu * lấy từ ghi chú của lần chạy ngày 29/12. Folder gốc đã bị xóa, nên không kiểm lại được và không có trung vị.
- Thời gian chọn token nằm trong prefill. PruneSID có prefill chậm nhất trong nhóm vì riêng bước chọn mất khoảng 12 ms.
- ViT không nằm trong số đo, nên mức tăng tốc của cả hệ thống sẽ thấp hơn.

### 5.5 Trọng số head của HAWK

| Cách đo | Tương quan giữa hai nửa dữ liệu | Khoảng trọng số |
|---|---|---|
| Che ở layer 0 | 0,092 | 0,017–0,040 |
| Che ở mọi layer | 0,991 | 0,002–0,055 |

Trọng số đo ở layer 0 gần như là nhiễu, còn đo ở mọi layer thì rất ổn định. Dù vậy, điểm của hai bản không khác nhau quá mức nhiễu.

## 6. Chỗ lệch tìm thấy

Chỉ báo lại, chưa sửa gì.

1. **Dashboard ghép hai bản HAWK.** `result-repo` lấy điểm judge từ `hawk_153` nhưng latency từ `hawk_all_153`. File `SOURCES.md` có ghi điều này, nhưng ghi chú trước đó chốt `hawk_all` là dòng chính. Ảnh hưởng nhỏ: trên cùng các câu, 46,72 so với 46,90 (153 token) và 47,20 so với 46,83 (76 token).
2. **README thiếu phần nền.** Không có chỗ nào nhắc tới `drivelmm_o1_prune generate`, package `drivelmm_o1_efficiency`, `submit_prune_quality.sh` hay `submit_efficiency.sh`. Người mới đọc README sẽ không biết cách chạy MVPruner, FastV hoặc đo latency của base.
3. **Phiên bản tokenizers lệch.** `requirements.txt` ghi 0.20.3, còn cả 16 script 4090 có cài thư viện đều dùng 0.20.4 ([requirements.txt:4](../../requirements.txt#L4), [scripts/rtx_4090/submit_prune_quality.sh:54](../../scripts/rtx_4090/submit_prune_quality.sh#L54)). Chưa thấy dấu hiệu nó làm sai kết quả.
4. **Nhãn "90%" không cùng nghĩa.** Mức này là trung bình theo layer với MVPruner (153,5) và Prune2Drive 109 (153,6), nhưng FastV 153 thực tế trung bình 239,4 token mỗi layer. Dashboard ghi rõ điều này cho bảng DriveLM, chưa ghi cho bảng o1.
5. **Thiếu file trên máy.** Bốn run MVPruner/FastV không có `stages.jsonl` ở `D:/AD/output`, nên không kiểm lại được token đã giữ. Số token của chúng trong báo cáo lấy từ cấu hình; với bản 153, nó khớp số đo trong file latency.
6. **Ghi chú cũ đã lỗi thời.** Ghi chú nói gpt-4o-mini mới chấm đủ cho base; thực tế `mvpruner_153` cũng đã chấm đủ 4.634 câu.
7. **Một test đã cũ.** `test_submit_script_is_valid_bash_with_the_server_rules` vẫn tìm dòng `trap 'rm -rf ...'`, nhưng commit `caf4fb7` (24/12) đã đổi sang hàm [scripts/rtx_4090/submit_efficiency.sh:34](../../scripts/rtx_4090/submit_efficiency.sh#L34). Script vẫn dọn thư mục tạm đúng; chỉ test chưa được cập nhật.
8. **Thiếu khai báo `matplotlib`.** `attention_report.py` cần nó ([drivelmm_o1/attention_report.py:146](../../drivelmm_o1/attention_report.py#L146)) nhưng `requirements.txt` và `requirements-dev.txt` không có, nên cài theo README rồi chạy `pytest` sẽ lỗi 2 test.

Mười một điểm tổng Nemotron của bảng chính trên dashboard đều khớp khi tính lại trên 98 câu chung.

**Test:** chạy đủ bộ `pytest` trên CPU với `.venv313`: 364 qua, 3 lỗi, không có test bị bỏ qua. Ba lỗi gồm một test cũ (mục 7) và hai test vẽ hình của `test_attention_report.py` do thiếu `matplotlib` (mục 8). Hai test vẽ hình này qua khi chạy ở môi trường có `matplotlib`. Không lỗi nào nằm ở phần chọn token, cắt token hay chấm điểm.

## 7. Tiến trình và việc còn mở

| Ngày | Việc | Rút ra |
|---|---|---|
| 19–20/12 | Chạy base, xuất attention, dựng judge theo MVPruner | ACC base 61,44; judge gpt-4o-mini 75,02 |
| 23/12 | Chuyển MVPruner, FastV và bộ đo latency từ repo 2B | 153 token giữ được ACC, prefill nhanh khoảng 4 lần |
| 24–25/12 | Sum32, QCTS, Prune2Drive | Ở 76 token, Prune2Drive hơn QCTS (token cuối) trên judge; lưu ý nó cho layer 0 thấy đủ 1.536 token |
| 25–26/12 | Đổi query sang trung bình câu hỏi | ACC không tăng; `mean_q` được chọn làm gốc cho các thử nghiệm sau |
| 26–27/12 | Thêm token đa dạng; Prune2Drive 109/30 | Chỉ dùng token đa dạng (`div_76`) thì kém; 57 + 19 chưa khác rõ với QCTS |
| 28–30/12 | PruneSID, HAWK, latency của cả hai | PruneSID ngang nhóm tốt; HAWK ngang FastV |

**Còn mở**

- **Target xếp hạng token cho router trên o1:** chưa chốt. Ý tưởng gần nhất là thử từng layer ở giữa, mới ở mức trao đổi, chưa có code trong nhánh này.
- **Judge gpt-4o-mini đủ 4.634 câu** mới có cho base và `mvpruner_153`. Các phương pháp khác chưa có phép so đủ mạnh.
- **Latency ở mức 76 token** chưa đo cho phương pháp nào trên 8B.
