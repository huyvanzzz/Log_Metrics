# Tạo Generation NLL cho DriveLM ở layer 17

Với mỗi QA, mô hình dùng đủ 1.536 visual token để sinh câu trả lời **một lần**. Sau đó, notebook tính xác suất của chính chuỗi token đã sinh ở tám cấu hình đầu vào. Nhờ cố định câu trả lời, ta đo được mức thay đổi NLL khi giảm số visual token mà vẫn so sánh trên cùng nội dung.

| Tập dữ liệu | Notebook Kaggle | Phạm vi cần chạy để xuất NLL | Bảng có sẵn trong repo |
| --- | --- | --- | --- |
| Train, 34.138 QA | [GT vs. generation targets](../notebooks/kaggle_router_gt_vs_generation_layer17.ipynb) | Cell 1–4 | [Train JSON](router-result/data-router-generation/router-generation-34000/router_nll.json) |
| Official test, 16.817 QA | [Official test generation NLL](../notebooks/kaggle_router_layer17_test_generation_nll.ipynb) | Cell 1–6, gồm kiểm tra kết quả | [Official test JSON](router-result/data-router-generation/router-generation-official-test/router_nll.json) |

Các số cell dưới đây tính từ 1 cho cell code đầu tiên sau phần giới thiệu. Hai notebook chạy độc lập. Có thể tạo bảng official test ngay khi có cache và attention tương ứng, kể cả khi chưa huấn luyện router.

## 1. Cách tính cho một QA

1. **Chuẩn bị prompt.** Notebook dùng conversation template và tokenizer gốc của InternVL, đưa câu hỏi cùng đặc trưng ảnh từ sáu camera vào mô hình đã gộp LoRA. Prompt đầy đủ có 1.536 vị trí ảnh. Đáp án gốc `A` vẫn nằm trong dữ liệu để đối chiếu.
2. **Sinh câu trả lời.** `run_generation` gọi mô hình với toàn bộ visual token. Mỗi dòng trong `full_answers/predictions.jsonl` có `sample_id`, `eval_id` và `generated_ids`. Khi gộp kết quả từ hai GPU, notebook kiểm tra ID và khôi phục thứ tự QA ban đầu.
3. **Cố định chuỗi cần chấm.** `attach_generated_tokens` dùng trực tiếp `generated_ids`, bỏ một EOS cuối nếu có. Nếu chuỗi còn lại rỗng, hàm dùng một token EOS để vẫn có điểm cho QA đó. Hàm nối các ID vào prompt và báo lỗi nếu tổng độ dài vượt 4.096 token.
4. **Chọn visual token.** Với mỗi QA, lấy attention từ token hợp lệ cuối cùng của prompt đến 1.536 visual token ở layer 17, trung bình qua các head. Với mỗi mức K, giữ K vị trí có điểm cao nhất trên toàn bộ sáu camera. Các token được giữ dùng vị trí RoPE gốc.
5. **Chấm bằng teacher forcing.** Ở mỗi bước, mô hình nhận các token trước đó của câu trả lời đã cố định và dự đoán token tiếp theo. Chỉ các token trả lời đóng góp vào NLL. Mô hình chấm lại cùng chuỗi ở cả tám cấu hình, kể cả cấu hình đầy đủ.

Gọi `y₁…yₘ` là chuỗi sau khi xử lý EOS, `q` là prompt và `V` là tập visual token đang dùng. NLL trung bình trên một QA được tính bằng

$$
\mathrm{NLL}(V) = -\frac{1}{m}\sum_{t=1}^{m}
\log p_\theta(y_t \mid q, V, y_{<t}).
$$

- `nll_ref` dùng đủ 1.536 visual token. Chữ `ref` chỉ cấu hình đầy đủ.
- `nll_8`, `nll_16`, `nll_32`, `nll_64`, `nll_128`, `nll_256`, `nll_512` dùng các mức K tương ứng.
- `ΔNLL(K) = nll_K − nll_ref`. Giá trị dương cho biết mô hình gán xác suất thấp hơn cho câu đã sinh sau khi giảm token. Giá trị âm cũng hợp lệ. Độ đúng so với đáp án gốc cần được đánh giá riêng bằng metric DriveLM.

Ví dụ, nếu mô hình sinh các ID `[a, b, EOS]`, cả tám cột đều lấy trung bình NLL của `a` và `b`. Với GT NLL, chuỗi được chấm lấy từ đáp án gốc. Vì cả hai loại bảng đều giữ trường `A`, hãy dùng `manifest.json` để xác định nguồn token.

## 2. Chuẩn bị Kaggle

Tạo một phiên Kaggle cho mỗi notebook, bật **Internet** và chọn **T4 ×2**. Gắn dữ liệu đã giải nén vào `/kaggle/input`. Hai nguồn được notebook official test liên kết trực tiếp là [projected cache](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector) và [prompt attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl). Riêng train yêu cầu đúng cache ghi trong manifest GT.

Chạy cell 1 để lấy mã benchmark tại revision `cc60b773698c4d95705acb7632256f105105967a`, ghi các module nhúng trong notebook và cài dependency. Nếu cell yêu cầu khởi động lại kernel sau khi cài thư viện, khởi động lại rồi chạy từ cell 1. Có thể cấu hình `HF_TOKEN` trong Kaggle Secrets nếu cần quyền tải dữ liệu hoặc model.

Cell 2 chứa đường dẫn và cấu hình. Có thể để trống các đường dẫn mà notebook tự tìm hoặc tải được. Nếu gắn nhiều phiên bản dữ liệu, hãy chỉ rõ đường dẫn. Hai notebook có cùng cấu hình đo mặc định.

| Tham số | Giá trị | Ý nghĩa |
| --- | --- | --- |
| `GENERATION_BATCH` | 4 | Số QA mỗi batch trên mỗi GPU khi sinh với đủ visual token |
| `CHUNK_ROWS` | 128 | Số QA mỗi phần NLL được lưu để chạy tiếp |
| `BATCH_SIZES` | `nll_ref=4`, `nll_8=16`, `nll_16=16`, `nll_32=16`, `nll_64=12`, `nll_128=8`, `nll_256=8`, `nll_512=6` | Số QA mỗi batch khi chấm từng cấu hình |

## 3. Train trên 34.138 QA

Mở [notebook train](../notebooks/kaggle_router_gt_vs_generation_layer17.ipynb). Bảng GT cung cấp danh sách QA, thứ tự frame và thông tin để kiểm tra mô hình, cache và attention. Notebook tạo Generation NLL trên toàn bộ tập `alpha=0.7` gồm 3.673 keyframe, trước khi chia dữ liệu để huấn luyện router.

### Cell 2 · Chọn đầu vào

| Biến | Dữ liệu cần gắn |
| --- | --- |
| `GT_NLL` | Đường dẫn đến [router_nll.json gốc](router-result/data-router-gt/router_nll.json), đặt cạnh [manifest.json](router-result/data-router-gt/manifest.json). Nếu để trống, notebook cần tìm thấy đúng một bảng có manifest bên cạnh. |
| `PROJECTED_CACHE_INPUT` | Thư mục projected cache chứa tất cả các split, có `cache_id` trùng với GT. |
| `TARGET_INPUT` | Tùy chọn. Thư mục attention train layer 17 gồm `targets.npy`, `samples.jsonl`, `manifest.json`. Gắn bản gốc để tránh tính lại. |
| `PROMPT_ATTENTION_INPUT` | Với cấu hình mặc định có chạy router, cần bản official test đầy đủ 24 layer, từ 0 đến 23, cùng base và adapter với GT. |
| `BASE_INPUT`, `PREPARED_INPUT` | Có thể để trống để notebook tải model và dữ liệu benchmark theo revision đã định. |

Nếu mục tiêu chỉ là xuất Generation NLL train, đặt hai dòng sau **ở cuối cell 2** rồi chạy đến hết cell 4. Khi `ROUTER_SOURCES` rỗng, cell 3 bỏ qua phần kiểm tra attention của official test. Khi đó chỉ cần dữ liệu train, cache đúng với GT và model.

```python
RUN_ORACLE = False
ROUTER_SOURCES = ()
```

### Cell 3 · Kiểm tra dữ liệu và dựng attention

Notebook kiểm tra `target_layers == [17]`, schema, `subset_id`, số QA, cache và checkpoint đã gộp. Nếu bỏ trống `TARGET_INPUT`, notebook dùng kết quả trong `train_attention/` nếu đã có, tìm bản đính kèm có checksum phù hợp, hoặc tính lại attention với `TARGET_BATCH = 8`. Cuối cùng, SHA-256 của `targets.npy` phải khớp `targets_sha256` trong manifest GT. Nếu sai, gắn đúng thư mục attention gốc vào `TARGET_INPUT`.

### Cell 4 · Sinh và chấm

Cell gọi `run_generation` rồi `generation_nll`, đọc lại bảng theo checksum trong `export.json` và tính các chênh lệch NLL. Khi cell hoàn tất, biến `generation_path` trỏ tới bảng train. Các cell 5–6 phục vụ so sánh oracle, huấn luyện và đánh giá router.

## 4. Official test trên 16.817 QA

Mở [notebook official test](../notebooks/kaggle_router_layer17_test_generation_nll.ipynb). Gắn hai thư mục đầu tiên trong bảng dưới đây. Nếu dùng cơ chế tự tìm dữ liệu, có thể chọn **Run All**.

| Biến trong cell 2 | Đầu vào |
| --- | --- |
| `PROJECTED_CACHE_INPUT` | Thư mục chứa `projected.npy` và `manifest.json`, đủ 189 frame test. |
| `PROMPT_ATTENTION_INPUT` | Bản prompt attention đầy đủ của 16.817 QA hoặc thư mục layer 17 đã tách gồm `attention.npy`, `samples.jsonl`, `metadata.json`, `manifest.json` và `README.md`. |
| `BASE_INPUT`, `MERGED_MODEL_INPUT` | Tùy chọn nếu đã có model cục bộ. Để trống để notebook chuẩn bị model theo thông tin của bản attention. |
| `PREPARED_INPUT`, `RAW_TEST_INPUT` | Tùy chọn cho dữ liệu đã chuẩn bị `test.jsonl` và file DriveLM gốc `multi_frame_test.json`. Notebook kiểm tra SHA-256 của file gốc. |

1. **Cell 3** tách layer 17 nếu đầu vào là bản đầy đủ, kiểm tra model và cache, rồi căn chỉnh dữ liệu test với attention. Nếu cache khác cache đo attention, notebook chỉ chấp nhận cặp official đã định sẵn và ghép theo khóa frame. Lỗi cache ở bước này cần được xử lý bằng cách chọn đúng cặp dữ liệu.
2. **Cell 4** đối chiếu từng QA với file gốc theo thứ tự `test-0` đến `test-16816`, gồm ID, split, câu hỏi, đáp án và đường dẫn sáu camera. Notebook sao chép `attention.npy` sang `targets.npy`, kiểm tra checksum và tạo `samples.jsonl` cùng manifest cho worker.
3. **Cell 5** sinh câu trả lời đầy đủ rồi chấm cùng chuỗi token ở tám cấu hình như train.
4. **Cell 6** kiểm tra số dòng, SHA-256, thông tin QA, camera và từng điểm NLL so với JSONL. Khi thành công, cell in `Verified 16817 QA in ...` và trung bình của tám cột.

## 5. Lấy kết quả và kiểm tra

Mỗi notebook đặt `OUTPUT_ROOT` trong cell 1.

| Tập | `OUTPUT_ROOT` mặc định |
| --- | --- |
| Train | `/kaggle/working/router_layer17_reference_comparison` |
| Official test | `/kaggle/working/official_test_generation_nll` |

Các đường dẫn sau tính từ `OUTPUT_ROOT`.

| File | Nội dung |
| --- | --- |
| `full_answers/predictions.jsonl` | Câu trả lời do mô hình sinh và `generated_ids` dùng để tính NLL. Trường `reference` giữ đáp án gốc. |
| `generation_targets/nll/router_nll.json` | Mảng các cặp `[QA, camera_paths]` theo thứ tự gốc. Notebook bỏ `id` khỏi QA, giữ `Q`, `A` và metadata rồi ghi tám cột NLL. |
| `generation_targets/nll/router_nll.jsonl` | Mỗi dòng chứa `id` và tám điểm NLL. |
| `generation_targets/nll/manifest.json` | Số dòng, SHA-256 của JSONL và chính sách đo, gồm `reference_source = full_generation`, `references_sha256` và `target_layers = [17]`. |
| `generation_targets/nll/export.json` | SHA-256 của `router_nll.json`. |

Để kiểm tra ngay trong Kaggle sau khi đo, chạy đoạn sau trong một cell mới. Đoạn này dùng các biến đã có trong cả hai notebook.

```python
import math

root = generation_path.parent
policy = read_json(root / 'manifest.json')['policy']
assert policy['reference_source'] == 'full_generation'
assert policy['target_layers'] == [17]
assert policy['references_sha256'] == digest(references)
assert read_json(root / 'export.json')['sha256'] == digest(generation_path)
table = read_json(generation_path)
assert len(table) == len(rows)
for i, ((qa, cameras), (original, paths)) in enumerate(zip(table, source, strict=True)):
    assert cameras == paths and qa['Q'] == original['Q'] and qa['A'] == original['A'], i
    assert all(math.isfinite(qa[key]) and qa[key] >= 0 for key in rk.COLUMNS), i
print(len(table), generation_path)
```

Trong repo, [thư mục train](router-result/data-router-generation/router-generation-34000/) có bảng JSON, manifest và checksum của bản xuất. [Thư mục official test](router-result/data-router-generation/router-generation-official-test/) chỉ có bảng JSON. Để kiểm tra lại token sinh và nguồn dữ liệu sau khi kết thúc phiên, lưu cả `full_answers/predictions.jsonl` và thư mục `generation_targets/nll/` của từng tập.

**Kiểm tra bản train trên Windows.** Git có thể chuyển LF thành CRLF khi checkout. Với bảng train trong repo, SHA-256 khớp `export.json` khi dùng LF. Chạy đoạn sau từ thư mục gốc repo để kiểm tra cả hai dạng mà vẫn giữ nguyên file trên đĩa.

```python
from pathlib import Path
import hashlib
import json

folder = Path('docs/router-result/data-router-generation/router-generation-34000')
expected = json.loads((folder / 'export.json').read_text(encoding='utf-8'))['sha256']
data = (folder / 'router_nll.json').read_bytes()
if hashlib.sha256(data).hexdigest() == expected:
    print('Khớp bản xuất gốc')
elif hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest() == expected:
    print('Khớp sau khi đổi CRLF thành LF trong bộ nhớ')
else:
    raise ValueError('Kiểm tra lại file JSON và export.json của cùng lần chạy')
```

## 6. Tiếp tục khi phiên chạy bị gián đoạn

Giữ toàn bộ `OUTPUT_ROOT`, kể cả thư mục của từng GPU. Trong cùng phiên, chạy lại các cell với cùng đầu vào và cấu hình. Worker kiểm tra checksum để dùng lại các batch sinh và các phần NLL đã ghi xong. Khi chuyển phiên Kaggle, khôi phục thư mục vào đường dẫn có quyền ghi và gắn lại đúng dữ liệu đầu vào.

Nếu gặp lỗi thiếu bộ nhớ GPU, giảm `GENERATION_BATCH` khi sinh hoặc giảm mục tương ứng trong `BATCH_SIZES` khi chấm. Khi đổi cấu hình, đặt `OUTPUT_ROOT` mới trong cell 1 rồi chạy lại để tránh xung đột với `plan.json` của lần trước.
