# Hướng dẫn setup các phương pháp (Kaggle)

Mỗi phương pháp có một file riêng, cùng cấu trúc để có thể kiểm tra đúng sai so với paper:
1. **Thuật toán**: từng bước kèm số mục / phương trình của paper, công thức đúng như code, vị trí trong code.
2. **Tham số và nguồn**: mỗi giá trị lấy từ paper, code gốc, team hay là lựa chọn của nhóm.
3. **Khác với paper**: từng điểm lệch và lý do.
4. **Kiểm chứng**: test nào kiểm tra bước nào.
5. **Setup và chạy** trên Kaggle.

Ghi chú lịch sử thiết kế nằm ở [`docs/internvl_driving_pruners.md`](../internvl_driving_pruners.md).

| Phương pháp | File | Notebook | Trạng thái |
|---|---|---|---|
| Prune2Drive (tìm tỉ lệ TPE + benchmark) | [prune2drive.md](prune2drive.md) | `kaggle_internvl_prune2drive_tpe.ipynb`, `kaggle_internvl_driving_pruners_benchmark.ipynb` | TPE chuyển sang `test_llama.json[500:1000]` của Prune2Drive (ACC = ký tự đầu output trên câu 1 chữ cái, 1024 token) ngày 2026-12-25: cần chạy smoke rồi chạy đủ trên Kaggle; benchmark chưa |
| MAP direct pruning (Sum24 / MAP-QCTS / MAP-QCTS + diversity) | [map_direct_ablation.md](map_direct_ablation.md) | `kaggle_internvl_direct_pruning.ipynb` | Đang chạy trên Kaggle |
| MAP có predictor (train predictor + benchmark) | [map_predictor.md](map_predictor.md) | `kaggle_internvl_map_train.ipynb`, notebook benchmark | Chưa chạy trên Kaggle |
| MVPruner | [mvpruner.md](mvpruner.md) | notebook benchmark | Chưa chạy trên Kaggle |
| HAWK (đo trọng số head + benchmark) | [hawk.md](hawk.md) | `kaggle_internvl_hawk_head_ablation.ipynb`, `kaggle_internvl_hawk_benchmark.ipynb` | Chưa chạy trên Kaggle |
| PruneSID-Dyn (chọn token chỉ theo ảnh, cách làm của nhánh 8B) | [prunesid.md](prunesid.md) | `kaggle_internvl_prunesid_benchmark.ipynb` | Chưa chạy trên Kaggle |

## Phần chung cho mọi notebook

**Code.** Mọi notebook pull nhánh `duong-ablation` của `https://github.com/huyvanzzz/Log_Metrics.git` ở Cell 1.
Push code trước khi chạy. Nếu Cell 1 báo "Restart kernel", restart rồi chạy lại Cell 1.

**Kaggle Settings.** Bật **Internet**, Accelerator **GPU T4 x2**.

**Input cần gắn (Add Input).**
- **Projected cache** của InternVL2.5-2B sau LoRA. Bản all-split (4,072 frame, train + val + test) là dataset
  `internvl-cache-connector`. Bản này dùng được cho mọi notebook; notebook cần câu train/val (TPE, MAP train, HAWK)
  **bắt buộc** dùng bản all-split. Chỉ gắn **một** cache: gắn hai cache sẽ báo "Found 2 complete projected caches"
  (khi đó ghi rõ `PROJECTED_CACHE_INPUT`).
- **Model**: hoặc thư mục model đã merge (`MERGED_MODEL_INPUT`), hoặc để notebook tải adapter LoRA từ Hugging
  Face (`ADAPTER_REPO`, `ADAPTER_REVISION`). Repo private thì tạo secret `HF_TOKEN` (Add-ons → Secrets).
- Dữ liệu câu hỏi (`huyvanzzz/prepared_data`, revision đã ghim) notebook tự tải, nên cần Internet.

**Cell 2** của mọi notebook có cùng khối đầu vào:
```python
PROJECTED_CACHE_INPUT = '/kaggle/input/...'   # thư mục có manifest.json của cache
MERGED_MODEL_INPUT = ''                       # hoặc đường dẫn model merge
ADAPTER_REPO = '...'                          # nếu không có model merge
ADAPTER_REVISION = 'main'
BATCH_SIZE = 8                                # mỗi GPU
```

**Smoke trước, chạy đủ sau.** Chạy interactive với tập nhỏ (`LIMIT` / `SMOKE_ROWS = 200`) để bắt lỗi đường dẫn,
rồi mới chạy đủ bằng **Save Version → Save & Run All**. Smoke **không được chấm điểm**: `drivevqa_eval` chỉ chấm
khi đủ 16,817 câu test (bảng sẽ có `scored=False`, không có cột chỉ số). Đây là bình thường.

**Chạy qua nhiều version.** Một phiên Kaggle tối đa khoảng 12 giờ. Ở version sau: Add Input → output của version
trước, đặt `PREVIOUS_OUTPUT` = thư mục chứa `run.json` của version trước. Phần đã xong được giữ lại. Giữ nguyên
**commit** và **môi trường Kaggle** (Settings → Environment → Pin to original environment): code hoặc thư viện
đổi thì run sẽ từ chối chạy tiếp ("Package code … changed").

**Chấm điểm.** `drivevqa_eval` (bộ chấm của team): BLEU-1..4, METEOR, ROUGE-L, CIDEr (PTB COCOEvalCap) trên
16,817 câu và ACC khớp chính xác trên 7,525 câu nhãn đóng (`ACC-overall`, `ACC-yes_no`, `ACC-labels`, kèm mốc
`*-majority`). Kết quả ở bảng cuối notebook, `reports/summary.json` và file zip.

**Lỗi thường gặp.**
| Lỗi | Nguyên nhân / cách xử lý |
|---|---|
| `RuntimeError: GPU 0 failed: CUDA required` | Phiên không có GPU (Accelerator = None hoặc hết quota). Chọn GPU T4 x2, chạy lại từ Cell 1 |
| `Workers of a different job are still running` | Worker cũ chưa thoát. Chờ khoảng 30 giây rồi chạy lại cell |
| `Package code … changed` | Đã push code mới giữa hai version. Dùng lại commit cũ hoặc bắt đầu OUTPUT mới |
| `FileNotFoundError …/run.json` | Đường dẫn input thiếu thư mục con; kiểm tra bằng `glob.glob('/kaggle/input/**/run.json', recursive=True)` |
