# Continuous RD Router E1–E7

Toàn bộ mã mới, notebook, tests và báo cáo nằm trong thư mục này. Không sửa package/notebook baseline.

Mở **[kaggle_continuous_rd_e1_e7.ipynb](kaggle_continuous_rd_e1_e7.ipynb)** trên Kaggle, bật Internet và T4 ×2.
Notebook nhúng source, baseline và official scorer đã ghim; không yêu cầu push source lên GitHub.
Xem **[IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md)** trước khi diễn giải kết quả.

## Dữ liệu Kaggle

- Generation NLL train 34,138 QA: `router_nll.json`, `manifest.json`, `export.json`, SHA chuẩn
  `ee21f865a0313a50782a46037c6b001364a29c25eca60f250a6f48d40493ca5a`.
  Bản có sẵn trong repo: `docs/router-result/data-router-generation/router-generation-34000/`.
- Projected cache all-splits đúng E1: [internvl-cache-connector](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector).
- Official generation cần [attention-internvl](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl),
  đủ 16,817 QA theo thứ tự E1; base/LoRA được tải theo revision trong manifest, hoặc trỏ local `BASE_INPUT`.
- Có thể tái sử dụng prepared CRB train folder bằng `FEATURE_INPUT`. Nó phải có `pooled.npy`,
  `pooled.json`, `dataset.npz`, `embedding.npy`, `vocab.npy`, `manifest.json`, `inputs_meta.json`.
  Đây không phải raw projected cache. QA receipt được kiểm tra/bổ sung bằng NLL gốc.
- Kaggle Secret `HF_TOKEN` nếu model yêu cầu quyền truy cập. Không nhúng token vào notebook.

Không dùng `router_nll.json` ở root repo hoặc bảng GT thay cho Generation NLL: các bảng khác SHA/protocol.
Không cần chạy VLM tạo training labels mới.

## Cách chạy

Run All để kiểm thử CPU, chuẩn bị dữ liệu, chạy validation gamma sweep, chọn checkpoint/gamma rồi đánh giá E1–E7.
Hai subprocess độc lập, mỗi GPU một model; giữ batch 64, FP32, AdamW và recipe 10 epochs của CRB E1.
Không dùng DDP/DataParallel, không tăng effective batch, không đổi sang AMP. Chạy 1 GPU cũng được.

Mặc định `SEEDS=(42,)` là pilot và `GAMMAS=(0.01,0.05,0.1,0.25,0.5,1.0)` cho cả E5/E6.
Có thể rút cùng sweep xuống `(0.05,0.1,0.5)`; đặt `(0.,0.1)` để smoke gamma=0/0.1 trên dữ liệu thật.
Final study đặt `SEEDS=(42,43,44)`. Mỗi seed đầy đủ mặc định có 15 jobs training, không phải 7:
3 baseline heads + 6 gamma E5 + 6 gamma E6. E4/E7 không train thêm.

`SELECTION='allocation'` chọn theo mean validation degradation tại targets 64/76 rồi MSE.
E1 cũng train/chọn lại theo cùng criterion. `best_mse.pt` được lưu thêm; để so legacy criterion cho tất cả,
đổi `SELECTION='legacy_mse'` trong một output mới. Không trộn hai protocol.

`RUN_OFFICIAL=False` mặc định để tránh tự khởi động 7 variants × 2 targets × 16,817 generation.
Bật sau khi có tài nguyên; hai GPU chạy hai variant/target jobs đồng thời. Mỗi job giữ model trên một GPU.
`OFFICIAL_PILOT_COUNT=128` chạy pilot pipeline chung nhưng không chấm nhãn official đầy đủ.
Pilot không được dùng chọn hyperparameter/variant. `0` chạy toàn bộ và dùng scorer DriveVQA đã ghim.
Đặt `BENCH_BATCH=1` và chạy vào output riêng để đo ảnh hưởng batching.

Output: `/kaggle/working/continuous_rd/` và `continuous_rd_results.zip`.
Để resume, gắn **nguyên thư mục output** đã giải nén, đặt `RESUME_ROOT`, giữ nguyên notebook build,
versions, seeds, gamma, recipe và dataset. Trọng số/optimizer/scheduler/RNG resume tại cuối epoch;
generation resume theo batch journal. Muốn tái dùng train features giữa phiên, lưu riêng prepared train folder;
ZIP kết quả không chứa nhiều GB frozen features/model.

## Ma trận cố định

| Experiment | Head | Utility | Search | Checkpoint |
|---|---|---|---|---|
| rd_e1 | independent_7 | 0 | K7 | rd_e1 |
| rd_e2 | monotonic_7 | 0 | K7 | rd_e2 |
| rd_e3 | log_logistic_2p | 0 | K7 | rd_e3 |
| rd_e4 | log_logistic_2p | 0 | 8…512 | rd_e3 |
| rd_e5 | independent_7 | γ | K7 | rd_e5 |
| rd_e6 | log_logistic_2p | γ | K7 | rd_e6 |
| rd_e7 | log_logistic_2p | γ | 8…512 | rd_e6 |
| rd_c1 | E1 + log-K interpolation | 0 | 8…512 | rd_e1 |

Default Utility U1 giữ signed finite differences / ΔTFLOPs. RMS từng khoảng chỉ từ train,
Huber delta=1, gamma=0 bỏ hoàn toàn cost/stats khỏi training loss path.

## Chạy local và CLI

Tại root repo Windows, các lệnh đã chạy:

```powershell
.venv/Scripts/python.exe continuous_rd_router/bootstrap.py
.venv/Scripts/python.exe continuous_rd_router/audit.py
.venv/Scripts/python.exe continuous_rd_router/build_notebook.py
.venv/Scripts/python.exe -m pytest continuous_rd_router/tests -q
.venv/Scripts/python.exe continuous_rd_router/run.py --help
```

CLI dưới đây được parser/synthetic integration kiểm tra; full-data jobs **chưa được chạy ở máy local**.
Sau setup notebook, chạy từ `SOURCE` trên Kaggle/Linux:

```bash
python run.py prepare --work /kaggle/tmp/rd_train --nll /path/router_nll.json --projected /path/cache
python run.py train --data /kaggle/tmp/rd_train --output /kaggle/working/rd_e1 --experiment rd_e1
python run.py train --data /kaggle/tmp/rd_train --output /kaggle/working/rd_e2 --experiment rd_e2
python run.py train --data /kaggle/tmp/rd_train --output /kaggle/working/rd_e3 --experiment rd_e3
python run.py train --data /kaggle/tmp/rd_train --output /kaggle/working/rd_e5 --experiment rd_e5 --gamma 0.1
python run.py train --data /kaggle/tmp/rd_train --output /kaggle/working/rd_e6 --experiment rd_e6 --gamma 0.1
python run.py select --runs /kaggle/working/rd_e1 /kaggle/working/rd_e2 /kaggle/working/rd_e3 /kaggle/working/rd_e5 /kaggle/working/rd_e6 --output /kaggle/working/selection.json
python run.py evaluate --data /kaggle/tmp/rd_train --selection /kaggle/working/selection.json --output /kaggle/working/offline --targets 64 76 153
python run.py prepare-official --work /kaggle/tmp/rd_official --trained-inputs /kaggle/tmp/rd_train --projected /path/cache --attention /path/attention
python run.py route --work /kaggle/tmp/rd_official --selection /kaggle/working/selection.json --offline /kaggle/working/offline --output /kaggle/working/rd_e7_k64 --experiment rd_e7 --target 64
python run.py generate --work /kaggle/tmp/rd_official --output /kaggle/working/rd_e7_k64 --batch-size 8
python run.py score --output /kaggle/working/rd_e7_k64
```

Các `/path/...` là input mount thực của bạn. Notebook dùng chính CLI này và lập lịch 2 GPU.
`select` chỉ đọc validation receipts, từ chối thiếu E5 hoặc sweep E5/E6 khác nhau. Không train riêng E4/E7.

## Đọc kết quả đúng nguồn

`summary.csv` có `evaluation_source`, realized mean K/cost, deviation, lambda, checkpoint SHA và seed.
Main calibration là validation-frozen. Có cả `mean_k` và `mean_prefill_tflops` matched với E1 trên val.
Test mean K/cost có thể drift. Bisection chọn plateau đã tìm được không vượt budget; không bảo đảm exact optimum.

E4/E7/C1 có true degradation/CVaR **null**; chỉ báo prediction và allocation cho tới generation thật.
Không nội suy GT rồi gọi measured. Generation có `scores.json`, `runtime.json`, batch journals và routing receipts.
So sánh dense gains từ **generation thật**; mean K bằng nhau chưa bảo đảm compute bằng nhau.

Xem `prediction_metrics.json` cho MSE/R²/per-budget/utility và `references.json` cho fixed-K/oracle
retrospective K7. Notebook xuất biểu đồ observed quality vs actual compute, summary gộp seeds và mean/std.
Các mốc held-out K={12,24,48,96,192,384}, selected-K teacher-forcing, bootstrap CI và optional controls
ngoài C1 cần bổ sung/chạy riêng; không có kết quả giả cho các phần này.
