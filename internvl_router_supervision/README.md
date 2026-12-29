# Alternative router supervision · v2

**Mặc định hiện tại:** [T3/T4 rerun](../notebooks/kaggle_router_layer17_t3_t4_rerun.ipynb),
33 cấu hình E1, seed 42, 10 epoch, 17 đợt trên hai GPU. Không train E0/T0/T1/T2/T5.
Notebook supervision cũ cũng được cập nhật thành bản rerun v2 này.

**Official T2a:** [T2a E1 Soft-BCE và MSE](../notebooks/kaggle_router_layer17_t2a_e1_official.ipynb).
Import BCE từ ZIP/output cũ hoặc train lại; MSE train mới trên cùng isotonic target.
Routing, generation hai GPU và pinned DriveVQA scoring cho 16.817 QA.
BCE_CHECKPOINT_INPUT='auto' tự tìm một checkpoint cũ; '' buộc train BCE; hoặc đặt ZIP/model folder rõ.
Official cần thêm prompt attention test, projected cache và checkpoint như pipeline trước.

[Audit implementation](AUDIT_T3_T4.md) giải thích sửa đổi và giới hạn kiểm thử.
Output v2 riêng, không resume optimizer/checkpoint T3/T4 v1. FEATURE_INPUT cũ vẫn dùng được sau kiểm tra hash.
Kaggle chạy autograd self-check trước train; máy local không có PyTorch/CUDA.

Phần dưới mô tả grid đầy đủ của phiên bản đầu; chỉ áp dụng khi mở lại các stage/method tương ứng.

Notebook: [`kaggle_router_layer17_supervision.ipynb`](../notebooks/kaggle_router_layer17_supervision.ipynb).
Upload notebook này lên Kaggle, bật Internet và T4 ×2, gắn Generation NLL Layer 17 và projected cache như các run E0/E1 trước.

Mặc định `full`, stage 1–2, một seed 42: **42 cấu hình, 43 lượt train, 22 đợt trên hai GPU**.
Chỉ T0 baseline train E0 và E1, mỗi model một lần; 41 cấu hình còn lại chỉ train E1.
Đợt đầu GPU 0 train T0 E0 và GPU 1 train T0 E1; sau đó hai GPU train hai cấu hình E1 khác nhau.
Đợt cuối chỉ còn một E1.
Notebook yêu cầu đủ hai GPU, mỗi model dùng một GPU.

Stage 1 kiểm tra cách biểu diễn target NLL: T0, T1a/b/c, T2a/b/c, tổng 9 cấu hình / 10 lượt train.
Stage 2 kiểm tra objective phục vụ allocation: T3a/b/c, T4a/b/c/d, tổng 33 cấu hình / 33 lượt train.
Stage là nhóm thực nghiệm; mọi router đều khởi tạo mới, không fine-tune nối tiếp từ stage trước.
Cả hai nhóm dùng nhãn NLL đo sẵn, không cần generate lại đáp án.

`priority` là lựa chọn rút gọn. Đặt `STAGES`, `METHODS`, `SEEDS` để chia các phiên.
Stage 3 cần answer quality đo thật; có cell generate pilot bằng generator hiện có hoặc nhập NPZ.
T5c chỉ hiện khi có correctness nhị phân, có controls trên đúng tập full-model-correct.

Mỗi GPU train một router trong subprocess riêng. Mọi model dùng cùng AMP recipe, grouped batches,
10 epoch, AdamW, scheduler và checkpoint từng epoch. Đây là baseline T0 train lại với recipe mới.
Best checkpoint dùng validation allocation degradation. Không chọn cấu hình bằng internal test.
Có bảng theo allocator token-constrained chung và các cột dùng lại allocator TFLOPs cũ.
Oracle báo cả feasible cost, dual bound và trạng thái chứng nhận; T4b mặc định yêu cầu MILP certified optimal.
Giới hạn thời gian solver có thể cần tăng đáng kể ở toàn bộ train set.

Resume bằng output do chính bạn tạo qua `RESUME_ROOT`; gắn thêm `supervision_features` qua `FEATURE_INPUT`
để bỏ qua việc chuẩn bị frozen inputs. Giữ recipe, seed, build và dependencies khi resume.
Nếu giảm batch vì thiếu VRAM, chạy lại tất cả cấu hình so sánh trong output mới.

Output chính: `metrics.csv`, `seed_summary.csv`, `e1_minus_e0.csv` (T0), `e1_vs_t0_e0.csv` (mọi E1 so với baseline E0), `within_group.csv`,
per-QA predictions, quality metrics, vision-shuffle metrics, logs và checkpoints trong từng thư mục job.
TFLOPs là router + LLM prefill từ cache; không gồm vision encoder và generation.
Đây là internal offline study; official answer benchmark vẫn dùng pipeline official riêng.

Build lại notebook:

```powershell
.venv/Scripts/python.exe scripts/build_router_supervision_notebook.py
.venv/Scripts/python.exe -m pytest tests/test_router_supervision.py -q
```

Builder tái sử dụng source upstream đã ghim trong Git và nhúng toàn bộ module bổ sung vào notebook.
Máy phát triển hiện tại kiểm thử CPU/numerical và compile notebook; training AMP hai GPU cần chạy trên Kaggle.
