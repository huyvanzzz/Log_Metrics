# Independent visual encoder and text bottleneck

Thí nghiệm riêng, giữ nguyên production CRB và các notebook trước đó. E0 gọi trực tiếp `internvl_router_crb.model.TextRouter`; E1 gọi `CurveRouter(cells=16,max_question=119)` của revision được ghim `cc60b773698c4d95705acb7632256f105105967a`.

| Variant | Router visual inputs | Text projection | Trainable parameters |
|---|---|---|---:|
| E0 | none | 2048→256 | 1,631,495 |
| E1 | VLM MP4: 96×2048 | 2048→256 | 2,166,023 |
| E2a | EfficientNet global: 6×1280 | 2048→256 | 1,963,783 |
| E2b | EfficientNet spatial: 96×1280 | 2048→256 | 1,967,879 |
| E3a | EfficientNet global: 6×1280 | 2048→64→256 | 1,587,015 |
| E3b | EfficientNet spatial: 96×1280 | 2048→64→256 | 1,591,111 |

Các projection đều có một LayerNorm đầu vào; text bottleneck có GELU giữa hai Linear. Hidden dimension của fusion vẫn 256. Global không có spatial embedding. EfficientNet features bỏ classifier có thêm 4,007,548 frozen parameters, nằm ngoài router. Frozen text vocabulary subset và VLM chính được report riêng, không cộng vào trainable router.

## Ba notebook

1. [Cache](../notebooks/kaggle_router_independent_cache.ipynb): chuẩn bị CRB dataset/split/text, VLM MP4 cache và EfficientNet global/spatial cho train + official test. Cần Generation NLL, projected cache all-splits, official Layer-17 attention, base model và ảnh gốc. Các trường input trống dùng cơ chế autodiscovery/download pinned hiện có. `IMAGE_INPUT` có thể trỏ root ảnh local theo đúng paths của dataset HF. `TRAIN_IMAGE_INDEX` là file gốc `multi_frame/data-input-data-generation-router.json`, không phải `router_nll.json`.
2. [Train](../notebooks/kaggle_router_independent_train.ipynb): chỉ cần output cache. Chạy sáu models qua tối đa hai GPU processes độc lập. Giữ Soft BCE, 10 epochs, batch 64, LR 1e-4, weight decay .05, ExponentialLR gamma .9, clip 1, seed 42, FP32/TF32 off và best `(validation MSE, validation Soft BCE)`. Checkpoint tốt nhất calibrate λ trên validation cho targets mặc định 32/64/128. Internal test và interventions dùng λ cố định.
3. [Official test](../notebooks/kaggle_router_independent_test.ipynb): cần output cache + unpacked training output + projected cache + official attention. Dùng nguyên λ validation, ranking Layer 17 và pruning/generation/scoring trước đây. Không thay supervision hoặc regenerate NLL. Cuối notebook đo một sample latency online từ ảnh gốc; phần này cần ảnh hoặc download pinned.

Tạo lại notebook: `python scripts/build_router_independent_notebooks.py`. Notebook nhúng toàn bộ package mới và CRB dependencies, sau đó tải baseline revision ghim; không cần push nhánh hiện tại lên GitHub để chạy Kaggle.

## Cache và resume

Cache dùng `EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()`: RGB, resize cạnh ngắn 256 bicubic, center crop 224, ImageNet normalization. Encoder luôn frozen/eval/inference mode. Một forward per camera cung cấp map 7×7 cho cả global mean và adaptive 4×4; global không được suy ra bằng mean cache spatial. Spatial tokens theo `camera,row,column,channel`.

Feature arrays/progress được ghi trực tiếp vào `/kaggle/working/independent_cache`; model merge ở scratch. Ảnh download được giữ riêng trong `/kaggle/working/independent_images`, không trộn vào dataset features. Mỗi batch flush trước khi commit frame hashes. Để resume cache, gắn output cũ rồi đặt `RESUME_ROOT`. Receipt xác nhận frame ordering, ảnh checksum, frozen weight enum/version, preprocess, tensor shapes, dtype và dataset identity. Cache hoàn chỉnh được verify trước khi train/test.

Downloader mặc định **2 luồng** (`IMAGE_DOWNLOAD_WORKERS`, có thể giảm còn 1). Khi nhận HTTP 429, mọi luồng cùng chờ theo `Retry-After` (hỗ trợ cả số giây và HTTP-date); nếu thiếu header thì exponential backoff 60/120/240/300 giây. Mỗi request retry tối đa `IMAGE_DOWNLOAD_RETRIES=8`; không xoá ảnh đã hợp lệ khi hết retries. Metadata của đúng pinned revision được lưu trong `image_source.json`, tiến độ ở `image_progress.json`. Mỗi lần chạy lại kiểm tra size + SHA256/Git blob hash, chỉ tải ảnh thiếu/hỏng; file download dở do HF quản lý được giữ nguyên.

Thiết lập Kaggle Secret **HF_TOKEN** và cấp quyền cho notebook để downloader truyền token xác thực tới HF; log chỉ báo có/không, không in token. Giữ `IMAGE_DOWNLOAD_DIR` giữa các lần chạy cell. Khi chuyển session, lưu/mount cả thư mục `independent_images` rồi đặt `IMAGE_REUSE_ROOTS = ('/kaggle/input/.../independent_images',)`. Downloader verify rồi copy ảnh hợp lệ sang thư mục ghi được; không download lại chúng. Các thư mục scratch cũ `independent_cache_*/image_downloads` cũng được tự dò trong cùng session để tận dụng ảnh tải bằng notebook trước. Nếu session cũ đã mất và chưa lưu ảnh từ `/kaggle/tmp`, không thể phục hồi các file đó chỉ từ log.

Train resume từ unpacked output `independent_train`; phải giữ cùng source/software/cache/targets. Có thể chạy subset `VARIANTS`, rồi chọn đủ sáu trong phiên cuối để tổng hợp. Không cần chờ E0 trước E2/E3 vì đây là independent models, không phải CRB residual boosting. Modality diagnostics cần checkpoint E0 và các models đã chọn.

Official generation resume từ toàn bộ `independent_test` output, gồm batch journals. ZIP gọn có kết quả cuối/checkpoints nhưng loại partial batch journals; không dùng nó để phục hồi các batch chưa hoàn tất. Training notebook export ZIP; giải nén hoặc dùng Kaggle dataset giữ unpacked tree trước khi đưa vào `TRAINED_INPUT`.

## Calibration và so sánh

`calibration.json` được ràng buộc bằng checkpoint SHA, training/cache fingerprints và validation row identity. Official route chỉ gọi `choose` với λ đó. `lambda.json` report validation mean K, actual official mean K và budget drift. Nếu test distribution khác validation, mean K có thể lệch target; code không refit hoặc coi budget drift là lỗi.

Các dots trên Pareto là operating points calibrate validation rồi áp dụng test. Đường λ sweep dùng grid chung cố định trước, chỉ để mô tả trade-off. Không chọn checkpoint/λ dựa trên test. Cần so sánh actual mean K và report độ lệch thay vì tuyên bố tất cả operating points có đúng cùng budget.

Modality diagnostics thực hiện Original, Zero visual, Shuffled visual và E0 riêng. Shuffle dùng chung donor mapping cho mọi model, đổi cả sáu camera, luôn khác keyframe; ưu tiên matched question template và report coverage. Có thêm random-frame shuffle. Cả original/shuffled/E0 được so sánh trên cùng matched rows. Không recalibrate sau intervention.

## Artifacts và timing

- Cache: `independent_cache.json`, dataset manifests, `pooled.*`, `efficientnet.json`, hai feature arrays và extraction profile.
- Train: mỗi variant có `model.json`, best/latest checkpoints, `calibration.json`, `offline.json`, offline predictions; root có preflight reports, `offline_summary.csv`, learning curves/Pareto và modality dependency/coverage CSV.
- Test: `lambda.json`, predictions, native selection journals, official scores/CSV, cache-assisted generation profile và `online_profile.json`.

Router profiling có warmup + CUDA synchronization, latency batch 1 và absolute allocated/reserved peak memory. Offline extraction timing gồm sáu views và image IO/preprocessing/transfer/feature forward/pooling/cache writes; không gồm download/model load/warmup.

Online profile mặc định 8 QA ngẫu nhiên cố định, batch 1, cùng sample giữa models. Đo trực tiếp ảnh → VLM vision/connector → optional EfficientNet → router/allocation → full-prompt Layer-17 ranking replay → pruned generation, bao gồm transfers; tokenization, model loading/downloads và warmup nằm ngoài timing. Raw VLM extraction được đối chiếu projected cache trước timing. Đây là sample profiling, không phải latency trung bình toàn official benchmark. Generation benchmark toàn test vẫn dùng caches và journal gốc, được đặt tên riêng. Online profile còn kiểm đếm frozen LLM và native visual modules thực tế được load.

## Kiểm thử local

`python -m unittest discover -s tests -p test_router_independent.py -v`

Tests đọc source baseline từ local git, không truy cập mạng. Cần torch, numpy, tqdm, filelock. Kiểm tra class/state/output parity E0/E1, mọi parameter counts, masks, finite gradients, pooling/channel ordering, freeze/eval behavior, cache mapping/checksums, paired donors, validation-only calibration, checkpoint binding và embedded notebook reproducibility. Có synthetic ten-epoch training smoke test; không dùng số liệu đó làm kết quả thí nghiệm.

Môi trường local hiện không có torchvision, Pillow hoặc CUDA. Extraction với pretrained weights, latency GPU, raw online parity và official scoring cần chạy trên Kaggle; các tests CPU không thay thế preflight trên dữ liệu thật.
