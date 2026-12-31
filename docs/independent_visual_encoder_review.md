# Kiểm tra tương thích: Independent Visual Encoder + Text Bottleneck

## Kết luận và phạm vi

Thiết kế khả thi trên pipeline hiện tại, nhưng chưa chạy được chỉ bằng cách đổi config. Có thể giữ nguyên supervision, split, Transformer, prediction head, regression training loop và VLM pruning. Cần bổ sung extractor/cache EfficientNet, input adapter/model factory, calibration theo validation và evaluation/reporting theo variant.

Chưa sửa production model, training hay evaluation. Các file mới chỉ gồm báo cáo này, script audit tham số và [kết quả JSON](independent_visual_parameters.json). Không chạy training, không tải weights/dataset và không regenerate supervision.

Baseline được xác định là `CurveRouter(cells=16, max_question=119)` trong package CRB, không phải các biến thể E1 cùng tên ở package attention ablation hoặc spatial. Code `internvl_router` và `internvl_router_reg` không nằm ở cây thư mục hiện tại; notebook lấy từ git revision `cc60b773698c4d95705acb7632256f105105967a`. Audit đã đọc trực tiếp revision đó trong local git, cùng các overlay và package hiện tại.

Nguồn: [pinned revision loader](../scripts/build_internvl_router_layer17_notebook.py), [model factory CRB](../internvl_router_crb/model.py), [CRB data](../internvl_router_crb/data.py), [CRB training](../internvl_router_crb/training.py).

## Những phần tương thích

- E1 có input `[B,6,16,2048]`: 96 visual tokens từ projected connector cache, pooling lưới gốc 16×16 thành 4×4 mỗi camera.
- Text input `[B,L,2048]`, tối đa 119 tokens; embedding frozen, tokenization và attention mask có thể dùng lại nguyên vẹn.
- Fusion: CLS + visual + text, hidden 256, hai Pre-LN Transformer blocks, bốn heads/block, FFN 512, dropout 0.1.
- Readout: CLS → LN(256) → Linear(256,64) → GELU → Linear(64,7). Model trả logits; sigmoid ở loss/prediction utility tạo degradation predictions. Không thêm sigmoid vào model rồi tiếp tục dùng loss/predict utility hiện tại.
- Candidate budgets đúng `[8,16,32,64,128,256,512]`; lựa chọn budget qua prediction và cost matrix có thể giữ nguyên.
- Có E0 train độc lập (`TextRouter`), giữ cùng Transformer và head. E0 dùng hai type embeddings cho CLS/text; E1 dùng ba cho CLS/visual/text.
- Có split cố định 27.313 / 3.412 / 3.413 QA với kiểm tra không rò rỉ frame. Official test có 16.817 QA. Pipeline kiểm tra checksum NLL, embedding và input order.
- Regression loop hỗ trợ Soft BCE/MSE, AdamW, ExponentialLR, gradient clipping, seed và best checkpoint theo `(validation MSE, validation loss)`.

## Các thay đổi cần thực hiện trước training

### 1. Thêm extractor và nguồn ảnh gốc

Chưa có EfficientNet-B0 router extractor/cache trong các package được kiểm tra. Projected cache `[frame,6,256,2048]` không thể dùng làm đầu vào EfficientNet: phải truy cập sáu ảnh gốc mỗi keyframe.

Có helper đọc camera paths và xây frame keys ở [router_kaggle.py](../drivelm_analysis/router_kaggle.py); cần nối nó với đúng frame-key/index của train và official test. Chỉ trích xuất một lần cho mỗi `(frame_key,camera)`, không lặp theo QA. Chưa kiểm chứng được availability của các ảnh/cache ngoài môi trường Kaggle từ dữ liệu local.

Extractor phải dùng `features`, `requires_grad_(False)`, `eval()` và inference/no-grad mode; không đăng ký classifier trong extractor được report. Lưu checkpoint/weight enum, torchvision version, preprocessing, camera order, frame mapping, shape/dtype và checksums vào manifest riêng. Freeze cả BatchNorm statistics bằng eval trong suốt extraction.

### 2. Chốt preprocessing và spatial layout

`EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()` resize cạnh ngắn 256 với bicubic, center crop 224, rồi normalize ImageNet. Vì vậy nên hiểu 224×224 là kích thước **sau transform**, không thay transform mặc định bằng direct resize 224×224. Nguồn: [Torchvision EfficientNet-B0](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b0.html).

Global cache lấy mean trực tiếp trên map 7×7 → `[6,1280]`. Spatial cache dùng adaptive pool 7×7 → 4×4, sau đó permute channel ra cuối và flatten theo row-major → `[6,16,1280]`. Không reshape trực tiếp tensor NCHW thành token-feature tensor vì sẽ trộn channel/spatial. Không tạo global features bằng mean của spatial cache 4×4: adaptive pooling 7→4 có các vùng chồng nhau nên không đảm bảo bằng mean map 7×7.

Camera order phải là Front, Front-Left, Front-Right, Back, Back-Left, Back-Right. Cell order là hàng trước, cột sau. Cùng index lưới không có nghĩa cùng vùng pixel giữa EfficientNet crop 224 và VLM preprocessing; E1 vs E2b còn phản ánh preprocessing và representation, không chỉ backbone.

### 3. Mở rộng model/input adapter

Baseline dùng chung `arch['d_in']=2048` cho cả vision và text. Cần tách `visual_dim=1280/2048` và `text_dim=2048`; không đổi `d_in` toàn cục thành 1280.

Global branch cần nhận `[B,6,1280]`, tạo sáu tokens và bỏ hẳn spatial embedding. Spatial branch nhận `[B,6,16,1280]`, giữ 16 cell embeddings và tạo 96 tokens. Cả hai thêm camera/type embedding, rồi dùng chung Transformer và head.

Baseline `DeviceData` được viết cho pooled spatial tensors và `save_inputs()` luôn build `pooled.npy` từ VLM. Cần loader nhận cache theo config và tách chuẩn bị text/targets/split khỏi build visual cache; giữ E0 không phụ thuộc visual tensor. E1 vẫn phải giữ checkpoint keys, tensor shapes và forward behavior để reproduce.

### 4. Text bottleneck phải thay đúng projection

Code hiện tại tính `question_proj(question_norm(question.float()))`. Với E3, giữ `question_norm=LayerNorm(2048)` và thay `question_proj` bằng `Linear(2048,64) → GELU → Linear(64,256)`, hoặc gộp thành một Sequential có đúng một LayerNorm. Nếu gắn nguyên Sequential trong spec sau `question_norm` sẽ thành hai LayerNorm, lệch thiết kế và số tham số.

Giữ position embedding, text type embedding, số tokens, mask và CLS readout. Text features hiện tại chỉ là lookup token embedding frozen của InternLM2, không phải hidden states từ một contextual Transformer text encoder. Không thêm contextual encoder trong thí nghiệm này nếu muốn giữ baseline.

### 5. Sửa calibration protocol của thí nghiệm mới

`internvl_router_crb.training.route()` hiện predict toàn official test rồi gọi `calibrate_lambda()` trên chính tập đó. Metrics offline cũng calibrate theo split được đánh giá. Đây là calibration không nhãn theo test distribution, khác spec mới.

Sau khi chọn best checkpoint, calibrate λ trên validation cho từng variant/target mean K; lưu vào artifact gắn checkpoint và config. Khi chạy internal/official test dùng `choose(pred,cost,lam)` với λ đã lưu. Không thay thuật toán choose hoặc cost matrix của VLM.

Với λ cố định, mean K trên test có thể lệch 64 và khác giữa variants. Phải report actual mean K; không thể đảm bảo đồng thời exact matching trên test và cấm test recalibration. Có thể so sánh đường trade-off qua nhiều operating points được calibrate trên validation, đồng thời nêu độ lệch ngân sách thực tế. Test budget drift không nên tự động coi là calibration failure.

### 6. Mở rộng modality interventions

[CRB diagnostics](../internvl_router_crb/diagnostics.py) đã có donor permutation theo question/template và hoán đổi cả sáu camera cùng nhau; tận dụng phần tạo matched subset và report coverage. Forward/evaluation hiện gắn với E1 và residual variants, cần tổng quát cho E1/E2a/E2b/E3a/E3b.

Thêm zero cached visual features trước LN/projection; giữ camera/type/cell embeddings, sequence length và masks. Zero visual không tương đương loại visual tokens vì projection bias/embeddings vẫn tồn tại. E0 là model train riêng. Khi so sánh dependency, dùng cùng rows và donor mapping; giữ operating λ của model gốc để không trộn ảnh hưởng intervention với policy recalibration. Nếu report thêm recalibrated intervention thì đặt tên riêng.

### 7. Configuration, training recipe và checkpoint identity

Các flags trong spec chưa được nối vào model factory, input loaders và checkpoint loader. Cần thêm riêng namespace thí nghiệm mới vì E2/E3 hiện mang nghĩa residual, attention hoặc compression trong những package khác.

Manifest/fingerprint phải bao gồm visual encoder/pooling/grid, text bottleneck, pretrained weights, preprocessing, feature dimension, cache identity và calibration source. Checkpoint loader hiện dựng lại model từ variant name nên cần nhận đầy đủ config.

Có hai recipe đang tồn tại: notebook bốn router gốc chạy 5 epochs, CRB E0/E1 chạy 10 epochs. Nếu dùng CRB E0/E1 làm baseline, dùng recipe 10 epochs cho cả sáu variants: batch 64, LR 1e-4, weight decay 0.05, gamma 0.9, clip 1, seed 42, FP32/TF32 off, Soft BCE và best validation MSE. Nếu chọn recipe 5 epochs thì train lại cả E0/E1 cùng recipe đó; không lấy kết quả 5 epochs ghép với thí nghiệm 10 epochs rồi coi là controlled.

### 8. Metrics và profiling

[CRB FLOPs](../internvl_router_crb/metrics.py) hard-code 2048-d projections và branch behavior theo tên E0/E1/E2/E3. Cần tính theo config: 6/96 visual tokens, visual input 1280/2048 và text bottleneck. Chỉ thay chi phí router; không nhầm router visual tokens với candidate K mà VLM sử dụng.

[Spatial profiling](../internvl_router_spatial/experiment.py) có warmup/synchronize/router latency và incremental memory; có thể dùng lại kỹ thuật đo. Chưa có report đầy đủ theo spec: thêm extraction latency cho sáu views, router latency, online end-to-end latency có EfficientNet, cache-assisted latency, absolute peak allocated/reserved GPU memory và parameter breakdown. Generation benchmark hiện đọc projected cache và teacher layer-17 ranking nên không đại diện toàn bộ raw-image online pipeline. Phải ghi rõ timing boundary và tính đủ upstream VLM/ranking cost nếu gọi là online end-to-end.

## Số tham số

Điều kiện: `max_question=119`, text width 2048, hidden 256, 2 blocks, 4 heads, FFN 512, head 64→7; Linear có bias, LayerNorm affine. E0 dùng `TextRouter` hiện tại với 2 type embeddings. Global variants bỏ spatial embedding hoàn toàn.

| Variant | Visual tokens | Router trainable | Frozen trong router module | EfficientNet features frozen bổ sung |
|---|---:|---:|---:|---:|
| E0 | 0 | 1.631.495 | 0 | 0 |
| E1 | 96 | 2.166.023 | 0 | 0 |
| E2a | 6 | 1.963.783 | 0 | 4.007.548 |
| E2b | 96 | 1.967.879 | 0 | 4.007.548 |
| E3a | 6 | 1.587.015 | 0 | 4.007.548 |
| E3b | 96 | 1.591.111 | 0 | 4.007.548 |

`0 frozen trong router` không có nghĩa toàn pipeline không có frozen weights: production router nhận cached tensors và embedding lookup từ ngoài module. Cột EfficientNet chỉ tính extractor bổ sung cho E2/E3, không tính VLM dùng chung hay frozen embedding table. E1 vẫn dùng vision encoder/connector frozen upstream để tạo projected features.

Full native text embedding table có `92.553 × 2.048 = 189.548.544` frozen parameters; pipeline thực tế chỉ cache vocabulary subset V×2048 ngoài model. V thay theo artifact và không xác định được từ code. Đây không phải toàn bộ LLM. Chưa kiểm đếm toàn bộ frozen VLM từ weights trong môi trường hiện tại; không đưa ra số tổng full-system giả định. EfficientNet là phần bổ sung, không thay VLM chính.

Torchvision B0 đầy đủ có 5.288.548 parameters; classifier Linear(1280,1000) có 1.281.000, còn features 4.007.548. Con số full model được đối chiếu [Torchvision docs](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b0.html); audit tính lại features từ cấu hình MBConv, không tải weights. BN running statistics là buffers, không phải parameters.

Phân rã chính:

- Hai Transformer blocks: 1.054.208; CLS: 256; question positional embedding: 30.464; head: 17.415.
- Text LN + projection gốc: 528.640. Text LN + bottleneck: 151.872; tiết kiệm 376.768.
- Visual LN + projection 2048→256: 528.640. Visual LN + projection 1280→256: 330.496; tiết kiệm 198.144.
- Camera embedding: 1.536; spatial embedding: 4.096; type embedding multimodal: 768, text-only: 512.

Nếu giữ 3 type embeddings trong E0 generic factory, số đăng ký sẽ tăng 256 thành 1.631.751, với một row visual không dùng. Nếu giữ cell embedding không dùng trong global variants sẽ tăng 4.096. Các số trong bảng loại bỏ những tham số không cần thiết đó, đúng E0 hiện có và yêu cầu global không có spatial embedding.

## Kiểm tra đã chạy và giới hạn

[Script audit](../scripts/audit_independent_visual_parameters.py) đã chạy trên PyTorch 2.14.0+cpu:

- Khởi tạo E0 hiện tại và CurveRouter E1 từ pinned source, đếm trực tiếp parameters.
- E1 = 2.166.023 khớp assertion độc lập trong `internvl_router_token_inputs/model.py`.
- Chạy forward E0/E1 với input giả, kiểm tra output `[2,7]`, hữu hạn và padding-invariance khi thay các masked question embeddings.
- Tính E2a/E2b/E3a/E3b bằng thay/bỏ projection và embedding modules trong bộ nhớ; không coi đây là forward implementation hay feature-extraction test của các variants mới.
- Tính lại EfficientNet feature parameters từ stage geometry, đối chiếu tổng classifier + features với số công bố.

Môi trường local không có torchvision và CUDA. Chưa chạy extraction thật, kiểm tra ánh xạ trên ảnh/cache thật, kiểm tra runtime/peak GPU memory hay downstream benchmark. Những phần đó phải được preflight trong môi trường có dataset, torchvision và GPU trước training.
