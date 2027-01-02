# Implementation and audit report

## Trạng thái

Đã triển khai core E1–E7 trong thư mục riêng, cùng C1, CPU tests và notebook Kaggle 2 GPU.
Đã chạy audit các bảng NLL thật và integration tests với dữ liệu tổng hợp.
**Chưa train full dataset, chưa có kết quả khoa học E1–E7, chưa chạy VLM/generation hoặc 2 GPU thật.**
Không sử dụng số liệu oracle/source-reported trong spec làm kết quả trained router.

## Audit source thực tế

Working tree hiện tại không có `internvl_router/` và `internvl_router_reg/`.
Các notebook/tests đang lấy baseline từ commit `cc60b773698c4d95705acb7632256f105105967a`
và overlay literal trong `notebooks/kaggle_router_layer17_train_four.ipynb`.
`bootstrap.py` đọc baseline bằng Git archive, đọc overlay bằng AST, đưa vào `_vendor/` riêng.
Không thay Git safe.directory toàn cục; các lệnh Git dùng `-c safe.directory=...` theo từng lần gọi.
Notebook nhúng bundle này, không clone branch đang thay đổi.

| Đường dẫn/function thật | Kết quả audit / cách dùng |
|---|---|
| pinned `internvl_router/config.py:ARCH` | d_in=2048, d_model=256, 4 heads, FFN512, 2 layers, bottleneck64, dropout .1 |
| pinned `internvl_router/model.py:Router.forward` | CLS + camera/cell/kind embeddings + question positions; CLS readout |
| pinned `internvl_router_reg/model.py:CurveRouter` | Thay final Linear thành 7; state keys giữ nguyên |
| working `internvl_router_crb/data.py:prepare_train` | pool=4 → 16 cells/camera → 96 visual tokens; max question119 |
| working `internvl_router_crb/training.py:RECIPE10` | E1 10 epochs, batch64, AdamW lr1e-4, wd .05, ExponentialLR .9, clip1, seed42, FP32/TF32 off |
| pinned `internvl_router_reg/training.py:train` | Legacy best=(val MSE,val BCE), không early stopping; epoch RNG/checkpoints |
| pinned `internvl_router/labels.py:read_table,delta_matrix,degradation` | JSON list `[qa,cameras]`, 7 NLL columns; fail nonfinite, không có missing-label imputation/mask |
| pinned `internvl_router_reg/losses.py:soft_bce` | Plain BCEWithLogits mean; không weights/masks |
| pinned `internvl_router_reg/policy.py:cost_matrix,choose,calibrate_lambda` | TFLOPs helper thực; original calibration tìm gần target nhất, có thể vượt |
| pinned `internvl_router/flops.py:physical_tokens` | prompt_length−1536+K; `llm_prefill_flops` trả FLOPs, chia 1e12 đúng một lần |
| pinned `internvl_router/selection.py` | stable global ranking; wrapper row_selection/plan_batches giới hạn K7 |
| pinned `internvl_benchmark/adapter.py:fuse_and_compact` | Hỗ trợ arbitrary global visual indices/unequal K; không quota camera; giữ text/special tokens, original RoPE positions và left padding |
| pinned `internvl_sum24/benchmark.py:generate_batch` | Native compactor + greedy config có sẵn; không sửa selector/model/config |
| scorer `drivevqa_eval` @ `20a56a17a0c720d1680554a3b9a42da59e7962a9` | Đúng scorer notebook official gần đây, đủ key 16,817 / ACC7,525; không tự thay evaluator |

Baseline physical K là global trên 1,536 tokens (6×256), không per-view quota.
Batch generation mới vẫn bucket theo **exact selected K**, rồi prompt length, giống nguyên tắc baseline;
không làm tròn dense K. Vì vậy padded K trong một bucket bằng logical K; padding text/physical tokens vẫn được đo riêng.

## Dữ liệu và khác biệt quan trọng so với tài liệu

Số liệu đo read-only được ghi đầy đủ trong `audit_results.json`:

| Bảng | SHA prefix | Count | mean d(8) / d(64) / d(512) | Có đúng bảng CRB E1? |
|---|---|---:|---|---|
| root `router_nll.json` | a02febe4 | 34,138 | .0676827 / .0356812 / .0060541 | Không; thiếu manifest/export |
| `docs/router-result/data-router-gt/router_nll.json` | f42fe1da | 34,138 | .0808450 / .0319410 / .0059553 | Không; GT reference |
| `docs/router-result/data-router-generation/router-generation-34000/router_nll.json` | ee21f865 | 34,138 | .0806590 / .0280584 / .0046241 | Có; manifest/export phù hợp |

Mean values trong spec/design khớp bảng GT, **không** phải bảng Generation NLL của CRB E1 hiện tại.
Chọn bảng Generation NLL + split frame gốc `[27313,3412,3413]` để giữ nhóm thực nghiệm chính cùng E1.
Không trộn báo cáo GT và Generation NLL. Đây là lựa chọn implementation dựa trên audit source,
không phải xác nhận các con số oracle/MSE cũ áp dụng cho dataset này.

Config nền ghi epochs5 nhưng CRB E1 thực dùng epochs10: implementation giữ **10**.
Criterion mới dùng validation allocation mean deg tại64/76 cho mọi variant; E1 cũng retrain theo cùng rule.
Lưu thêm best_mse và hỗ trợ criterion legacy_mse trong run riêng. Không âm thầm so checkpoint khác criterion.

`.cache/e1-real/E1/checkpoints/best.pt` tồn tại nhưng chỉ có 6,663 parameters và `attn.0`/MLP keys,
không phải backbone Transformer CurveRouter. Những checkpoint khác tìm thấy trong cache là test fixtures.
Vì thế chưa reuse checkpoint E1 thật hay tái hiện được reported real test MSE; compatibility kiểm tra với
**đúng baseline source/state trên input tổng hợp**, không tuyên bố reproduce published metrics.

## Mã mới

- `rd_router/model.py`: subclass CurveRouter giữ state keys/init E1; independent, monotonic, Log-Logistic,
  optional Power-Law decoder. Forward trả K7 logits; raw params cho dense cache.
- `utility.py`: signed Δd/ΔTFLOPs, train RMS/floor/support counts, Huber; fail decreasing costs,
  mask zero-cost/invalid intervals; gamma0 loss và gradient khớp BCE.
- `data.py`: reuse dataset/pooling, QA-ID receipt bound to exact NLL ordering, split/frame leakage checks,
  hash frozen features; core runs refuse synthetic/wrong split. Baseline không có mask nên core từ chối nonfinite labels.
- `training.py`: recipe E1, logs BCE/utility/weighted/gradient norms, train/val, common selection,
  best/best_mse/latest, optimizer/scheduler/RNG resume. Metadata có source/data/split/head/loss/init hashes.
- `policy.py`: K7 hoặc505 integer candidates, exhaustive argmin, deterministic lower-K ties,
  feasible masks, val bisection, lambda0, bracket expansion, mean K/cost modes.
- `evaluation.py`: validation-only gamma selection; five types required; equal sweep E5/E6;
  E3/E4 và E6/E7 cùng SHA/raw/K7 predictions; test frozen λ; true K7 quality/CVaR, utility metrics,
  fixed-K/oracle diagnostics, provenance. Dense true quality=null.
- `official.py`: thin wrapper global prefix lengths, exact-K batching, original native compactor/generation/scorer,
  val calibration routing, checksums/journals, full-count scoring, runtime/padding receipts.
- `scheduler.py`: one subprocess/GPU, CUDA_VISIBLE_DEVICES, two concurrent independent jobs,
  logs/failure propagation; no DDP recipe change.
- `run.py`, `build_notebook.py`, notebook: actual CLI, source bundle, gamma sweep, multi-seed orchestration,
  offline+optional official generation and result export.
- `tests/`, `audit.py`, reports/build manifest: reproducibility evidence.

Runtime report có forward/CPU-policy dataset time (1 repeat, cold/no warmup, không gọi kernel latency),
generation batch wall time/TPS/VRAM/physical padded cost. Isolated prefill latency để null.
Generation time chưa gồm router; routing runtime được lưu riêng để phân tích tổng.

## Verification đã chạy

CPU PyTorch `2.16.0+cpu`, không CUDA. NumPy/pytest/scipy trong workspace .venv.
Đã cài torch CPU vào `.venv` để kiểm thử; Kaggle notebook giữ nguyên torch/torchvision CUDA của Kaggle.

Các tests bao gồm:

- E1 bit-for-bit state initialization/forward/BCE/gradient/cost/argmin và **one-epoch parameter updates**
  so với source baseline; legacy checkpoint shape/strict state loading.
- Shapes, range/monotonicity, extreme logits, finite grads, alpha tại K8, K7=dense indexed columns.
- Signed/negative/zero utility, exact prediction→zero, invalid costs, RMS floor, flat labels,
  CPU mixed precision, gamma0 loss/gradient tương đương BCE.
- Reference-loop argmin, ties, infeasible rows, monotone selected K, plateau/min/max/cost targets.
- Five short synthetic train runs, save/reload, shared hashes/predictions E3/E4 và E6/E7,
  gamma selection→full offline reporting, dense labels null.
- Epoch resume khớp bit-for-bit uninterrupted training.
- Native baseline compactor với K43/K95 và unequal-K batch so với batch1, text masks/positions/features giữ đúng.
- Prepared dataset/QA receipt/split integrity; notebook code compile, embedded sources và scorer answer-key checksum.

Kết quả cuối: **15 passed, 1 expected warning**, 39.28 giây. Warning là trường hợp test utility
không có support/utility bằng zero, đúng hành vi đã thiết kế. Scheduler được smoke bằng hai CLI
subprocess và kiểm tra failure propagation; đây không phải thử nghiệm hai GPU thật.
Test transcript được lưu trong `test_results.txt`. Các kết quả train trong tests là **synthetic smoke only**.
CLI `--help` và audit/build commands đã chạy; full-data CLI ở README có parser thật, chưa thực thi với full cache.

## Chưa có dữ liệu/tài nguyên và phần còn thiếu

1. Máy hiện tại không có CUDA/2 GPU; chưa validate GPU precision, memory, worker scheduling bằng GPU thật.
2. Không tìm thấy full projected/pooled cache đúng identity E1, frozen VLM/base+LoRA và official attention hoàn chỉnh
   trong workspace. Raw NLL đúng protocol có sẵn nhưng không đủ để train router.
3. Chưa có full-data training/validation sweep, actual E1 baseline checkpoint, multi-seed effectiveness,
   official generation/scoring hoặc benchmarks thời gian thật. Notebook là đường chạy cho các phần đó.
4. Selected-K teacher-forcing và 6 held-out intermediate K trên pilot500–1000 QA **chưa triển khai**.
   Không có true offline dense degradation; có đường official generation thật để đánh giá dense policy.
   Muốn thêm teacher-forcing phải xác minh full-generation answer target, tokenization/EOS/reference và selector protocol;
   không tái dựng nhãn/proxy từ bảy mốc.
5. Optional C2–C5/text-only/shuffle, U2/U3, full C6 training orchestration chưa có; C1 đã có,
   Power-Law decoder chỉ ở mức optional API/unit tests. Không có kết luận về modality shortcut.
6. Chưa triển khai stratification flat/step vì chưa xác minh đầy đủ định nghĩa subgroup gốc;
   chưa có clustered bootstrap CI, latency prefill riêng, full example-curve gallery.
7. Không thêm transductive_unlabeled mode vào đường chính; primary chỉ validation-frozen calibration.
8. Legacy checkpoint chỉ có state mà thiếu metadata được load để kiểm tra compatibility khi shape đúng,
   nhưng bị từ chối đưa vào core result tự động. Nhóm chính retrain E1 để giữ common criterion/data provenance.

Không tuyên bố definition-of-done thực nghiệm/GO đã đạt trước khi chạy trên tài nguyên và inputs thật.
