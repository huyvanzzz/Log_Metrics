# Teacher-forcing selected K — internal test E4/E7

Notebook: **[kaggle_internal_selected_k_e4_e7.ipynb](kaggle_internal_selected_k_e4_e7.ipynb)**.

Chỉ **3.413 QA internal test**, targets **8,16,32,64,76,128,153,256,512**.
Không train lại, không generate đáp án mới, không chạy official 16.817 QA.
Validation prediction cache gồm 3.412 QA chỉ dùng để calibrate lambda; không chạy VLM trên validation.

## Gắn dữ liệu và chạy trên Kaggle

Bật **Internet + T4×2**, upload notebook, gắn các dataset đã giải nén và điền cell cấu hình:

```python
RESULT_ZIP = '/kaggle/input/.../continuous_rd_results.zip'
GENERATION_NLL = '/kaggle/input/.../router-generation-34000/router_nll.json'
REFERENCES_INPUT = '/kaggle/input/.../full_answers/predictions.jsonl'
TARGET_INPUT = '/kaggle/input/.../target_last_layer17'
PROJECTED_CACHE_INPUT = '/kaggle/input/.../projected-cache'
BASE_INPUT = ''
MERGED_MODEL_INPUT = ''
```

Các `/.../` là mount paths thực của bạn. Có thể để trống để tự tìm ZIP, NLL, references và exact targets;
nếu có nhiều bản NLL, đặt đường dẫn rõ ràng. Bản NLL phải là **Generation NLL train**, SHA:
`ee21f865a0313a50782a46037c6b001364a29c25eca60f250a6f48d40493ca5a`.

**ZIP router không có baseline generated token IDs hoặc visual features/ranking.** Vì vậy ZIP một mình
không đủ để chạy teacher-forcing. File references cần đúng file gốc của lần đo nhãn:

```text
references_sha256:
cdf001a02dacba7bbeec232215f77603bcd9bcc259f1aec1dbe0fd2c6c7a21ce

targets_sha256:
82239067397f0ffced2db83d18b96d05df7c667ea5cca005f7a8de8143a8b7f5
```

`full_answers/predictions.jsonl` được tạo bởi notebook Generation NLL/reference experiment ban đầu.
File phải chứa exact `generated_ids` và sample/eval IDs của 34.138 QA. Notebook chỉ đưa **3.413 dòng
internal** qua VLM. Không dùng trường GT `A`, không decode rồi tokenize lại, không sinh lại câu trả lời
để ghép với `nll_ref` cũ. Nếu thiếu file này, notebook dừng trước khi tải model và báo checksum cần tìm.

`TARGET_INPUT` cần `targets.npy`, `samples.jsonl`, `manifest.json` đúng **original Layer17 α=0.7**.
Không dùng official attention, QCTS ranking hoặc một export gần giống: cached K7 labels phải được đo bằng
cùng token selection. Projected cache là all-splits cache đúng identity E1; không tải ảnh/extract lại features.

`BASE_INPUT=''` tải frozen InternVL2_5-2B + LoRA theo revision ghim trong manifest. Có thể dùng
`MERGED_MODEL_INPUT` là merged artifact cũ có manifest và checksums hợp lệ để tiết kiệm tải/CPU merge.
Không thay VLM, LoRA, native tokenizer, RoPE hay precision protocol.

Run All. Source được nhúng trong notebook, không cần push GitHub. Nó chỉ có CLI
`plan / prepare / worker / launch / finalize`, không có train/generate/official path.

## Chính xác những gì được đo

1. Kiểm tra selected checkpoint SHAs trong ZIP, raw params/head/dataset fingerprints và QA IDs.
   Đối chiếu cache val/test với nhãn thật và original frame split; không chọn lại gamma/checkpoint.
2. Với từng target, calibrate lambda từ **validation predictions/costs**, freeze trên test.
   E4 decode nguyên raw params E3; E7 decode E6. Không cần chạy lại backbone router.
3. Tạo danh sách duy nhất `(internal QA index, selected K)` cho E4/E7 qua mọi target.
   Nếu K thuộc `[8,16,32,64,128,256,512]`, reuse NLL gốc.
   Đo thêm **Fixed K76 và Fixed K153**, vì hai mốc này chưa có trong nhãn gốc.
4. Lấy cùng generated token IDs baseline; loại terminal EOS, riêng generation rỗng chấm một EOS,
   giống original NLL worker. Teacher-forcing chấm trung bình các token answer, không chấm prompt/padding.
5. Mỗi GPU có một VLM và một shard frame. Greedy load balancing theo estimated token workload,
   exact-K batches, length sorting, FP16 decoder + FP32 logits, chunked lm_head 64 answer positions.
6. Mỗi GPU chạy parity với `nll_ref`, K8/K64/K512, singleton vs batched replay trước khi đo hàng loạt.
   Default `atol=rtol=.002`; lưu sai số từng probe, fail nếu vượt. Không tiếp tục bằng số predicted.
7. Gom NLL mới với K7 cũ, tính degradation/CVaR và xuất Pareto chung **E1–E7, Fixed K, Oracle**.

`nll_ref` là NLL full-1536 của VLM baseline chấm chuỗi do chính baseline sinh; không phải số token hay
nội dung đáp án. Selected-K teacher-forcing không phải autoregressive generation lại đáp án.

## Oracle và Pareto

Oracle giữ đúng **hindsight K7 Lagrangian reference** của các notebook trước. Nó dùng raw test labels
trên 7 budgets, calibrate upper-bound mean K theo từng target; không phải deployable model, không phải
dense oracle, không chứng nhận exact global constrained integer optimum.

Fixed K76/153 có quality mới đo thật. E4/E7 dùng NLL selected K đo thật hoặc reuse exact K7.
Không có interpolated GT hoặc predicted degradation trong cột `true_degradation`.

`pareto.png/pdf/svg`: internal test theo actual mean K (log axis) và mean LLM prefill TFLOPs,
style tương tự notebook cũ, Fixed K/Oracle và chấm lớn tại target64.
`pareto_cvar95.*`: tail risk. Thống kê ở `summary.csv`, từng QA tại `allocation.csv`;
`measurements.csv` chỉ gồm các `(QA,K)` mới thật sự được forward.
TFLOPs dùng cùng analytic prefill helper/cost convention với E1, không phải wall-clock measurement.

## Resume và tài nguyên

Giữ nguyên source build, GPU_COUNT, batch size, targets, seed, precision/tolerances và dữ liệu.
Bản 9 target dùng output `continuous_rd_selected_k_internal_9targets`; không resume plan/journals
của bản 8 target vào bản này. Frozen merged model và input datasets vẫn có thể tái sử dụng.
Gắn **nguyên output folder** rồi đặt `RESUME_ROOT`; mount paths cache/model có thể thay đổi nếu checksums/identities
giữ nguyên. Rerun Run All để rebuild paths và tiếp tục batch journals.

`NLL_BATCH_SIZE=4` mỗi GPU mặc định. Nếu OOM, dùng batch2 và output mới vì batch parity/protocol đã đổi.
`RUN_PREFLIGHT_ONLY=True` kiểm tra VLM/reference/K7 trước, chưa xuất Pareto; chuyển False để đo đầy đủ.
Worker logs: `gpu_0.log`, `gpu_1.log`; progress/journals: `gpu_*/status.json`, `gpu_*/batches/`.

Baseline references/targets checksums bắt buộc. Không có chế độ tự sinh nhãn thay thế khi thiếu dữ liệu gốc.

## Kiểm thử tại máy local

```powershell
.venv/Scripts/python.exe continuous_rd_router/build_selected_k_notebook.py
.venv/Scripts/python.exe -m pytest continuous_rd_router/selected_tests -q
.venv/Scripts/python.exe continuous_rd_router/run_selected_k.py plan --zip 'C:/Users/Admin/Downloads/continuous_rd_results.zip' --nll docs/router-result/data-router-generation/router-generation-34000/router_nll.json --output continuous_rd_router/runs/internal_selected_k_plan_9targets
```

Đã chạy CPU tests cho exact generated-ID/EOS policy, checksum rejection, job deduplication,
two-GPU frame partition/batching, chunked NLL vs full logits/singletons, journal integrity/resume,
unknown-K refusal và notebook source/compile. CPU test dùng decoder tổng hợp, không gọi training.
Không có CUDA tại máy local; full GPU replay/parity và final E4/E7 quality chỉ có sau khi chạy Kaggle với inputs thật.

Kết quả xác minh bản hiện tại:

- **10 tests passed** trên CPU; transcript: `selected_k_test_results.txt`.
- Giải source bundle notebook sang thư mục độc lập, chạy **9 passed, 1 skipped**. Test được skip là
  self-check file notebook vì file notebook không nằm bên trong chính payload của nó;
  self-check này đã pass ở bộ 10 tests phía trên. Transcript: `selected_k_isolated_test_results.txt`.
- Đã lập plan từ **ZIP thật bạn cung cấp** và bảng NLL gốc, kiểm tra IDs/labels/checkpoint SHAs:
  **3.413 QA, 47.898 unique off-grid `(QA,K)` cần đo mới** cho bản 9 target, gồm Fixed K76/K153,
  chưa tính các parity probes. Không gọi VLM ở bước kiểm tra này.
- Source bundle độc lập đọc và xác minh được plan thật. Audit: `selected_k_plan_audit.json`.
- Chưa đo selected-K trên GPU tại máy local; không có hình E4/E7 đo thật được tạo giả trước khi replay hoàn tất.
