# Internal Pareto — fresh baseline references — T4 ×2

Mở **[kaggle_internal_selected_k_e4_e7.ipynb](kaggle_internal_selected_k_e4_e7.ipynb)** trên Kaggle.
Chỉ **3.413 QA internal test**, targets **8,16,32,64,76,128,153,256,512**.
Không train lại router hoặc chạy official. Mặc định `REFERENCE_MODE='regenerate_internal'`.

## Inputs

- `RESULT_ZIP`: `continuous_rd_results.zip` đã có checkpoint/prediction cache.
- `GENERATION_NLL`: dataset [data-router-nll-generation](https://www.kaggle.com/datasets/cunmincut/data-router-nll-generation), gồm router_nll.json, manifest.json, export.json. Dùng xác minh QA/model/split; NLL cũ không dùng tính quality trong chế độ fresh.
- `PROJECTED_CACHE_INPUT`: all-splits projected cache như lần train. Raw NLL không chứa visual features.
- Base+LoRA tải theo revision ghim; có thể đặt `MERGED_MODEL_INPUT` để dùng merged artifact đã kiểm tra.
- **Không cần REFERENCES_INPUT gốc**: tự sinh baseline một lần/QA và lưu nguyên generated_ids.
- `TARGET_INPUT` tùy chọn. Nếu thiếu exact original targets, tính lại last-prompt Layer17 mean-head attention trên internal, dùng chung ranking cho mọi model.

Bật **Internet + T4×2**, điền paths, Run All. Source nhúng trong notebook; giữ nguyên CUDA torch/torchvision.

## Pipeline

1. Kiểm tra ZIP/QA/split/checkpoint SHAs. Không train/chọn lại checkpoint hoặc gamma.
2. Calibrate lambda bằng validation predictions/costs, freeze trên test. Không chạy VLM trên validation.
3. Hai GPU chia frame shards; mỗi QA chỉ thuộc một GPU; mỗi GPU load một VLM frozen.
4. Full-1536 baseline sinh đáp án một lần/QA: greedy, max512 new tokens. Lưu raw generated_ids; không decode rồi tokenize lại hoặc dùng GT A làm target.
5. Ranking Layer17 lấy từ prompt chưa có đáp án. Nếu có original targets đúng checksum, tái sử dụng ranking đó.
6. Teacher target bỏ terminal EOS; câu sinh rỗng chấm một EOS, cùng convention cũ.
7. **Đo lại nll_ref full-1536, mọi K7 và selected/fixed K** trên cùng chuỗi mới. Gom trùng (QA,K).
8. Tính lại E1–E7, Fixed K và Oracle từ nhãn mới. Không ghép fresh selected-K NLL với nll_ref/K7 cũ.

Đây là evaluation protocol mới `fresh_references_all_nll_remeasured`. Router parameters, decisions K và validation calibration từ ZIP được giữ nguyên; chỉ nhãn internal evaluation được đo mới.

## Số lượt chạy với ZIP seed42 hiện tại

| Công việc | Số mẫu |
|---|---:|
| Baseline full-1536 generation | 3.413 QA |
| Fresh nll_ref + 7 mốc | 3.413 × 8 = 27.304 |
| Off-grid E4/E7 và Fixed K76/153 sau gom trùng | 47.898 |
| **Tổng teacher-forcing NLL** | **75.202 (QA,K)** |

Đây là số mẫu, không phải số batch forward. Với NLL batch4 mỗi GPU và partition hiện tại:

- GPU0: **37.597 mẫu → 9.587 NLL batch forwards**.
- GPU1: **37.605 mẫu → 9.590 NLL batch forwards**.
- Tổng **19.177 NLL batch forwards**, hai GPU chạy song song.
- Baseline generation: **854 batches** trên cả hai GPU. Mỗi batch có nhiều bước autoregressive decode.
- Nếu không có ranking gốc: thêm **3.413 prompt-attention samples**, tương đương854 batches ở batch4.

Chưa tính parity probes. Các số trên không phải thời gian chạy hoặc benchmark T4. Chi tiết: `fresh_workload_counts.json`.

## Tối ưu và resume

- Chia công việc theo frame và estimated workload; mỗi QA có một owner GPU.
- Gom K trùng giữa model/target; fresh ref/K7 chấm một lần rồi dùng chung cho mọi curve.
- Exact-K buckets và sort theo prompt+answer length; reuse cùng frame trong batch, CPU memmap và chỉ chuyển selected visual tokens lên GPU khi pruning.
- Generation batch4 + NLL batch4 mỗi GPU; hai subprocess độc lập, không DDP/gradient synchronization.
- FP16 VLM, FP32 logits, FP64 reduction; chunk lm_head 64 answer positions, tránh full sequence logits tensor.
- Một lần load VLM/GPU cho cả generation → ranking → NLL.
- Generation/NLL journals riêng. NLL receipt gắn hash với actual generated_ids và ranking để không tái sử dụng nhầm phép đo trên đáp án khác.

Output: `/kaggle/working/continuous_rd_internal_fresh_9targets`.
Để resume, gắn nguyên output folder và đặt RESUME_ROOT. Giữ source build/mode/GPU_COUNT/targets/seeds/batch sizes/generation config và identities dữ liệu. Không trộn output original-reference với fresh-reference. Model/cache mount paths được đổi khi checksums không đổi.

Nếu OOM, giảm GENERATION_BATCH_SIZE hoặc NLL_BATCH_SIZE xuống2 trong output mới.
RUN_PREFLIGHT_ONLY=True vẫn tạo references/ranking trong fresh mode trước, rồi chỉ kiểm tra NLL batch-vs-singleton và không xuất Pareto.

## Output và kiểm thử

- `full_answers/predictions.jsonl`: exact generated_ids cho3.413 internal QA.
- `labels_fresh.npz`: nll_ref/K7 mới, không ghi đè nhãn cũ.
- `summary.csv`, `allocation.csv`, `measurements.csv`: quality/cost/provenance.
- `pareto.png/pdf/svg`, `pareto_cvar95.*`: E1–E7, Fixed K, Oracle; actual K và mean LLM prefill TFLOPs.
- `gpu_*/generation_batches`, `gpu_*/batches`, reference-bound phase fingerprints và parity/status logs.

Oracle là hindsight K7 Lagrangian reference trên nhãn mới, không phải dense oracle hoặc exact global constrained integer optimum. TFLOPs là analytic prefill convention của E1, không phải latency.

`REFERENCE_MODE='original'` vẫn có cho người còn original references và ranking đúng checksum. Mode mặc định mới không yêu cầu file references gốc.

Tests kiểm tra EOS/IDs, fresh ref+K7 job union, dedup, partition/batching, chunked NLL vs full logits/singletons, journals và fresh finalization với old NLL cố ý không tương thích để xác nhận không dùng nhãn cũ.
Máy local chỉ có CPU; chưa chạy VLM generation/teacher-forcing thật trên2 GPU. Không tạo giả số liệu hoặc hình fresh E4/E7 trước khi đo xong.
