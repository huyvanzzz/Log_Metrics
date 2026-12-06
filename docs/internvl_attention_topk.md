# InternVL sau LoRA: benchmark Top-K theo attention từng layer

Notebook: [kaggle_internvl_attention_topk_benchmark.ipynb](../notebooks/kaggle_internvl_attention_topk_benchmark.ipynb).

## Chạy trên Kaggle

1. Push branch `internvl2-5-2b-benchmark`, upload notebook mới, bật Internet + T4 x2.
2. Attach **export attention cuối prompt** đã giải nén: `attention.npy`, `samples.jsonl`, `metadata.json`, `manifest.json`, `README.md`. Export từ notebook token sinh không dùng được.
3. Attach projected cache đúng với lượt tạo attention. Hỗ trợ schema test189/all-splits4072 qua validators hiện tại, nhưng không thay cache này bằng cache khác có index/manifest khác.
4. Cell2 điền `LAYER_IDS`, ví dụ `[3, 7, 15, 21]`; chỉnh `TOP_K=64`, `BATCH_SIZE=8` tùy GPU. Điền `ATTENTION_INPUT` tới folder `prompt/export/` và `PROJECTED_CACHE_INPUT` tới folder cache. Để trống chỉ tự tìm khi có đúng một ứng viên.
5. Có artifact FP16 đã merge thì điền `MERGED_MODEL_INPUT`; nếu không, code tự tìm artifact cùng bytes hoặc resolve đúng base/adapter commit trong export để merge CPU. Không cần tự điền adapter `main`. Repo private dùng Secret `HF_TOKEN`.
6. Run All. Có tqdm hash/selection, GPU/config/tổng và ZIP. OOM dừng, không tự giảm batch.

Không cần tải ảnh, chạy encoder/connector hoặc đo attention lại. Không có config base được thêm tự động. Với một layer chỉ launch một worker.

## Phép đo và hiệu suất

Mỗi câu chọn K token từ 1536 visual positions ở đúng layer, không mean layers/samples và không quota camera. Ties chọn visual index nhỏ; sau đó sắp theo thứ tự prompt. Giữ mọi non-visual token. Gather projected features trên CPU trước H2D; pruning thật trước decoder0.

Model, forward và KV là FP16; logits FP32; điểm export FP32. Giữ original RoPE positions, compact physical prompt/KV; generated positions tiếp tục sau prompt gốc. LM head chỉ nhận vị trí cuối.

Greedy, natural EOS `<|im_end|>`, tối đa512 generated tokens, không ép độ dài theo reference. Mỗi layer chạy đủ16817 câu theo prepared order, batch cuối được giữ. GPU0 nhận nửa đầu làm tròn lên, GPU1 nhận phần còn lại; mỗi GPU chạy hết config rồi mới chuyển tiếp và chỉ nạp model một lần.

Preflight mỗi GPU có native eager probe nhỏ, cached/uncached same-prefix, batch/single và stress configured batch tới512 steps. All-keep chỉ là probe, không phải baseline. FP16 tolerance dùng policy hiện có; near-tie được ghi diagnostic, không tự tăng ngưỡng. Chỉ bắt đầu full test sau khi tất cả worker hoạt động pass.

Đây là **offline attention selection**. Inference elapsed không bao gồm tạo attention export; không được coi là tốc độ pruning online. Scoring và ZIP chạy sau khi mọi config được yêu cầu hoàn tất. Các attempts resume không được cộng rồi gọi là một lượt wall-clock liên tục.

## Kết quả, resume và report

Output mặc định: `/kaggle/working/internvl_attention_topk_outputs/`.

- `run.json`, `inputs.jsonl`: experiment và mapping, internal paths tương đối.
- `configs/layer_XX_top_KKKK/`: selection, batch journals, predictions, metrics và timing.
- `attempts/`: GPU schedule, preflight, environment, timing và logs.
- `reports/<request-id>/`: summary JSON/CSV cho danh sách layer của lượt report.

Đổi K/batch/model/inference code hoặc libraries: dùng OUTPUT mới. Thêm/bớt/đổi thứ tự layers được phép khi workers đã dừng; config hoàn tất tương thích không sinh lại. Không sửa fingerprint. Thay plotting/report/scoring không bắt sinh lại; scorer identity mới có thể cần tính lại metrics.

Ngắt cell5 không hủy worker; chạy lại để reconnect. Không pull khi worker/merge còn chạy. Nếu lỗi hoặc hết session, giữ **toàn bộ OUTPUT** để resume các batch đã commit; Cell3 revalidates external cache/model receipts khi thay đường dẫn.

Report từ kết quả hoàn chỉnh: Cell1 → Cell2 (`RUN_MODE='report'`) → Cells6–8. Có thể để `LAYER_IDS=[]` để dùng danh sách lượt trước. Không cần GPU, model, HF hoặc cache/attention payload ở các cell report; dependency setup có thể cần Internet. ZIP hoàn chỉnh có thể giải nén sang OUTPUT khác rồi report lại. Chỉ ZIP hoàn chỉnh không chứa journals để resume partial generation.

Corpus metrics: BLEU1–4, METEOR, ROUGE-L, CIDEr trên đủ predictions từng config, giữ scorer gốc, không mean từng batch. Java/METEOR được smoke-test trước full generation. Lỗi scorer dừng và giữ predictions.

ZIP không nén chứa selections, mapping, predictions, metrics, timing/provenance và summary; không chứa checkpoint, attention tensor gốc, projected cache, ảnh hay journals. Có link summary CSV/JSON riêng.

## Kiểm chứng

`python -m pytest tests -q` chạy suite hoạt động; reference SmolVLM chạy riêng và không bị sửa. Tests mới bao phủ schema/export cũ, stable Top-K, native tiny InternLM2 generation/compaction, batch cuối/resume, scheduler/guard và ZIP report sau relocation. Fixture tests không chứng minh batch/K vừa T4 thật; GPU preflight bắt buộc trên checkpoint thật.
