# InternVL LoRA: attention, causal perturbation và bbox localization

Ba notebook dùng **cùng checkpoint sau train**, không chạy base chưa fine-tune:

1. `notebooks/kaggle_internvl_prompt_attention.ipynb`: đủ16.817 câu, attention cuối native prompt, lưu FP32 `[16817,24,1536]`, ba figures24 layers.
2. `notebooks/kaggle_internvl_generated_attention.ipynb`:1.000 câu random seed42, greedy natural EOS tối đa64 tokens; ba nhóm attention và visual histogram.
3. `notebooks/kaggle_internvl_causal_localization.ipynb`:2.581 câu đã lọc, causal layers1/6/12/18/23 và localization groups0–3/4–7/8–11/12–15/16–19/20–23.

## Chạy đơn giản

1. Đưa **best adapter** của lượt train lên Hugging Face, gồm `adapter_config.json` và `adapter_model.safetensors`. Adapter phải giữ recipe rank32/alpha64 và base revision đã train. Không đưa optimizer/checkpoint training lớn vào notebook đo.
2. Push source branch `internvl2-5-2b-benchmark`. Upload notebook tương ứng lên Kaggle, bật **Internet + T4 x2**.
3. Attach **cache InternVL đã giải nén**, có `manifest.json`, `index.json`, `projected.npy`. Chấp nhận cả cache test189 frames cũ và cache all-splits4072 frames. Các phép đo chỉ dùng test nên không cần tạo/tải cache all-splits nếu đã có cache test hợp lệ.
4. Cell2 điền `ADAPTER_REPO`, `ADAPTER_REVISION` (ưu tiên commit SHA), `PROJECTED_CACHE_INPUT`. Repo private: enable Kaggle Secret `HF_TOKEN`. Không log token.
5. Run All. Chỉ chạy **một notebook đo tại một thời điểm**. Có tqdm prepare/merge/wait/finalize/ZIP; workers có heartbeat và logs.

Để `BASE_INPUT`/`PREPARED_INPUT` trống sẽ tải pinned base/test metadata từ HF. Không tự tải/build projected cache hoặc tải toàn ảnh. Hai định dạng cache dùng validator riêng, vẫn kiểm tra checksum/provenance đầy đủ; không thêm hoặc sửa fingerprint trong manifest cache cũ.

## Precision, checkpoint và preflight

Merge chạy trong subprocess CPU mới bằng FP32, kiểm tra LoRA update từng module rồi lưu FP16 language-only artifact. Child thoát hoàn toàn trước khi hai GPU workers được tạo. Không nạp vision/projector; parent không giữ model merge.

Artifact dùng chung nằm ở `OUTPUT_ROOT/shared_models/`, identity gồm base + adapter commit/hashes + merge code. Không sửa checkpoint train. Forward SDPA FP16; Q/K sau RoPE chuyển FP32 cho attention reconstruction; logits/log-softmax FP32. TF32, training/dropout và gradient checkpointing tắt.

Batch tùy chỉnh bằng `BATCH_SIZE` ở Cell2, mặc định notebook mới là8/GPU. Giá trị phải là số nguyên dương; preflight, workers, tqdm và finalization dùng cùng batch. Batch giữ cố định trong một run; đổi batch cần OUTPUT mới, không trộn journals cũ hoặc sửa fingerprint. OOM dừng, không tự đổi batch/precision, cắt prompt hoặc bỏ mẫu. Cả hai GPU phải pass preflight trước full measurement. Preflight so unmerged/merged trên **cùng prefix**; logits vượt tolerance hoặc merge sai sẽ dừng. Near-tie argmax mismatch được ghi margin/candidate IDs, không tự coi là merge sai. Không tăng tolerance để làm pass.

Native eager attention chỉ dùng trên probe nhỏ, giải phóng từng layer. Production chỉ thu query rows cần thiết, chunk8, mean heads sau all-key causal softmax. Không normalize riêng ảnh. Replay/scoring gọi thẳng decoder; LM head chỉ nhận predecessor positions cần chấm, không gọi last-position-only head của generation.

## Kết quả và diễn giải

`OUTPUT_ROOT` mặc định `/kaggle/working/internvl_analysis_outputs/`, các run nằm trong `prompt/`, `generated/`, `probing/`.

- Prompt export `export/attention.npy`: FP32, khoảng2,31GiB; mapping trong `export/samples.jsonl`. Đọc bằng `AttentionReader` hoặc `np.load(..., mmap_mode='r', allow_pickle=False)`. Visual axis: camera `j//256`, row/column `divmod(j%256,16)`.
- Atlas6×4, sáu camera trên một hàng/panel. Token Y/viridis colors log chung; histogram attention bins tuyến tính/count magma log.
- Generated `reduced.npz`: per-question means `[1000,24,1536]`, group means/counts/valid mask; không chứa full token-to-token matrices. Mean heads → content queries → equally weighted valid questions. Empty/invalid được audit, không chọn lại câu.
- Probing giữ generation nguyên IDs, kể cả internal specials trong context. Causal có26 conditions, zero trước block0, không hard-prune và không sinh đáp án mới. `Comp/Sgap=-expm1(s_changed-s_base)`, `s=mean logp` trên content tokens. Đây là geometric-mean probability ratio, không phải whole-answer probability; giữ số âm/outliers. Random-K (default64, `CAUSAL_TOP_K` in Cell2) ba lần dùng chung giữa layers.
- Localization chỉ exact unique literal phrase trong output, align original IDs; global peak trên1.536 positions. Accuracy=correct/eligible, coverage=eligible/all annotated targets. Hit là đúng camera và tâm ô16×16 trong inclusive bbox, không segmentation/object-detection accuracy. Zero maps/ties giữ trong denominator và có flags. Bbox chưa được duyệt ảnh trực quan; exact text không chứng minh semantic correctness.
- Best-layer-group montage là minh họa hậu nghiệm, không independent validation. Chỉ tải các target/peak camera images được chọn. Nếu download lỗi, numeric results vẫn giữ; chờ thủ công rồi rerun riêng cell montage.

## Resume, vẽ lại và tải về

- `RUN_MODE='auto'`: mới→measure, partial→resume, có complete manifest→plot. `measure` từ chối run cũ; mismatch identity phải chọn output mới, không sửa fingerprint.
- Ngắt cell wait không hủy workers. Rerun **Cell5** để reconnect; không pull khi workers còn chạy.
- Sau session bị ngắt: khôi phục **toàn bộ output**, cùng inputs/model/cache tương thích rồi Run All. Chỉ final ZIP không đủ để resume partial journals.
- Để finalize shards đã đo xong: Cell1→Cell2→Cell6, không cần prepare/launch.
- Vẽ lại: Cell1→Cell2 với `RUN_MODE='plot'`→các cell hình→ZIP. Không cần model/cache payload hoặc GPU. Thay plotting không buộc đo lại.
- ZIP không nén có attention/reduced results, responses, numeric summary/audit, figures/captions và provenance. Không gồm model, projected cache, work shards, toàn bộ ảnh nguồn. Giải nén trước khi dùng memmap.
- Prompt cần khoảng7GiB cho shards+final+ZIP, cộng pinned base và merged artifact. Không tự xóa artifacts.

## Kiểm chứng và giới hạn

Chạy `python -m pytest tests -q`. Các tests fixture kiểm tra merge/parity, QKV/GQA/RoPE, same-prefix replay, predecessor scoring, masks/specials,26conditions/resume, literal localization, image orientation, weighted aggregation, export corruption và notebook reproducibility.

CPU tests **không chứng minh** checkpoint thật/batch16 vừa T4 hoặc tốc độ thực tế. Notebook phải chạy GPU preflight thành công; không fallback CPU/math backend hoặc giảm batch âm thầm.

Không triển khai attention tổng hợp, Top-K benchmark/pruning, teacher-target export, predictor/MLP, selector, training hoặc upload HF trong các notebook này.

`CAUSAL_TOP_K=64` controls causal top/bottom/random sets independently of benchmark K. Choose a fresh output directory when changing K; never mix selections or journals from different K values.
