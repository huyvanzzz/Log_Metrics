# internvl_drivelm_official_eval

Chấm tập test 90/5/5 (189 frame) bằng đúng `challenge/evaluation.py` của DriveLM (commit `1de72a74`).

## Thành phần
- `vendor/drivelm/`: `evaluation.py`, `convert_data.py`, `LICENSE` giữ nguyên từng byte. `gpt_eval.py` chỉ khác dòng 13: key lấy từ `OPENAI_API_KEY`. `demo/` là file mẫu của DriveLM.
- `data/`: tập chấm đã dựng sẵn (`test_eval.json`, `id_map.jsonl`, `mc_questions.jsonl`, `manifest.json` có hash). Gồm 4.882 câu, trong đó 543 câu A–D.
- `build_eval_set.py`: dựng lại `data/` từ `test.jsonl` + `v1_1_train_nus.json` + `v1_1_val_nus_q_only.json` (đều kiểm hash).
- `mc_generate.py` + `notebooks/kaggle_internvl_drivelm_official_mc.ipynb`: sinh câu trả lời A–D trên GPU (`--limit 50` là bước thử).
- `predictions.py`: ghép `output.json`. Câu thường lấy từ file dự đoán natural-EOS, câu A–D lấy từ `mc_predictions.jsonl`. File có trường `quota` bị từ chối.
- `score.py`: chạy `evaluation.py` chính thức. `report.py`: báo cáo kèm số câu thực sự được chấm sau bộ lọc graph.

## Chạy chấm (máy cục bộ, cần Java)
```
pip install -r internvl_drivelm_official_eval/requirements_score.txt
python -m internvl_drivelm_official_eval.predictions --eval-set internvl_drivelm_official_eval/data \
  --test-jsonl <test.jsonl> --predictions json/predictions.jsonl --mc-predictions <mc_predictions.jsonl> --output output.json
set OPENAI_API_KEY=...   (PowerShell: $env:OPENAI_API_KEY='...')
python -m internvl_drivelm_official_eval.score --output-json output.json \
  --test-eval internvl_drivelm_official_eval/data/test_eval.json --results results.json
python -m internvl_drivelm_official_eval.report --results results.json --output-json output.json \
  --eval-set internvl_drivelm_official_eval/data --out-dir report/
```
`--gpt-stub 50` chạy offline với điểm GPT giả, chỉ để kiểm tra; báo cáo sẽ ghi rõ là không phải điểm chính thức.

## Bộ gộp val + test (399 frame)
- `data_val_test/`: cùng luật chọn câu, gồm cả val (210 frame) và test (189 frame): 10.531 câu, trong đó 1.222 câu A–D. Phần test giống hệt `data/` (cùng id, cùng lựa chọn A–D), phần val dựng riêng với `eval_id` cộng thêm 16.817 để không trùng.
- Dựng lại: `python -m internvl_drivelm_official_eval.build_merged_eval_set --test-jsonl <test.jsonl> --val-jsonl <val.jsonl> --train-json <v1_1_train_nus.json> --val-json <v1_1_val_nus_q_only.json> --output internvl_drivelm_official_eval/data_val_test`
- Đây là "val+test của chia 90/5/5", không phải tập test 5% của EM-VLM4AD. Chỉ cần sinh dự đoán cho đúng các câu có trong `id_map.jsonl` (không phải toàn bộ 36.602 câu): val còn thiếu 4.970 câu thường + 679 câu A–D.

## Sinh dự đoán + attention cho bộ gộp (`val_test_run.py`)
- `notebooks/kaggle_internvl_drivelm_val_test_eval.ipynb` đọc `val_test.jsonl` (HF `main`, ghi commit đã resolve), rồi: dựng cache 399 frame (chép frame có sẵn, trích frame thiếu), trích attention 24 layer P_last + prior_q cho cả 10.531 câu, sinh Full_1536 cho val và mọi câu A–D, đối chiếu mẫu test, ghép `output.json` 10.531 id và `generation_report.json`.
- Mặc định `REUSE_TEST_PLAIN = False`: sinh cả 10.531 câu bằng cùng adapter. Nếu đặt `True`, câu test thường (4.339) dùng lại `json/predictions.jsonl` (`REUSED_PLAIN_PATH`). File này không ghi adapter commit hay cấu hình cắt tỉa, nên notebook sinh lại `CHECK_COUNT` câu (có seed) và in tỉ lệ trùng. Phải xác nhận file này là Full_1536 trước khi chấm.
- `SMOKE_FRAMES = 4` chạy thử toàn bộ đường ống vào thư mục riêng. Phần GPU (dựng cache, attention, sinh) chưa được chạy thật khi viết; kiểm cục bộ chỉ gồm test giả lập, tokenize thật 10.531 câu, và chấm thử `output.json` với `--gpt-stub 50`.
- Chấm: `python -m internvl_drivelm_official_eval.score --output-json output.json --test-eval internvl_drivelm_official_eval/data_val_test/test_eval.json --results results.json`.
