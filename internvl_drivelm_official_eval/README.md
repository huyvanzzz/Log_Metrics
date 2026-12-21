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
