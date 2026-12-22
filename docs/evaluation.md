# Evaluating predictions

Every experiment that produces predictions on the 16,817-question test set is scored with
`drivevqa_eval` (see `drivevqa_eval/README.md`):

```python
from drivevqa_eval.score import score_rows
result = score_rows(rows)
```

or `python -m drivevqa_eval --predictions predictions.jsonl --output metrics.json`.

It reports BLEU-1..4, METEOR, ROUGE-L and CIDEr with the PTB tokenizer, as in EM-VLM4AD, plus ACC on
the 7,525 closed-answer questions. The older scorer in `internvl_benchmark/scoring.py` (no PTB, no
ACC) is kept only for code that predates `drivevqa_eval`.

`tests/test_scorer_guard.py` fails when a file outside that older code imports `internvl_benchmark.scoring` or
`internvl_benchmark.report`. Use `drivevqa_eval` in new packages and notebooks.
