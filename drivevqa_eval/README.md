# drivevqa_eval

Standalone scorer for the 16,817-question DriveLM test set (`huyvanzzz/prepared_data`,
`test.jsonl`, revision `d2a6914f681dbb9148c4ac11e6fa92452010506e`). It needs only Python,
Java and `pycocoevalcap==1.2`; it imports nothing from the rest of this repository, so the
folder can be copied into another project as is.

```
pip install -r drivevqa_eval/requirements.txt          # needs Java on PATH
python -m drivevqa_eval --predictions predictions.jsonl --output metrics.json
```

```python
from drivevqa_eval.score import score_rows
result = score_rows(rows)        # rows: list of dicts, see below
```

## Input

One row per question, 16,817 rows, JSONL for the command line. Each row needs:

| field | |
|---|---|
| `sample_id` | `test-0` … `test-16816`, each exactly once |
| `prediction` | generated answer (string) |

`eval_id`, `question` and `reference` are optional; when present they must equal the answer key.
Other fields (`generated_ids`, `stop_reason`, …) are ignored. A row with a `quota` field is rejected:
that marks length-constrained generation, not a natural answer. Any missing, extra or duplicate
`sample_id` is an error. Generate with a limit of 512 new tokens; the scorer does not drop or
truncate anything.

## Output

`score_rows` returns:

- `metrics`: `BLEU-1`…`BLEU-4`, `METEOR`, `ROUGE-L`, `CIDEr`, raw values.
- `metrics_display`: same, rounded; no ×100, and CIDEr divided by 10 (so every value is near 0–1).
- `acc`: `overall`, `yes_no`, `labels` and `by_type`, each with `correct`, `count`, `acc` and
  `majority_baseline`.
- `diagnostics`: row count and number of empty predictions.
- `scoring_identity`: library version, SHA-256 of the scorer, tokenizer and METEOR/CoreNLP jars, Java
  version and the answer-key SHA-256, so two result files can be shown to come from the same scorer.

## What is computed

**Language metrics** follow the EM-VLM4AD evaluation: `pycocoevalcap` `COCOEvalCap.evaluate()` with
the PTB tokenizer (lower-cased, punctuation removed), then BLEU-1..4, METEOR, ROUGE-L and CIDEr
once over all 16,817 questions. SPICE is skipped, as the EM-VLM4AD README recommends. Control
characters and line separators inside a text become spaces, because the Java tokenizer reads one
sentence per line and would otherwise shift every following sentence; the scorer also checks that
the tokenizer returns exactly one sentence per id.

**ACC** is exact string match (`prediction == reference`, no tokenizer, no case folding) on the
7,525 questions whose answers come from a closed vocabulary. They are marked in
`data/test_key.jsonl` by `acc_type`, like the tags in DriveLM's `test_eval.json`:

| `acc_type` | questions | answers |
|---|---|---|
| `yes_no` | 4,882 | `Yes.` / `No.` (every template whose answers are only these two) |
| `future_state` | 672 | 9 labels |
| `observed_status` | 672 | `Moving.` / `Stationary.` |
| `moving_status` | 354 | `Going ahead.`, `Turn left.`, `Turn right.` |
| `traffic_signs_pair` | 378 | 6 fixed sentences |
| `traffic_signal` | 189 | 11 labels |
| `target_action` | 189 | 5 labels |
| `traffic_element_front` | 189 | 3 fixed sentences |

`yes_no` and the other seven types are also reported as two groups (`yes_no`, `labels`).
`majority_baseline` is the accuracy of always answering, for each question template, the most
frequent ground-truth answer of that template.

## Answer key

`data/test_key.jsonl` holds `sample_id`, `eval_id`, `question`, `reference` and `acc_type` for every
question; `data/manifest.json` records the source file, the counts per type and the SHA-256 of the
key. The scorer checks that SHA-256 on every run and stops if the key was edited. To rebuild both
files from the pinned test file (selection uses only ground-truth answers):

```
python -m drivevqa_eval.build_key [--test-jsonl path/to/test.jsonl]
```
