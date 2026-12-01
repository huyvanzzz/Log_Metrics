# InternVL LoRA implementation verification

Implementation is in `D:\AD\Visualize-InternVL2_5-2B`, branch
`internvl2-5-2b-benchmark`. Existing uncommitted cleanup was preserved.
The original `D:\AD\Visualize` checkout was not modified.

## Executed locally

- Before implementation: active suite **118 passed**.
- Final command: `D:\AD\Visualize\.venv\Scripts\python.exe -m pytest tests -q`.
  Result: **183 passed, 6 warnings, 61.17 seconds**.
- Warnings concern SentencePiece/protobuf deprecations and CPU-only pinning;
  no tests were skipped or failed in that run.
- Python compile checks and `git diff --check` passed. Git reports only its
  existing LF/CRLF normalization warnings for touched tracked files.
- Both new notebooks parse and regenerate exactly from their builder; saved
  execution counts are null and outputs empty.
- Actual pinned native tokenizer smoke uses `sentencepiece==0.2.1`,
  `protobuf==4.25.8`, Transformers 4.46.3 and tokenizers 0.20.4.
- An additional native input smoke streamed one actual prepared record from
  each split. Full native conversation, slow/fast IDs, answer/EOS labels and
  compact storage passed. Sequence lengths were train1655/val1651/test1650,
  supervised counts5/3/3. Temporary inputs were removed after closing memmaps.
- Native tiny InternLM2/PEFT fixtures verify selected-head loss and gradients,
  packed QKV/GQA, BF16 base/FP32 adapters and checkpoint dropout behavior.
- Native full-size architecture instantiated on meta verifies 24 layers,
  120 targets and exactly 31,457,280 trainable LoRA parameters.
- A real-file fixture covers cache commits → training/validation → best adapter
  → all seven corpus metrics → ZIP, with no feature payload in the ZIP.
- Cold-session resume fixture changes local output directory, restores optimizer
  and RNG, matches continuous-run final weights exactly, and retains both
  attempts' log/provenance records on Drive-like storage.
- Cache tests cover corruption/orphans, mapping, disjoint writes, locking,
  read-only receipts, profile/resume workers, missing-only image transfers and
  publish payload allowlists/hardlinks.
- PEFT checkpoint test forbids base-config network lookup and verifies only
  LoRA tensors are saved. Frozen embeddings are explicitly excluded.
- Independent review's durable execution-history finding was fixed and reviewed
  again; details are in `lora_review_notes.md`.

## Compatibility and remaining runtime checks

Existing benchmark inference modules (`adapter`, `cache`, `config`, `inputs`,
`preflight`, `runtime`, `worker`) were not changed. Its notebook was regenerated
only to embed expanded live-worker source-pull protection. The previously
existing cleanup changes in its scorer/report/workflow were retained.

No full weights/images/cache payload were downloaded, no dataset was published,
and no training was run on external GPUs in this implementation session.
Full-corpus tokenizer parity, actual A100/G4 fused kernels, microbatch memory fit,
cache extraction throughput and live Kaggle API publishing/download remain
explicit notebook checks. Calibration includes a 360 MiB optimizer/workspace
reservation for the production LoRA size; measured throughput is still not known.

Before full training, the notebook presents the actual hardware profile and
requires the user's explicit profile approval as specified in the accepted plan.
No source commit, push, merge or worktree deletion was performed.
