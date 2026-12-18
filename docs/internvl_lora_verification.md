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
  again (the review notes were removed from branch `drivemm-7b`; see git history, commit `ef02528`).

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

## Follow-up: cold resume and execution backend

External review identified two real resume defects: a fresh runtime attempted to
import the old backend without preparing it, and backend was part of the semantic
profile hash. Both were reproduced by failing regression tests before correction.

- Each cold resume now calls `prepare_backend()` for the current runtime.
- Semantic profile locks microbatch, GAS and checkpointing; backend is an
  execution choice recorded per attempt, outside the training fingerprint.
- Regression tests cover FA2 → SDPA and SDPA → FA2, unchanged checkpoint identity
  and optimizer/cursor restoration, while batch/GAS/checkpointing changes fail.
- A live worker's backend cannot be changed underneath that attempt.
- Both native preflights use two short real samples of distinct lengths, checking
  right padding. This is verified against the real native tiny model on CPU;
  current-GPU kernel parity remains a runtime gate.
- Notebook wait now displays a separate validation batch progress bar.
- Publishing reads either `KAGGLE_API_TOKEN` or the username/key pair from Secrets;
  tests cover optional missing secrets and ensure values are not printed.
- New notebooks were regenerated; existing benchmark inference remains unchanged.

Final follow-up suite: **196 passed, 6 warnings in 67.92 seconds** using
`python -m pytest tests -q`. Compile checks and `git diff --check` passed.
No GPU run, live publishing or source push occurred during this fix.
Earlier-source runs remain source-locked; no existing fingerprint or checkpoint
manifest is silently rewritten to permit a code-version migration.
