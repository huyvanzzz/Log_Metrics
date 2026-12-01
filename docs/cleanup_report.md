# InternVL worktree cleanup — 2026-12-01

Only `D:\AD\Visualize-InternVL2_5-2B`, branch
`internvl2-5-2b-benchmark`, is changed. Git history and the main Visualize
checkout are untouched. No checkpoints, cached features or private ignored
artifacts are deleted.

## Inventory and decisions

`cleanup_inventory.json` records all 500 originally tracked files with original
SHA-256, keep/move/delete decision, destination and reason, plus inference
source hashes/library versions and a synthetic compatibility fingerprint.

- 43 files remain in the active project (some infrastructure files are updated).
- 279 files move byte-for-byte into `reference/smolvlm/`.
- 178 dashboard/log/DINOv2 and obsolete setup-plan files are deleted.
- Six shared helper/data-test files are copied into reference before changing
  active infrastructure. This retains historical builder/test dependencies.
- A reference-only pytest harness redirects the historical default dataset
  lookup to the one canonical frozen dataset; archived source/tests stay intact.
- The active scorer is extracted from the original scorer; only its CLI atomic
  writer import changes. No model, quota, batching or preflight logic changes.

The active package has no SmolVLM imports. Root tests exclude reference;
reference tests are invoked separately from their own root. Only the active
InternVL notebook remains in the top-level notebook directory.

## Compatibility

Inference identity uses unchanged adapter/preflight/inputs/config bytes and
selected measurement functions. The cleanup must preserve these hashes and
the resulting fingerprint, rather than rewriting stored run identities.
The scorer hash changes, so old predictions may be re-scored without generation.
Reporting and ZIP still accept historical completed batches.

Frozen DriveLM records, policy, audit and manifest remain byte-identical.
The active projected cache remains TEST-only; LoRA/training is not implemented.
Training from that cache requires frozen vision/projector and separate train/val
data. Training either vision or projector requires a different input pipeline.

## Validation

Baseline: 69 InternVL tests passed; 725 total tests collected before cleanup.
Active suite: **118 passed** (38.63 s), including native tiny-decoder end-to-end,
seven-metric parity, old measurement-state validation, notebook regeneration,
custom-output worker guards and byte/hash preservation.
Reference probing/scoring relocation checks: **18 passed** (32.39 s).
Reference dataset/predictor-data/diagnostic subset: **15 passed** (32.47 s).
All 608 reference tests collect from the archive root. The full run, started
before adding the relocation harness, finished with **606 passed, 2 failed**
(541.75 s), plus seven expected CPU-only pin-memory warnings. The failures were:

1. The old default dataset path (fixed by the reference-only harness).
2. A Windows `PermissionError` renaming a temporary prompt-store fixture. The
   same predictor-data/diagnostic subset passed separately; archived source was
   not changed to hide this filesystem failure.

Both exact failed cases were rerun after the full suite and **2 passed**.
This is not claimed as a single uninterrupted all-green 608-test run.

Independent review found the dataset relocation issue; the harness correction
was reviewed with no remaining important issue reported. `git diff --check`
passes. No branch was merged, no history was rewritten, and no push was made.

A separate inventory verification confirmed 279 moved file hashes, six copied
shared original hashes, eight canonical frozen-data hashes and all 178 deleted
paths. The original Visualize checkout still has only its pre-existing untracked
`figures4papers/`. Obsolete ignored DINO bytecode was preserved outside the
repository under the system temporary directory rather than deleted.
No real checkpoint or T4 GPU is available locally, so real Kaggle throughput,
GPU preflight and model outputs are not re-verified by this cleanup.
