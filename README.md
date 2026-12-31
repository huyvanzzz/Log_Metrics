# InternVL2.5-2B (LoRA): driving-specific visual token pruning

Branch `duong-ablation`: a minimal branch with only the code the notebooks below need.
Full guide: [docs/internvl_driving_pruners.md](docs/internvl_driving_pruners.md).

Kaggle notebooks (Internet + T4 x2):

1. [MAP predictor training](notebooks/kaggle_internvl_map_train.ipynb), producing `predictor/best.pt` (MAP baseline only).
2. [Direct pruning](notebooks/kaggle_internvl_direct_pruning.ipynb): Sum24 vs MAP-QCTS top-K vs MAP-QCTS + Eq. 4 at 153 and 76 visual tokens (no predictor), with a smoke-test mode.
3. [Prune2Drive TPE ratio search](notebooks/kaggle_internvl_prune2drive_tpe.ipynb) (optional).
4. [Benchmark: Prune2Drive / MVPruner / MAP](notebooks/kaggle_internvl_driving_pruners_benchmark.ipynb).
5. [PruneSID-Dyn benchmark](notebooks/kaggle_internvl_prunesid_benchmark.ipynb) (guide: [docs/setup/prunesid.md](docs/setup/prunesid.md)).
6. [SUM24 checks](notebooks/kaggle_internvl_sum24_checks.ipynb), kept unchanged from the main project
   (guide: [docs/internvl_sum24.md](docs/internvl_sum24.md)); it still pulls source from its own branch.

Shared infrastructure kept from the main project (used, not changed): `internvl_analysis` (merged LoRA model,
projected cache, test prompts), `internvl_benchmark` (prompt template, fusion, scoring, storage),
`internvl_lora` (pinned DriveLM sources, cache reader) and, for SUM24, `internvl_topk_benchmark` and `data/drivelm_attention_v1`.

Tests: `pytest tests -q` (CPU; transformers 4.46.3).
