# Prune2Drive (T-FPS + NNI TPE) for DriveMM on MAPLM v1.5

This DriveMM adaptation searches four raw camera weights on a fixed sample of 500 MAPLM training QA pairs (125 per task). Each tuned RTX 4090 job selects its own winning trial. P1 image order is the order in `maplm_drivemm.prompt_study.IMAGE_ORDER`.

## Search and benchmark

- **Search** prunes before decoder layer 3. Each weight is uniform in `[0.01, 1]`. The first of 100 trials uses `[0.9, 0.9, 0.9, 0.9]` and contributes to TPE history. The optional `init` command remains a separate uniform-weight diagnostic.
- **Search budget** per view is `max(1, floor(729 * 0.1 * 4 * w_i))`. This adaptation keeps the existing four-view scale with entropy disabled. The initial trial retains 262 tokens per view (1,048 total). The raw sum matters during optimization.
- **Objective** is `QNS Accuracy - 0.05 * sum(w)`. MAPLM uses multiple-choice accuracy in [0, 1] as its reward. The original DriveLM script combines accuracy and a free-text language score. This adaptation uses the search bounds, start, iteration count and penalty magnitude from [Table 8](https://arxiv.org/pdf/2508.13305#page=13).
- **Test** prunes before layer 1. It divides the selected weights by their sum and allocates a fixed total by largest remainder in P1 order. No search penalty applies at test time. A single search can serve both targets in the CLI. The RTX 4090 jobs below run independent searches.
- **T-FPS** keeps the dtype of each hidden state. The first token is the most isolated by cosine distance. Pass `--tfps-seed 42` for a reproducible random first token per view. The generator resets at each evaluation.
- **Entropy experiment** is opt-in. Use `--use-entropy` for both optimization and test. Search then mixes normalized frame entropy and raw weights equally. Test mixes entropy and normalized weights equally while preserving the fixed total. `--entropy-cache` alone just supplies a cache path. Use separate output directories for experiments.

For a decoder of depth `D`, cut layer `k` and target mean pruning `p`, retain `round(2916 * (D * (1 - p) - k) / (D - k))` tokens after the cut. The first `k` layers see all visual tokens. [Author clarification](https://github.com/MinhaoXiong/Prune2Drive/issues/2)

| Target | Kept across four views | Pruned after cut | Pruned across 32 layers |
| --- | ---: | ---: | ---: |
| 90% | 207 | 92.90% | 89.998% |
| 95% | 56 | 98.08% | 95.015% |

## Additional Dependencies

In addition to `maplm_drivemm/requirements.txt`:

```sh
python -m pip install nni==3.0
# Optional for --use-entropy (a NumPy fallback is included)
python -m pip install scikit-learn
```

## Five-Stage Workflow

```sh
# 0. Sample fixed 500-QA manifest from MAPLM train (125 LAN / 125 SCN / 125 QLT / 125 INT, seed=42)
python -m maplm_drivemm.prune2drive sample \
  --dataset-dir /path/to/maplm_v1_5 \
  --output outputs/prune2drive

# (Optional, recommended for 100 trials) Precompute projected FP16 features for the 500-QA frames
python -m maplm_drivemm.prune2drive cache-features \
  --manifest outputs/prune2drive/opt_500_manifest.json \
  --model-dir /path/to/DriveMM \
  --dataset-dir /path/to/maplm_v1_5 \
  --output outputs/prune2drive/opt_cache

# 1. Full-token baseline on the 500-QA manifest
python -m maplm_drivemm.prune2drive baseline \
  --manifest outputs/prune2drive/opt_500_manifest.json \
  --model-dir /path/to/DriveMM \
  --feature-store outputs/prune2drive/opt_cache \
  --output outputs/prune2drive

# 2. Initial configuration [0.25, 0.25, 0.25, 0.25] before TPE search
python -m maplm_drivemm.prune2drive init \
  --manifest outputs/prune2drive/opt_500_manifest.json \
  --model-dir /path/to/DriveMM \
  --feature-store outputs/prune2drive/opt_cache \
  --output outputs/prune2drive

# 3. 100-trial TPE optimization (in-process NNI TpeTuner keeps DriveMM loaded once; use --runner nni for NNI Experiment)
python -m maplm_drivemm.prune2drive optimize \
  --manifest outputs/prune2drive/opt_500_manifest.json \
  --model-dir /path/to/DriveMM \
  --feature-store outputs/prune2drive/opt_cache \
  --runner inprocess \
  --num-trials 100 \
  --seed 42 \
  --output outputs/prune2drive

# 4. Select best-objective configuration and compute Pareto frontier
python -m maplm_drivemm.prune2drive analyze --output outputs/prune2drive

# 5. Evaluate fixed best view_importance on full MAPLM test set (1,500 frames / 6,000 QA; fixed budget per frame)
python -m maplm_drivemm.prune2drive test \
  --model-dir /path/to/DriveMM \
  --dataset-dir /path/to/maplm_v1_5 \
  --output outputs/prune2drive
```

Re-run `test` with `--pruning-percent 95` for the second budget (default 90). Each run saves separate `test_90_*` or `test_95_*` results and predictions. The unsuffixed files refer to the latest test.

Use `cache-entropy` instead of `cache-features` for the optional entropy experiment and supply `--entropy-cache` alongside `--feature-store`. The test split needs its own features or live images.

The in-process runner resumes the same search by replaying completed trials. Use a new output directory when moving from the old objective or changing the manifest, seed, entropy or T-FPS settings. A new NNI Experiment also needs a separate output directory.

## Logged Trial Fields (`trials.jsonl` & `trials.csv`)

Every trial logs:
- `trial_id`
- `view_importance`
- `sum_view_importance`
- `accuracy` (overall QNS Accuracy in `[0, 1]`)
- `task_accuracy` (`LAN`, `SCN`, `QLT`, `INT` in `[0, 1]`)
- `penalty` (`0.05 * sum(w_i)`)
- `objective` (`accuracy - penalty`)
- `mean_retained_tokens`
- `actual_pruning_ratio` (after the cut)
- `layer_average_pruning_ratio` (mean across decoder layers)
- `cut_layer`
- `elapsed_time`


## RTX 4090 jobs

Build the three standalone Bash scripts from the repository root with
`python -m maplm_drivemm.rtx4090_jobs.build --prune2drive .cache/prune2drive-jobs`.

| Job | Search before layer 3 | Test before layer 1 |
| --- | --- | --- |
| `no-tpe-90-95` | No search or train data | Equal weights, 90% then 95% |
| `tpe-90` | 100 trials on 500 train QA | Its best trial, 90% |
| `tpe-95` | 100 trials on 500 train QA | Its best trial, 95% |

Each job runs independently on one RTX 4090 with FP16 and batch size one QA.
Both searches use the same seed and sampling procedure. Compare the manifest hashes
and winning trial weights in the reports. The two searches can select different trials.
All four evaluations cover all 6,000 test QA pairs.

The launcher installs TPE dependencies, including `colorama`, in the job's private
packages directory. Both TPE jobs ask NNI for two trial vectors and feed synthetic
scores back during setup, before downloading any data. The check runs in a separate
process and does not count toward the 100 measured trials.

The MAPLM source is Kaggle `cunmincut/maplm-v1-5`, pinned to version 1.
The loader downloads individual files using Kaggle's public download endpoint.
It fetches the exact annotation and image paths needed by each job, with two workers.
Completed files are reused within the same job. Partial downloads are written under
a temporary name and renamed after success. Transient HTTP errors use backoff and
up to eight retries. The test annotation is validated against the existing SHA256.
DriveMM model weights still come from Hugging Face, with rate-limit retries.
Use `MAPLM_DATASET_DIR` to read a complete existing local dataset instead.
All downloads and partial files stay inside the job's verified scratch directory.

The launcher prints the unique persistent report path. Override its parent with
`MAPLM_REPORT_DIR` on persistent storage. Each benchmark writes `metrics.json`
and `predictions.jsonl` directly there under its own name. The top level keeps
`summary.json`, `launcher.log`, `setup.log` and `job.log`. Each tuned job’s `tpe/` directory keeps
the manifest, raw and CSV trials, selected weights, and per-trial predictions.
Each completed prediction batch is flushed so a failed run retains partial results.

Temporary model downloads, projected training features, packages and data are
isolated under a fresh `maplm-p2d-<variant>.XXXXXXXX` directory in scratch. The EXIT handler
checks path, ownership, device, inode and owner marker before cleaning that directory.
It also handles HUP, INT and TERM. SIGKILL and node loss can interrupt cleanup.
