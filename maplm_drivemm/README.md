# DriveMM on MAPLM v1.5

This benchmark runs the pinned `DriveMM/DriveMM` checkpoint zero-shot on MAPLM v1.5. Each frame contributes four independent prompts (`SCN`, `QLT`, `LAN`, `INT`). The test split has 1,500 frames and 6,000 questions.

`front-bev` uses the front camera and LiDAR BEV. `all` adds the rear-left and rear-right cameras before BEV. Each image has its own slot in the DriveMM prompt, followed by the question and choices. The model produces the choice text or lane count with greedy decoding. The scorer uses the first option whose text appears in the answer, case-insensitively, following MAPLM's public scorer. Unmatched predictions count as incorrect. The report includes accuracy by type, QNS across questions and FRM across frames. [MAPLM scorer](https://github.com/LLVM-AD/MAPLM/blob/main/baseline/evaluation/utils.py)

## Setup

In a Linux CUDA environment such as Colab, start from a checkout of this repository. Use a Python 3.12 environment with a compatible CUDA build of PyTorch and torchvision already installed. Run commands from the repository root.

```sh
python -m pip install -r maplm_drivemm/requirements.txt
python -m pip install --no-deps 'git+https://github.com/zhijian11/RoboTron-Drive.git@d384f4363f1a882c8e92e96eb60268c84f879eac'
```

The runner downloads the pinned MAPLM annotation and only the selected images as needed. Pass `--dataset-dir /path/to/snapshot` to read a local copy with paths such as `data/test/test.json` and `data/test/images/...`. The default checkpoint location is `maplm_drivemm_model` next to the run folder. Pass `--model-dir /path/to/checkpoint` to reuse the pinned checkpoint from another location. The runner verifies checkpoint files against the Hub.

The checkpoint needs about 16.9 GB on disk, plus space for source images in the Hugging Face cache. The runner encodes one frame at a time and shares its features across its questions. Both the vision encoder and language model reside on the GPU during inference.

## Four-view feature cache

Open [the Kaggle cache notebook](kaggle_maplm_test_cache.ipynb), enable Internet and select a GPU. Use two separate saved runs with `PART_GROUP=1` and `PART_GROUP=2`. Each run writes two 375-frame parts to `/kaggle/working`, about **16.7 GiB** total per run. By default each part contains one `features.npy` of about **8.34 GiB** plus metadata. With two T4s, the parts run in parallel. Attach both saved outputs to the benchmark and pass a `--feature-cache` argument for each of the four part directories. [Kaggle notebook output limit](https://www.kaggle.com/docs/notebooks)

The [Colab version](colab_maplm_test_cache.ipynb) saves the full `test` cache to `MyDrive/MAPLM_DriveMM/cache_test_all` in one run. Both notebooks use the pinned MAPLM annotation and the same DriveMM SigLIP and projector as the DriveLM cache. The Kaggle version accepts an attached MAPLM snapshot under `DATASET_DIR` or downloads the pinned images from Hugging Face. Only the vision checkpoint shard is needed when building the cache.

The full cache takes about **33.4 GiB**. Feature arrays have shape `[frames, 4, 729, 4096]` in FP16 and are ordered front, rear-left, rear-right, LiDAR BEV. The manifest records model, dataset, view order and SHA-256 checksums. The Colab notebook and the CLI default to 32-frame shards. A single-file Kaggle part is committed once it is complete, so an interruption can repeat that part. To finish an existing sharded Kaggle run, set `SINGLE_FILE=False` and keep the same `SHARD_FRAMES`. You can then pack the finished part into one file without encoding again.

```sh
# Build the cache from the pinned Hub data. Use a persistent output path.
python -m maplm_drivemm.build_cache --split test --output /path/to/cache --work-dir /path/to/scratch

# Pack an existing part on scratch disk, leaving the original shards in place.
python -m maplm_drivemm.pack_cache /path/to/sharded_part /path/to/new_single_file_part

# Smoke test two cached test frames, then use a fresh output folder for the full run.
python -m maplm_drivemm --split test --feature-cache /path/to/cache --limit 2 --output inference_outputs/maplm-cached-smoke
python -m maplm_drivemm --split test --feature-cache /path/to/cache --batch-size 2 --output inference_outputs/maplm-cached-test
```

With `--feature-cache`, the runner defaults to all four views, validates the selected cache shards in a separate stage, and loads one frame of projected features at a time. When multiple parts are attached, it joins them by the pinned frame IDs and ordered image paths and rejects duplicate or missing frames. The benchmark uses the DriveMM language model without loading SigLIP or decoding source images. Keep the cache and run output in separate folders.

## Run

```sh
# Read the annotation and inspect the first prompt without GPU or weights.
python -m maplm_drivemm --inspect

# Generate and score four questions on one validation frame.
python -m maplm_drivemm --split val --limit 1 --output inference_outputs/maplm-smoke

# Full test with front camera and BEV.
python -m maplm_drivemm --output inference_outputs/maplm-front-bev

# Full test with all four images.
python -m maplm_drivemm --views all --output inference_outputs/maplm-all
```

Reuse the same command and output directory to resume from completed batches. Choose a new output directory when changing the split, view configuration, frame limit or generation settings. Use a persistent output directory on Colab to keep receipts after a runtime disconnect. Batch size defaults to one and can be changed with `--batch-size` when resuming.

`predictions.jsonl` contains raw completions, parsed option indices and correctness. `metrics.json` includes percentages, counts and unmatched outputs. `resources.json` records model setup and inference resource peaks. The inference stage includes image retrieval, preprocessing, visual encoding and text generation.
