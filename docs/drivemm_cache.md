# DriveMM test feature cache

Package `drivemm_cache/`, notebooks `notebooks/kaggle_drivemm_test_cache.ipynb` (build the cache) and
`notebooks/kaggle_drivemm_cache_parity.ipynb` (check it against the official model), builder
`scripts/build_drivemm_cache_notebooks.py`, tests `tests/test_drivemm_cache.py`.

## What it stores

`features.npy`: fp16 `[189, 6, 729, 4096]` (~6.3 GiB), the output of DriveMM's `encode_images` for every test frame:
SigLIP so400m with its last encoder layer deleted, `hidden_states[-1]` (the penultimate layer of the original tower,
before `post_layernorm`), then `mm_projector` (`mlp2x_gelu`). Camera order Front, Front-Left, Front-Right, Back,
Back-Left, Back-Right; 729 tokens per camera are the 27x27 patch grid in row-major order. The `image_newline` token that
DriveMM appends after each camera is **not** stored. `index.json` maps a frame key (sha256 of its six paths, as in
`internvl_benchmark.cache.frame_key`) to a row. `manifest.json` holds the provenance and every hash.

Read it with `drivemm_cache.cache.CacheReader(folder)` (validates every hash first) and `reader[camera_paths]`.

## Sources (all pinned)

| Input | Where from | Check |
|---|---|---|
| Weights | `DriveMM/DriveMM` @ `9a1dee6854e5bf4384f37cd77a8806d340bb0940`: `config.json`, `model.safetensors.index.json`, `model-00004-of-00004.safetensors` (holds all 425 vision/projector tensors) | sha256 of the three files; config values the path depends on |
| Vision code | `zhijian11/RoboTron-Drive` (official DriveMM) @ `d384f4363f1a882c8e92e96eb60268c84f879eac`: `siglip_encoder.py`, projector `builder.py`, `pooler_projector.py`, vendored byte for byte in `drivemm_cache/vendor/` | sha256 at import |
| Frames | `huyvanzzz/prepared_data` test.jsonl (16,817 questions, 189 frames) | sha256; camera keys and channel names |
| Images | the Kaggle input folder only (`IMAGE_INPUT`), found by path then by unique file name; never downloaded | sha256 of every image in the manifest |

The official loader builds the tower from `google/siglip-so400m-patch14-384`, deletes the last layer, sets the head to
Identity and then overwrites every remaining parameter with the DriveMM checkpoint (`mm_tunable_parts` includes the
vision tower, so it was fine-tuned). The cache builds the same cut tower from the default `SigLipVisionConfig` (equal to
Google's vision config) and loads every parameter strictly from the DriveMM shard, so Google's weights are not needed.
Both MVPruner and Prune2Drive use the same DriveMM checkpoint and numerically identical vision/projector code.

## Run

1. Push branch `drivemm-7b`. Kaggle: Internet + GPU T4 x2 (one GPU also works).
2. Cache notebook: set `IMAGE_INPUT`, run Cells 1-6. Each GPU encodes its frames one frame (6 images) per forward,
   fp16, and commits a receipt every `COMMIT_FRAMES` frames. After an interruption rerun Cells 3-5; committed frames are
   kept (another GPU count is fine). A different model, frame list, image set or pipeline refuses to reuse the folder.
3. Save the output folder as a Kaggle Dataset.
4. Parity notebook (once): attach the cache and the same images, run Cells 1-3. It builds the model with the official
   `llava` classes up to the LLM (official vision tower + projector, the checkpoint's tensors loaded over them, fp16;
   the LLM is a tiny stub, ~4 GB download) and requires bit-identical preprocessing and features on 5 fixed frames. Result: `parity_report.json`.

## Environment

Kaggle's CUDA torch is kept; `transformers==4.46.3` and `tokenizers==0.20.3` are installed (the official pins 4.43.1 / 0.19.1 have no wheel for Kaggle's Python 3.13; the SigLIP model code is vendored, transformers only supplies resize/activation utilities). Torch
differs from the official `2.1.2`; the versions and GPU name are recorded in the manifest. Bit-identity is only
expected between runs on the same GPU type and library versions, which is what the parity notebook compares.

## Verified locally (CPU)

The real shard loads strictly (425 bf16 tensors, 26 encoder layers, 419,251,744 parameters) and a 6-image frame gives
`[6, 729, 4096]`, finite. The tiny-tower tests show the cut tower's `hidden_states[-1]` equals the full tower's
penultimate hidden state exactly.
