# InternVL dynamic token-budget router (CORN vs ordinal BCE)

Package `internvl_router/`, notebook `notebooks/kaggle_internvl_router.ipynb` (builder
`scripts/build_internvl_router_notebook.py`), tests `tests/test_router_*.py`. No existing package, notebook,
script or `json/` file is modified; the notebook reuses the analysis setup template **in memory**.

## What it does

A small router reads the projected cache `(6, 256, 2048)` of a frame and the question, and predicts one
K in {8, 16, 32, 64, 128, 256, 512} per question. The Top-K image tokens come from the existing Sum24
ranking (last-prompt-query attention export), cut before block 0 with the original RoPE positions, exactly as the
Sum24 Top-K benchmark does. Two routers are trained with the same recipe and compared: **CORN** and **ordinal BCE**.

## Run it

1. Commit and push the branch **including `router/`** (`router_nll.json` is 59 MB: GitHub warns above 50 MB but accepts it).
2. Kaggle: Internet + T4 x2. Attach (a) the **all-splits projected cache** (4,072 frames: 3,673 train + 210 val + 189 test, so
   it also serves the official test; no second cache) and (b) the last-prompt-query attention export used by Sum24.
3. Run the notebook cells in order. Cell 3 first checks the Sum24 export against the cache. If the export was measured on the
   test-only cache (the usual case), also attach it and set `TEST_CACHE_INPUT` **and** `PROJECTED_CACHE_INPUT` explicitly (auto-find
   cannot choose between two caches). Cell 3 then proves the mounted test cache is the exported one and compares the 189 test
   frames with the all-splits cache hash by hash (byte-identical = proven equal; otherwise it prints the numeric error and stops
   unless `ACCEPT_CACHE_DIFFERENCE = True`). Without `TEST_CACHE_INPUT` and with a mismatching export it stops with a clear message. Cell 9 writes `internvl_router_results.zip` (+ `.sha256.json`) and may be
   run at any time. Rerunning a wait cell reconnects to live workers. One session (<= 12 h) is assumed; there is no
   cross-session resume.

## Design

| Item | Choice |
|---|---|
| Label | first-pass K*: smallest K with delta-NLL <= -ln(tau), tau = 0.95 (configurable); none -> 512. Computed at load time from the raw `router/router_nll.json` (sha256 pinned). |
| Input | mean-pool 2x2 -> 8x8 = 64 tokens per camera (configurable `POOL`), camera + cell embeddings, all native question tokens through the frozen `tok_embeddings`, learnable [CLS]. |
| Backbone | 2-layer pre-LN Transformer, d=256, 4 heads, FFN 512, dropout 0.1, key-padding mask; head LN -> 256 -> 64 -> GELU -> 6. 2,224,582 parameters. |
| Loss | CORN (paper Eq. 5, normalised by the number of (sample, task) pairs, empty tasks skipped) and ordinal BCE (mean, no sample weights). |
| Decode | CORN: count of `cumprod(sigmoid) > thr`; BCE: count of `sigmoid >= thr`; thr = 0.5 (configurable). |
| Recipe | FP32, TF32 off, AdamW lr 1e-4, wd 0.05, ExponentialLR 0.9/epoch, clip 1.0, batch 64, 5 epochs, seed 42. GPU0 = CORN, GPU1 = BCE, in parallel. |
| Best epoch | lowest validation MAE of the class index, ties broken by validation loss (both losses). |
| Split | 80/10/10 over contiguous 8-frame time chunks inside each log, stratified by class x question type with a seeded local search; `prepare_report.json` stores the stratification error and the time gap to train for val/test **and the official test**. |
| FLOPs | prefill only, from the router onwards (router + pruned LLM), 2 FLOPs per multiply-add, ViT/connector excluded, `lm_head` on the last token only. The analytic router count equals `torch.utils.flop_counter` (tested). |
| Benchmark | each GPU runs one config over all 16,817 official test questions; rows are batched per K (no padding to a larger K); greedy, natural EOS, <= 512 new tokens, batch 8; BLEU-1..4, METEOR, ROUGE-L, CIDEr overall and per K. No base run: pass `BASELINE_RESULTS_INPUT` to put earlier base/fixed-K scores next to it. |

## Deviations and limits to know

* The frozen embedding is stored as a **subset** (only the vocabulary rows that occur in the train/test questions, fp16, with the
  sha256 of the full table recorded). The values are identical to the full table.
* `chunk_frames` is 8 (not 10): measured on the real labels, the nearest-train gap of the held-out frames then matches the
  official test (median 13-15 s vs 12.9 s) while the class-balance error stays at 1.4 %.
* The benchmark reports per-K metrics but not per question type: official test rows carry no question type.
* The 59 MB `router_nll.json` and the cache must match the Sum24 export's model/cache identities; mismatches stop the run.

## Tests

`D:/AD/Visualize/.venv/Scripts/python.exe -m pytest tests/test_router_*.py` runs on CPU without a GPU, model or cache
(labels/split, losses/model, FLOPs, training incl. bit-exact resume, benchmark journal/selection with a fake generator,
reporting, bundle, notebook). `tests/test_router_stage.py` launches real subprocess workers and needs POSIX
(skipped on Windows; it passes on Linux).

Not covered by CPU tests (first real exercise is on Kaggle): `prepare()` against the real cache/export/model, the
GPU workers, and `generate_batch` on a real model.
