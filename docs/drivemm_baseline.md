# DriveMM-7B baseline (no pruning) on Colab

Package `drivemm_baseline/`, notebook `notebooks/colab_drivemm_baseline.ipynb`, builder
`scripts/build_drivemm_baseline_notebook.py`, tests `tests/test_drivemm_baseline.py`.

It answers all 16,817 test questions with DriveMM-7B from the cached vision features (no images, no SigLIP tower),
scores them, and records peak **VRAM, RAM and disk** per stage. Run it on an **L4** (24 GB, like an RTX 4090; only the
speed differs) to judge whether a 24 GB card with little RAM/disk can run the model. A100 and G4 (RTX PRO 6000) use
the same notebook.

## What it does

| Step | Detail |
|---|---|
| Cache | `kagglehub.dataset_download` of a **public, pinned** Dataset version (`CACHE_DATASET = 'owner/dataset/versions/N'`), file by file to local disk (files at the dataset root or in `drivemm_test_cache/`), then `drivemm_cache.cache.CacheReader` validates every hash. |
| Model | `DriveMM/DriveMM@9a1dee68`: the 4 shards (16.9 GB) plus config/tokenizer, size and LFS sha256 checked against the Hub. The SigLIP tower is **not** built (`mm_vision_tower` removed from `mm_tunable_parts`, `delay_load=True`); `encode_images` is the identity because the cache already holds its output. fp16, sdpa. |
| Prompt | Same as the MVPruner/Prune2Drive forks: `multi_prompt + "<image>" + question + "<image>"` (no `[8:]`: the questions have no `<image>\n` prefix), official `preprocess_llama3` (its source file is sha256-checked), last token dropped, the two sentinel `-200` markers removed, so each prompt has exactly 6 image tokens. The prompt token ids equal the fork's on 200 real questions. |
| Decoding | Greedy (`do_sample=False, temperature=0`), `max_new_tokens=1024`, eos `128001/128008/128009`. |
| Batching | Questions of one frame are batched together (shortest prompts first, left padding). Calibration tries batch 1, 2, 4, 8, ... on the 64 longest prompts, generating `min(longest reference answer in tokens, 1024)` tokens, stops at the first OOM, prints the table and **runs with the fastest size that fits**. `BATCH_SIZE` overrides it. |
| Resume | Predictions are committed per batch as sha256 receipts in `DRIVE_RUN`; rerun the same cells after a Colab disconnect. A different cache, model, questions, prompt or code refuses to reuse the folder. An OOM during generation stops with advice to set a smaller `BATCH_SIZE`. |
| Score | `internvl_benchmark.scoring.score_rows` (BLEU-1..4, METEOR, ROUGE-L, CIDEr; needs Java, installed by the notebook if missing). Not the server. |

## Outputs in `DRIVE_RUN`

`metrics.json`, `predictions.jsonl`, `calibration.json`, `resources.json` (per-stage seconds, process RSS peak, system
RAM used peak, disk used peak/growth, GPU memory used peak and torch allocated/reserved peaks for `load_model`, each
calibration batch and `generation`), `status.json`, `receipts/`. The last cell prints the peak table and a batch-1 row
(the worst case for a 4090).

## Run

1. Push branch `drivemm-7b`. Upload the cache folder as a **public** Kaggle Dataset and note `owner/dataset/versions/N`.
2. Colab: GPU L4 (or A100/G4), open `notebooks/colab_drivemm_baseline.ipynb`, set `CACHE_DATASET`, run the cells in order.
   The notebook installs `transformers==4.46.3` / `tokenizers==0.20.3` on top of Colab's torch (kept by constraints) and the
   official `llava` package with `--no-deps`. An optional Colab secret `HF_TOKEN` is used for faster Hub downloads; it is never printed.

## Notes

- The official `LlavaLlamaForCausalLM.forward` has no `num_logits_to_keep`, so prefill builds logits for the whole ~4.6k-token
  prompt (about 1.2 GB per sample in fp16): the VRAM peak is at prefill and grows with the batch.
- `generate` needs `modalities=['image'] * batch` (otherwise the official code silently keeps only the first sample) and
  `tokenizer_padding_side='left'` for batches above 1; `drivemm_baseline.model.generate_batch` sets both.
- Not measured locally: real weights, GPU speed and the peak numbers. Those come from the Colab run.
