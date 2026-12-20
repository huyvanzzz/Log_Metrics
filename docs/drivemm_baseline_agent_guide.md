# Agent guide: run the DriveMM-7B baseline on Colab

/kaggle/input/datasets/huyhuy12334/cache-drivemm-test

Read this before running or changing `drivemm_baseline/`. Longer background is in [drivemm_baseline.md](drivemm_baseline.md).

## Goal

Run **unpruned DriveMM-7B** on all 16,817 DriveLM test questions (189 six-camera frames) from the **cached vision
features** (no images), then report:

1. scores: BLEU-1..4, METEOR, ROUGE-L, CIDEr (`metrics.json`);
2. **peak VRAM, peak RAM, peak disk** per stage (`resources.json`).

The peaks are what the user needs: their teacher's RTX 4090 (24 GB VRAM, little RAM and disk) must run the model. **Measure the
peaks on an L4** (24 GB, same memory as a 4090, only slower). A100 and G4 (RTX PRO 6000, 96 GB) run the same notebook, but their
VRAM peaks are not what a 4090 would see, because batch size is chosen per GPU.

## What you need before starting

| Item | Value |
|---|---|
| Branch | `drivemm-7b` of `https://github.com/huyvanzzz/Log_Metrics.git`, **pushed** (the notebook clones it) |
| Feature cache | Public Kaggle Dataset holding `features.npy`, `index.json`, `manifest.json`, `README.md` (at the root or in `drivemm_test_cache/`), pinned as `owner/dataset/versions/N` |
| Questions | `huyvanzzz/prepared_data` test.jsonl, downloaded by the notebook from a pinned revision (sha256 checked) |
| Model | `DriveMM/DriveMM@9a1dee6854e5bf4384f37cd77a8806d340bb0940`, 4 shards, ~16.9 GB, downloaded by the notebook |
| Colab | GPU runtime (L4 for the peaks), Google Drive for the run folder, optional secret `HF_TOKEN` |

If `CACHE_DATASET` is not known, **ask the user**; do not guess a handle or upload the cache yourself.

## Run (Colab, `notebooks/colab_drivemm_baseline.ipynb`)

Run the cells in order. Cell 1 installs dependencies; if it says to restart the runtime, restart and rerun Cell 1.

| Cell | What it does |
|---|---|
| 1 Setup | clones the branch, installs `transformers==4.46.3`, `tokenizers==0.20.3` and the official `llava` package (`--no-deps`), keeps Colab's torch/torchvision/numpy |
| 2 Config | mounts Drive; set `CACHE_DATASET`; `BATCH_SIZE=None` (auto) or a positive integer; `PREPARED_INPUT` optional |
| 3 Cache | downloads ~6.3 GiB to `/content`, validates every hash |
| 4 Model | downloads ~16.9 GB, checks size and sha256 against the Hub |
| 5 Prepare | validates the cache against the questions, tokenizes the 16,817 prompts, writes `run.json` and `execution.json` |
| 6 Launch | starts the GPU worker as a subprocess (`python -m drivemm_baseline.worker`) |
| 7 Wait | progress bar; prints the calibration table once. Rerun to reconnect, the worker keeps running |
| 8 Score | installs Java if missing, scores with `internvl_benchmark.scoring.score_rows` |
| 9 Report | prints peak VRAM / RAM / disk per stage and the batch-1 worst-case row |

Results are in `DRIVE_RUN` (default `/content/drive/MyDrive/drivemm_baseline_run`): `metrics.json`, `predictions.jsonl`,
`calibration.json`, `resources.json`, `status.json`, `receipts/`.

### How batching works

- The worker first runs **calibration**: batch 1, 2, 4, 8, ... on the 64 longest prompts, generating
  `min(tokens of the longest reference answer, 1024)` tokens. It stops at the first OOM, prints a table, and **picks the fastest
  size that fits**, then runs with it. No manual step is needed.
- To force a size, set `BATCH_SIZE` in Cell 2 and rerun from Cell 5.
- If generation hits OOM later (a longer prompt than calibrated), the worker stops with a message. Set a smaller `BATCH_SIZE`
  and rerun Cells 5-7; finished batches are kept.

### Resume after a Colab disconnect

Rerun Cells 1-7 with the **same** `DRIVE_RUN`. Downloads go to local `/content` (lost on disconnect, fetched again); receipts and
calibration on Drive are kept. A different cache, model, question set, prompt or code makes the run folder refuse reuse; pick a
new `DRIVE_RUN` instead of editing files in it.

## Fixed decisions (do not change without asking the user)

- Prompt: `multi_prompt + "<image>" + question + "<image>"` (fork style, no `[8:]`), official `preprocess_llama3`, last token
  dropped, last two `-200` markers removed (6 image tokens remain). Token ids were checked equal to the MVPruner/Prune2Drive path.
- Decoding: greedy, `max_new_tokens=1024`, eos `128001/128008/128009`.
- fp16, `sdpa`, SigLIP tower **not loaded** (features come from the cache; `encode_images` is the identity).
- transformers 4.46.3 / tokenizers 0.20.3.
- Scoring uses the repo scorer, not the server.
- Cache comes from a public Kaggle Dataset through `kagglehub`, downloaded file by file to local disk.

## Rules for working here

- Reply to the user in Vietnamese. Do not decide for them; ask when unsure, and do not change things they did not ask for.
- **Run code locally before giving it to the user on Kaggle/Colab** (same Python minor version; fix local warnings first). Heavy
  multi-GB or GPU checks may run remotely instead; say so first.
- Never print `HF_TOKEN` or any credential.
- Do not commit or push unless the user asks. Ask before deleting anything.
- The notebook is generated: edit `scripts/build_drivemm_baseline_notebook.py`, then run
  `python scripts/build_drivemm_baseline_notebook.py`. The test suite fails if the notebook and builder differ.

## Local checks (CPU, no weights)

```
python -m pytest -q tests/test_drivemm_baseline.py tests/test_drivemm_cache.py
```

Needs `drivemm_baseline/requirements.txt` plus the official package (`pip install --no-deps git+https://github.com/zhijian11/RoboTron-Drive@d384f4363f1a882c8e92e96eb60268c84f879eac`).
Tests that need the Hugging Face Hub skip when offline; the scoring test skips without Java. They ran green on Python 3.12 and 3.13.

## Known facts that explain the design

- The official `forward` has no `num_logits_to_keep`, so prefill builds logits for the whole ~4.6k-token prompt (about 1.2 GB per
  sample in fp16). The VRAM peak is at prefill and grows with batch size.
- Official `generate` truncates the batch to `len(modalities)`; `generate_batch` passes `modalities=['image'] * batch`.
- Batches above 1 need `config.tokenizer_padding_side = 'left'`; set in `load_model`.
- `llava.train.train` imports deepspeed, so `preprocess_llama3` is read from the installed file (sha256 checked) and executed alone.
- The DriveMM config lists `mm_vision_tower` in `mm_tunable_parts`, which makes the official tower load even with `delay_load=True`;
  `load_model` removes it and asserts the model has no `vision_tower`.

## Not verified yet (report these honestly)

Real-weights loading on the real config, the real Kaggle Dataset download, GPU speed, the peak numbers, fp16 differences between
batch sizes, and the notebook on a real Colab runtime. If any of these fails, report the exact error and traceback to the user;
do not claim the baseline works until a full Colab run has produced `metrics.json` and `resources.json`.
