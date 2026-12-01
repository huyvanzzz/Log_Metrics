# InternVL2.5-2B: Kaggle cache → Colab LoRA

Use branch `internvl2-5-2b-benchmark` in this worktree. Commit/push the implementation
before running either notebook: their first cell clones/pulls that branch. Existing
benchmark experiments and their reference-length timing quotas are unchanged.

## 1. Build the cache on Kaggle

Open [the cache notebook](../notebooks/kaggle_internvl2_5_2b_projected_cache.ipynb).
Enable **Internet + T4 x2**. Add Secret `KAGGLE_API_TOKEN`, or the pair
`KAGGLE_USERNAME` and `KAGGLE_KEY`, and grant the notebook access. Set
`DATASET_HANDLE` to your own `owner/dataset-slug`.
Other source paths may stay empty; they use pinned HF artifacts.

Run cells in order. The notebook validates full prepared splits, downloads only
the 24,432 required images with eight concurrent downloads, and builds projected
features for 4,072 six-camera groups. It profiles 1/2/4 groups per GPU and records
the fastest passing profile. Workers never instantiate the language model.

The output is FP16 `[4072,6,256,2048]`, 23.86 GiB, under
`/kaggle/tmp/internvl_lora_cache`. The payload is scratch, **not Save Version output**.
Finish the final publish cell before ending the session. It creates a public Kaggle
Dataset with `projected.npy`, `index.json`, `manifest.json`, `README.md`; no Q/A,
tokenized training inputs, checkpoint weights or image copies. Hardlink staging
does not duplicate the 23.86 GiB file. Kaggle supplies its own downloadable archive.

Copy the printed `owner/dataset/versions/N` handle for Colab. Existing datasets
are reused only when identity matches; this workflow never overwrites/versions a
different dataset automatically. A partial cache resumes within its surviving
session; a completed published dataset is reusable across sessions.

## 2. Train on Colab

Open [the LoRA notebook](../notebooks/colab_internvl2_5_2b_lora.ipynb). Set:

- `CACHE_DATASET` to the pinned handle from Kaggle; alternatively set
  `PROJECTED_CACHE_INPUT` to an extracted compatible cache on Drive.
- `DRIVE_RUN` to a persistent run directory. Reuse this exact directory to resume.
- Keep source overrides empty unless supplying the exact pinned prepared/model files.

Choose A100 40/80 GB or G4/RTX PRO 6000 Blackwell. Setup preserves CUDA Torch and
torchvision. No FlashAttention source build is launched: it verifies an existing
installation, tries one exact official binary if available, otherwise verifies
fused PyTorch SDPA forward/backward with math fallback disabled.

Prepare cells can run without model GPU allocation. Inputs are tokenized once,
validated against native slow-tokenizer IDs, and saved on Drive. The large cache
download/copy happens afterward, directly to local Colab disk. Switching CPU/GPU
runtimes may discard local disk, so do CPU preparation before the large download.
Do not train while randomly reading the cache over a Drive mount.

Calibration tests actual long batches and reports microbatch, GAS, checkpointing,
backend, VRAM and throughput. It stops scheduling new probes after 180 seconds;
a CUDA probe already running can finish beyond that deadline. Review the report,
then change **`APPROVE_PROFILE=True`** in the launch cell. This gate is intentional:
the approved plan requires reviewing actual hardware parameters before full train.

Training uses two epochs, effective batch 64, random seed-42 shuffle, right padding,
no length bucketing or packing. LoRA is rank32/alpha64/dropout0.05 on packed QKV,
attention output and all three FFN projections in all 24 layers: **31,457,280**
trainable parameters. Vision, projector, embeddings and LM head remain frozen.
Base language weights are BF16; adapters and optimizer states are FP32.

Only answer/EOS labels are supervised. The vocabulary head receives selected
prediction hidden states, rather than logits for all 1,536 visual positions.
Native loss and LoRA-gradient preflight must pass before a full run. Both initial
calibration and worker preflight use two short real examples of different lengths,
so right padding is tested against the native eager oracle on the current GPU.

Loss matches the selected 256M policy: mean token CE within each microbatch,
then mean across actual microbatches in the accumulation window, including its
short tail. It is not a single token-weighted loss over the effective batch.
Consequently microbatch/GAS cannot change during resume. OOM stops the run.

Validation covers all 19,785 examples after each epoch, reports token-weighted
loss, and saves the lowest-loss adapter as best. Test data is cached/prepared but
is never used for optimizer updates or selecting best.

## 3. Progress and safe resume

Wait cells show tqdm with elapsed/ETA and committed progress, including a separate
validation batch bar for each epoch. Interrupting wait
leaves workers alive; rerun wait to reconnect. Pull refuses live workers.
Use the separate optional stop control to request checkpoint-and-stop at an
optimizer boundary; it is disabled during Run All.

Full checkpoints are copied to Drive roughly every 15 minutes, after validation,
and on graceful stop. They contain adapter, optimizer, scheduler, RNG, epoch and
committed sampler cursor. Completion markers are written after hashes; two intact
recent resume checkpoints are retained, separately from best adapter. An abrupt
session loss replays work since the last completed Drive checkpoint.

To resume, use the same source/library versions, data, `DRIVE_RUN`, microbatch/GAS
and checkpointing policy. New local paths are allowed. Each new session prepares
its backend again (including an exact official wheel attempt where applicable).
Verified `flash_attention_2` and `sdpa` are execution choices: switching between
them does not change the semantic training fingerprint or checkpoint identity.
Actual GPU/backend are recorded in each attempt's `environment.json`, without
promising bitwise cross-GPU/backend equivalence.
Runs created by earlier source versions remain source-locked: this fix does not
silently rewrite old fingerprints or checkpoint manifests to bypass that check.
Never edit fingerprints to bypass compatibility errors.

## 4. Optional quality test and export

`RUN_TEST=False` by default. Enable it only when wanted: it loads **best adapter**,
generates on all 16,817 test questions with greedy/natural EOS, max512, and computes
corpus BLEU-1–4, METEOR, ROUGE-L and CIDEr. No reference-derived quota is applied.
Predictions are batch-committed and reusable for CPU-only rescoring with
`internvl_lora.evaluation.score_test(RUN_CONFIG)`.

Results ZIP contains best adapter, latest full resume checkpoint, config,
provenance/logs and test results if present. It excludes base weights, feature
payload and images. Cache remains in the separate public Kaggle Dataset.

## Verification

Run `python -m pytest tests -q` from this worktree. Rebuild the two new notebooks
with `python scripts/build_internvl_lora_notebooks.py`. The active benchmark
notebook is regenerated only to embed the updated live-worker pull guard.

Local CPU tests exercise native tiny InternLM2/PEFT loss and gradient parity,
checkpoint dropout, all-split mapping, corrupt state refusal, exact cursor replay,
publish allowlists, transfer and notebook generation. They do not establish GPU
VRAM, wheel compatibility, full-corpus tokenization success or live Kaggle upload.
Those checks run explicitly on Kaggle/Colab and must pass before full measurement.
