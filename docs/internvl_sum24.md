# InternVL Sum24 benchmark: mean all non-visual prompt queries

Use the existing `notebooks/kaggle_internvl_sum24_checks.ipynb`. Enable Internet
and two T4 GPUs, attach the complete projected cache, and push the updated source
branch before running setup. The default run is **benchmark only**.

In Cell 2 set:

```python
PROMPT_QUERY_MODE = 'mean_nonvisual'
PROJECTED_CACHE_INPUT = '/kaggle/input/your-cache-directory'
MERGED_MODEL_INPUT = '/kaggle/input/your-merged-model-directory'
# Alternatively leave MERGED_MODEL_INPUT blank and supply the trained adapter:
ADAPTER_REPO = ''
ADAPTER_REVISION = ''
TOP_K = 64
BATCH_SIZE = 8
RUN_BENCHMARK = True
RUN_CAUSAL = False
RUN_LOCALIZATION = False
```

Use the new output `/kaggle/working/internvl_sum24_mean_query_outputs`.
Do not reuse the previous last-query experiment output. Change K or batch only
with a new output. OOM stops; batch does not automatically shrink.

## What the new score measures

For every test question, average direct attention over **all valid non-visual
positions of the native prompt**, including question text, camera labels,
separators and special tokens. Exclude padding and the 1,536 image positions.
Each row first softmaxes over its entire valid causal key context, including
itself; rows before the images contribute zero image attention but remain in
the mean-query denominator. Mean heads, mean these queries, then **sum all 24
layers**. Do not normalize image scores separately or average layers/samples
before choosing Top-K.

The old last-prompt-query export cannot produce this score. Cell 3 measures the
new scores from the model once, dividing all 16,817 test questions across two
GPU workers (8,409 / 8,408), with tqdm and committed resume. It writes one FP32
sum24 vector per sample, shape `[16817,1536]`; no full query-attention matrices
or 24-layer export are saved. No raw images, vision encoder or projector are
used: measurement reads the existing projected cache.

## Run All and timing

The notebook keeps its existing 16 code cells:

| Cells | Work |
|---|---|
| 1–2 | Pull/setup and configuration |
| 3 | Measure mean-query attention, wait/tqdm, finalize prompt sum24 |
| 4–8 | Benchmark setup, prepare, launch, wait, metrics/timing |
| 9–14 | Existing causal/localization cells; skipped by default |
| 15–16 | Prompt figures and selected-task ZIP/download links |

Run All completes attention first, then **GPU0 runs Top-K and GPU1 runs the
full-token base**, with the same post-LoRA checkpoint. Each benchmark config
processes all 16,817 questions using greedy natural EOS and max512 new tokens.
Top-K is selected separately per question from the new sum24 vector, across all
six cameras, without per-camera quotas. Physical pruning and original RoPE
positions follow the existing benchmark unchanged.

Benchmark timing excludes attention preparation, model load and numerical
preflight. ETA uses committed production work from the current attempt; resumed
timing is not described as one uninterrupted run. Attention has its own tqdm and
time rather than being included in benchmark throughput.

## Resume and downloads

`auto` resumes compatible work and uses complete results when available. Rerun
Cell 3 to reconnect to its workers; rerun Cell 7 to reconnect to benchmark
workers. Interrupting a wait does not kill workers. Do not pull source while
workers remain alive. Preserve the whole output for partial resume.

`report` opens completed internal results without loading external model,
attention or cache payloads. Run setup/config/API setup and desired report,
ZIP cells. Mean-query mode skips prompt figures; last-query mode retains them. The final ZIP excludes model weights, projected payload,
original images and work journals; individual summary and sum-tensor download
links are also shown.

## Original last-query compatibility mode

Set `PROMPT_QUERY_MODE='last'` and provide `PROMPT_ATTENTION_INPUT` to retain the
original CPU reduction of a complete prompt-attention export. That mode does
not recompute model attention and may use the existing independent causal and
localization flags. Their zero-embedding protocols, data subsets and generation
remain unchanged. In `mean_nonvisual` mode, enabling either flag raises a clear
configuration error: this requested change is benchmark-only.

Regenerate the output-free notebook with:

```bash
python -m scripts.build_internvl_sum24_notebook
```
