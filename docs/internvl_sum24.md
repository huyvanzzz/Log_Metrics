# InternVL Sum24: independent tasks in one Kaggle notebook

Open `notebooks/kaggle_internvl_sum24_checks.ipynb`, enable Internet and two T4
GPUs, and attach the unpacked complete prompt-attention export plus compatible
projected cache. Push the source branch before running setup. Cell 2 accepts
those paths and optional merged model/base/prepared paths. Checkpoint and LoRA
identity come from the source export; no adapter revision is selected separately.
Private artifacts may use a Kaggle `HF_TOKEN` secret.

Use the new output `/kaggle/working/internvl_sum24_outputs_v2`. Old workflow
batches are not imported. Cell 2 exposes independent `TOP_K=64` for benchmark and `CAUSAL_TOP_K=64`
for causal top/bottom/random sets, plus `BATCH_SIZE=8`. Change these when intentionally
starting another output with different settings. OOM stops; batch never shrinks.

## Run only what you need

All three flags default to True:

```python
RUN_BENCHMARK = True
RUN_CAUSAL = True
RUN_LOCALIZATION = True
```

For benchmark timing alone set the last two False and Run All. For localization
alone set only `RUN_LOCALIZATION=True`. Disabled task cells skip without launch.
At least one task must be enabled.

The 16 code cells are organized as follows:

| Cells | Work |
|---|---|
| 1-4 | Pull/setup, configuration, CPU prompt sum24, API/authentication setup |
| 5-8 | Benchmark prepare, launch, wait, then timing and corpus metrics |
| 9-11 | Filtered shared generation/replay and selected causal/localization work |
| 12 | Causal finalize and scatter |
| 13-14 | Localization finalize, plots and selected-image montage |
| 15-16 | Prompt figures and selected-task result ZIP |

Run All completes and reports benchmark before launching causal/localization.
GPU0 runs Sum24 Top-K; GPU1 runs full-token base with the same post-LoRA model.
Each config processes all 16,817 test questions using greedy natural EOS, capped
at 512 tokens. Preflight/warm-up are excluded from production timing. ETA is
config-specific and estimated from new committed production batches in the
current attempt; it does not include probing work. Resumed timing is not labeled
as a single continuous benchmark.

## Filtered causal/localization work

This generation is separate from benchmark generation and capped at 64 tokens.
Causal uses 2,581 filtered questions (1,291/1,290 GPU shards), editable `CAUSAL_TOP_K` top/bottom sets (default64) and
three random controls, ten zero-embedding conditions. Localization uses only the
749 coordinate questions/749 targets and 210 other questions/652 targets.
Localization-only handles 959 questions (480/479 shards), without causal scoring
or intervention conditions. With both enabled, generation/replay is shared over
the causal set; phrase maps are calculated only for localization targets.
Reference answers never replace generated answers. No full-test probing occurs.

## Resume, reports and downloads

`auto` measures or resumes selected tasks, switching to report when selected
numeric results are complete. `measure` starts fresh; `resume` continues saved
work; `report` never resolves external HF/model/cache/source-attention payloads.
Preserve the whole output for partial resume. Interrupting Cell 7 or Cell 11
leaves workers alive; rerun that same wait cell to reconnect. Do not launch the
other GPU group while one remains alive. Setup refuses pull during live workers.

The last cell ZIP includes only the requested completed tasks and provenance;
it excludes weights, projected cache, raw source attention, original images and
work journals. It also provides individual links to existing summaries and the
reduced prompt tensor. A ZIP with incomplete enabled tasks is rejected. Numeric
results survive a montage download failure; rerun the montage independently.
For report-only work run setup/config/API setup and the desired report/plot/ZIP
cells. Prompt figures are independent of GPU results once sum24 exists.

Regenerate the output-free notebook with:

```bash
python -m scripts.build_internvl_sum24_notebook
```
