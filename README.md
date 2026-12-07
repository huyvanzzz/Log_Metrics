# InternVL2.5-2B: cache, LoRA and benchmark

For frozen-projector LoRA training, start with the
[Kaggle all-split cache notebook](notebooks/kaggle_internvl2_5_2b_projected_cache.ipynb),
then the [Colab LoRA notebook](notebooks/colab_internvl2_5_2b_lora.ipynb).
The [training guide](docs/internvl_lora.md) explains publish, profile approval,
two-epoch rank-32 training, Drive resume and optional natural-EOS evaluation.

After training, use the [analysis guide](docs/internvl_analysis.md) and the three
Kaggle notebooks for [prompt attention](notebooks/kaggle_internvl_prompt_attention.ipynb),
[generated-token attention](notebooks/kaggle_internvl_generated_attention.ipynb),
and [causal/localization](notebooks/kaggle_internvl_causal_localization.ipynb).
They load an HF LoRA adapter, merge FP32 in a separate CPU process, then run
FP16 on T4 x2 using a compatible existing projected cache; analysis batch and causal K (default64) are configurable.

For attention-guided Top-K evaluation after LoRA, use the
[new Kaggle benchmark](notebooks/kaggle_internvl_attention_topk_benchmark.ipynb)
and [guide](docs/internvl_attention_topk.md). Choose layer indices, K and batch;
each layer runs a full-test config using the saved prompt attention export,
natural EOS and original RoPE positions. No baseline is added automatically.

For Sum24 Top-K/base evaluation, use the
[existing Sum24 notebook](notebooks/kaggle_internvl_sum24_checks.ipynb) and
[running guide](docs/internvl_sum24.md). Its default now measures mean direct
attention over **all valid non-visual native-prompt queries**, including camera
labels, separators and special tokens, then sums all 24 layers. It recomputes
these scores from the model/projected cache; an old last-query export cannot
supply them. Padding and visual queries are excluded; queries before the images
remain in the mean denominator. No separate image normalization is applied.

The requested run is benchmark-only: GPU0 Top-K and GPU1 full-token base, both
using the same post-LoRA checkpoint and all 16,817 test questions. Cell 2 exposes
`PROMPT_QUERY_MODE='mean_nonvisual'`, `TOP_K=64` and configurable batch8/GPU.
Use the new mean-query output; attention preparation is excluded from benchmark
timing. The `last` compatibility mode retains the original export-reduction
workflow and its optional causal/localization tasks unchanged.

Benchmark the pinned pretrained InternVL2.5-2B with all visual tokens (Base)
and fixed-random Top-K (editable `TOP_K=64` by default), using a reusable FP16 projected test cache.

Start with [the Kaggle notebook](notebooks/kaggle_internvl2_5_2b_timing_benchmark.ipynb)
and [the running guide](docs/internvl2_5_2b_benchmark.md).
Push branch `internvl2-5-2b-benchmark`, enable Internet + T4 x2, and run cells
in order. Attach an existing extracted cache and set `PROJECTED_CACHE_INPUT`
to skip image download and vision/projector work. Keep CUDA Torch/torchvision
provided by Kaggle.

The benchmark uses batch 16/GPU, FP16, greedy generation, reference-derived
output quotas capped at 512, original RoPE positions and two sequential
configurations. These are controlled timing results, not natural-EOS accuracy.
Cache ZIP and results ZIP are exported separately. Preserve the entire output
directory for resume; never edit fingerprints to force compatibility.

## Project layout

- `internvl_benchmark/`: artifacts, cache, generation, runtime, metrics and ZIP.
- `internvl_lora/`: all-split cache/publishing, native SFT inputs, LoRA and resume.
- `internvl_analysis/`: post-LoRA attention, export, causal/localization and figures.
- `internvl_sum24/`: isolated Sum24 reduction, probing and Top-K/base workflow.
- `notebooks/` and `scripts/`: active Kaggle notebook/builder and source setup.
- `data/drivelm_attention_v1/`: frozen causal/localization metadata and audit.
- `reference/smolvlm/`: original attention, predictor/pruner and probing research,
  with dependencies/tests/notebooks. Only the three approved measurement groups
  have InternVL implementations; predictor/pruner/teacher work remains reference.
- `tests/`: active InternVL, shared DriveLM and Kaggle-helper verification.

Run active tests with `python -m pytest` in an environment with test dependencies.
Notebook dependencies are pinned in `internvl_benchmark/requirements.txt`.
Reference tests run separately; they are not collected by the active suite.

## Cache compatibility

The timing benchmark's old cache contains test frames only. The new LoRA cache
contains train/validation/test groups with a separate schema. Both representations
are after the projector: vision/projector must remain frozen. Training uses train
only, best selection uses validation only; optional test is a separate step.

See [the cleanup report](docs/cleanup_report.md) for file-level provenance and
compatibility checks. Dashboard, old experiment logs and DINOv2 were removed
from this branch; the original history remains in Git.
