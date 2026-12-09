# Direct attention analysis

These are two separate measurements. Prompt-query attention is not the
generated object-phrase attention used for localization. Indices are zero-based:
17 is layer 18, 22 is layer 23, and 23 is layer 24.

## Dataset-mean visualization

Run `notebooks/kaggle_smolvlm_direct_attention_index23_visualization.ipynb`
on CPU with Internet enabled. Set `ATTENTION_INPUT` to the complete extracted
direct export containing `attention.npy`, `samples.jsonl` and metadata. It must
contain all 16,817 test questions and 30 layers with 384 visual positions.

The tool validates the export and averages index 23 across questions in FP64,
without per-camera or per-sample renormalization. Output includes a 384-token
curve, six unrotated 8x8 heatmaps and a histogram of the 384 dataset means,
PNG/PDF files, numeric means, metadata and a small ZIP. Log color scaling changes
display only. It loads no model, vision cache or raw image.

## Two-layer localization

Run `notebooks/kaggle_smolvlm_localization_indices17_22.ipynb` with Internet
and two GPUs. Set `CACHE_INPUT` if discovery is ambiguous and optionally point
`PREPARED_INPUT` at the existing prepared directory. Base/prepared resolution,
the 2,581-question baseline, greedy 64-token generation, FP32, initial batch
16/GPU and OOM halving follow the original probing workflow.

Stages are preflight, baseline and localization only. No causal perturbation
stage is launched. Original generated IDs are replayed; each matched object
phrase produces independent maps at singleton groups `(17,)` and `(22,)`.
Both fixed partitions (749 and 652 targets) retain eligibility auditing. Hits
use a global visual argmax, correct camera and inclusive bounding-box test of
the 8x8 cell center. The same eligible targets are used for both layers.

Keep the whole output directory to resume interrupted measurements. Complete
results can be redrawn using cell 1 and the final cell, with `RUN_MODE='plot'`;
this path does not load model weights, download images or scan features.
The ZIP contains figures, tables, audit and provenance, not weights or caches.

Both notebooks synchronize the exact branch with `git pull --ff-only` before
project imports and refuse tracked edits or running workers. Push implementation
changes before using Kaggle. Existing probing notebooks and outputs stay separate.
Only offline fixture validation is provided here; CUDA memory, runtime and actual
localization accuracy require a real Kaggle run.

Regenerate notebooks with `python scripts/build_direct_attention_analysis_notebooks.py`.
