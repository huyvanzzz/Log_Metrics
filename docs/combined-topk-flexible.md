# Combined attention: configurable Top-K before the LLM

Use `notebooks/kaggle_smolvlm_combined_attention_topk_benchmark.ipynb`.
Enable Internet and two GPUs; attach a completed projected cache containing
`projected.npy`, `index.json`, `manifest.json`. Prepared data and the pinned base
best checkpoint are resolved as before. No external attention export is required:
this pipeline measures combined attention itself.

Edit `configs/smolvlm_combined_topk_benchmark.json` before publishing source, or set
`EXPERIMENT_CONFIG` in cell 1 to a separate JSON file outside the source checkout:

```json
{
  "top_k": 16,
  "layer_indices": [9, 10, 11, 15, 16, 17, 21, 22, 23, 27]
}
```

K accepts integers 1-384; layers are ordered, unique zero-based indices 0-29.
Index 22 means layer number 23. K does not change the attention formula.
Cell 1 pulls fast-forward before imports, then prints settings and the GPU schedule.
Do not pull with live workers or tracked local edits. This implementation does not
commit or push source automatically; publish source before Kaggle can pull it.

Run all ten cells. Measurement splits test samples between two GPUs; each worker
collects every requested layer for its shard. Export axes are sample, requested
layer, visual token. Find a layer axis through metadata `layer_ids`, not by treating
the layer index as an array axis. The score remains direct attention plus the
same-layer nonvisual-mediated two-hop term, with the original query/token scope.

The benchmark splits the ordered layers contiguously: GPU 0 receives the first
ceil-half, GPU 1 the rest. Defaults are 9,10,11,15,16 on GPU 0 and
17,21,22,23,27 on GPU 1. Each configuration runs all 16,817 test samples, fixed
batch 64, FP32 without autocast/TF32, greedy generation up to 512 new tokens.
Stable Top-K ties prefer smaller original visual indices; gather uses source order
before block 0, keeping nonvisual tokens and original RoPE positions. No extra
unpruned baseline is run. OOM fails rather than changing batch or precision.

Output defaults to `OUTPUT_ROOT/top16` (or the configured K). Keep the entire output
for partial resume. Settings cannot change within an initialized run; for different
layers at the same K, select a new OUTPUT_ROOT. Workers use settings persisted in
the run. Measurement identity and benchmark identity are distinct; no migration,
automatic discovery/reuse of other outputs, or overwriting old results is added.

`RUN_MODE='score'` with cells 1,2,9 rescoring completed predictions needs no GPU or
projected payload. Cell 10 also requires the completed combined export. Final ZIP
contains the export, selections, config, logs, predictions and metrics, excluding
model weights, projected/raw cache and partial work shards. Extract before memmapping.
Summary reports K/layers with `baseline_available=false` and no fabricated delta.

The original direct-attention benchmark and other model paths are unchanged. CPU
fixture checks do not establish Kaggle VRAM, runtime or QA quality; these require
actual GPU validation.
