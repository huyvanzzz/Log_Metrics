# Verification: post-LoRA InternVL analysis

Local verification on 2026-12-01, Windows/CPU:

```
python -m pytest tests -q
243 passed, 6 warnings in 91.85s
```

Warnings are existing SWIG/protobuf deprecations and CPU-only pin-memory warnings.
No test failures or skipped tests in this run.

Additional checks:

- `python -m compileall -q internvl_analysis scripts/build_internvl_analysis_notebooks.py`: passed.
- `git diff --check`: passed (Git reports a line-ending advisory for an existing builder).
- Fresh process importing `internvl_analysis.storage`: Torch absent from `sys.modules`.
- All three analysis notebooks parse, have no saved outputs, and reproduce their builder.
- Existing benchmark/cache/train notebooks were regenerated for the common pull guard;
  active benchmark measurement identity and frozen DriveLM/reference hashes still pass regression.

Coverage includes FP32 module-wise LoRA merge, subprocess cleanup, same-prefix near-tie
diagnostics, native InternLM2 QKV/GQA/RoPE, selected queries/chunks, left padding,
original generated specials, direct-decoder predecessor scoring, interrupted-condition
resume, exact localization spans/global peaks/grid orientation, weighted unequal shards,
portable numeric results, checksum corruption, plot geometry, image-download errors,
ZIP allowlists and CPU-only reporting.

Independent review found the storage implementation missing from the resume source
identity; this was fixed and a regression added. Collector review also removed hidden
state retention across layers and avoids collecting nineteen unnecessary attention
layers in probing batches without eligible localization targets.

Not established locally: actual uploaded adapter compatibility, full-size FP32 merge
RAM peak, T4 kernel availability, batch16 VRAM, runtime and final scientific results.
These require the real artifact and the mandatory two-GPU notebook preflight. The
implementation does not label CPU fixtures as GPU validation and does not auto-reduce
batch, precision, prompt length or sample coverage.
