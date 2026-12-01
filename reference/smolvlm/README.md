# SmolVLM research reference

This directory preserves the original SmolVLM implementation, dependencies,
configs, tests, notebook builders and notebooks. It is **not an InternVL port**
and is not imported or installed by the active InternVL notebook.

Preserved research includes direct/combined/generated attention, per-sample
exports, Top-K and deferred pruning, causal perturbation, bbox localization,
teacher targets, learned predictors, MMR and preserve-mass selectors.

Package/module names and original file bytes are preserved. Shared DriveLM
filter tools and the original Kaggle helper are copied here to retain notebook
builder context. The canonical frozen data remains at the repository root:
`../../data/drivelm_attention_v1/`; do not generate a second frozen copy here.

## Running reference tests separately

Use a separate environment with the requirements of the relevant original
package; see its requirements file and matching documentation. From this
directory (not the active repository root), run:

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m pytest tests
```

On Linux: `PYTHONPATH="$PWD" python -m pytest tests` from this directory.
The root test configuration excludes this reference suite by default.
The local `conftest.py` redirects only the default frozen-data lookup to the
single canonical dataset at the repository root. All manifest/hash/target
validation still runs in the original loader. When calling probing runtime
outside pytest, pass `dataset_dir='../../data/drivelm_attention_v1'` explicitly
from this directory (or an equivalent absolute path).
GPU/DDP probes still need their original environment. Historical notebook
pull cells refer to the original SmolVLM branch/source layout and are reference
material; they do not activate this archive automatically on Kaggle.

## Porting to InternVL

Do not reuse SmolVLM model hooks or geometry without an InternVL-specific
implementation and native oracle. Check packed QKV/GQA, RoPE/logical positions,
layer counts, image token IDs, camera order, grid sizes, native prompts, dtype,
projector policy and cache identities. Historical 384-token/8x8 assumptions do
not describe InternVL's current 1536-token/16x16 six-camera input.

Formulas, reference targets and tests document the intended measurements;
retaining them does not make them compatible with InternVL weights.
