# DriveLMM-o1 base runner

Runs **DriveLMM-o1** (`ayeshaishaq/DriveLMMo1`, InternVL2.5-8B + LoRA r16) on the 4634-question test split used by MVPruner, scores it,
and exports **per-layer attention** from the same pass. Improvements that prune image tokens *before* the LLM are added on top later.

| Part | Where | What |
|---|---|---|
| A `drivelmm_o1.vision_cache` | Kaggle T4 | ViT + pixel shuffle + `mlp1` for 539 frames -> fp16 cache `[539,1536,4096]` (~6.8 GB) |
| B `drivelmm_o1.runner` | Colab L4/A100/G4 (driven from your PC), RTX 4090 | LLM generation + attention, image mode or cache mode |

```
python -m drivelmm_o1.cli download  --checkpoint-dir CK --what vision|full --resources-dir OUT
python -m drivelmm_o1.cli fetch-cache --dataset OWNER/NAME [--sha256 H] --write-path FILE   # Part A cache from Kaggle, verified
python -m drivelmm_o1.cli cache     --checkpoint-dir CK --image-root IMG --out CACHE [--limit-frames N]
python -m drivelmm_o1.cli generate  --checkpoint-dir CK (--image-root IMG | --cache-dir CACHE) --out RUN [--smoke-per-type 15] [--batch-size 1]
python -m drivelmm_o1.cli score     --run-dir RUN
python -m drivelmm_o1.cli report    --run-dir RUN [--compare-with OTHER_RUN]
python -m drivelmm_o1.cli resources --dir RUN
```
Part A runs from `notebooks/partA_kaggle_cache.ipynb` on Kaggle (regenerate with `scripts/make_notebooks.py`); Part B has no notebook.

## Part B from your PC (Colab driven with the `colab` CLI)
`google-colab-cli` (Linux/macOS only) is installed in WSL Ubuntu and signed in. `scripts/colab_partB.sh` runs one step per call; the runtime keeps running
(and billing) between steps until `stop`. Long steps run in the background on the runtime and are polled, so a dropped connection loses nothing.
```
wsl -d Ubuntu -- bash /mnt/d/AD/Visualize-DriveLMMo1/scripts/colab_partB.sh <step>     # env: GPU=A100|G4|L4|T4|H100|none  BATCH=n  MODE=cache|image  IMAGES=1|0  DRY_RUN=1
  up -> setup -> (selftest) -> model -> cache -> (images) -> calibrate -> smoke -> full -> pull -> stop        # status / check any time
```
`GPU=none` allocates a CPU-only runtime (a cheap way to check the environment with `up`, `setup`, `selftest`, `stop`). The cache is the Kaggle dataset
`huyhuy12334/cache-drivelmmo1-test` (sha256 pinned in the script); the images are `D:/Downloads/drivelm_nus_imgs_val.zip` (only for image mode / the
image-vs-cache comparison). Results land in `D:/Downloads/drivelmm_o1_runs/<session>/<run>/`.

## What is the same as MVPruner (`drivelmm-o1/evaluation/inference.py`, commit 53ecc44)
Annotation files (sha256-pinned), prompt prefix + `'\n<image>\n'` + question, `internvl2_5` template and system prompt, six 448x448 bicubic tiles with
ImageNet normalisation (1536 image tokens), bf16, greedy, `max_new_tokens=2000`, `min_new_tokens=1`, eos `<|im_end|>`.

## Deliberate differences (all tested in `tests/`)
1. **Attention kernel.** The checkpoint only ships eager and flash-attn attention. There is no flash-attn wheel for current Colab (torch 2.14 / cu130), so
   `attention.py` swaps the eager forward for `F.scaled_dot_product_attention` (same math, same 4-D mask). Logits equal eager within 1e-4 (fp32 test).
2. **`modeling_internvl_chat.py` is vendored** (`drivelmm_o1/remote/`): the checkpoint's copy has a tab-indented line (75) that raises `TabError` on Python 3.
   That is the only change to the LLM/ViT logic files besides a local `DropPath` (timm cannot be imported on torch 2.16 / Python 3.13). The checkpoint's
   own code is used, **not** MVPruner's patched `modeling_internlm2_mvpruner.py`.
3. **transformers 4.46.3 / tokenizers 0.20.3** instead of 4.37.2 / 0.15.1 (no Python 3.13 wheels for the old pair; Kaggle and Colab are 3.13).
   `scripts/equivalence.py` compares both on a tiny checkpoint.
4. **Part A runs in fp16** on the T4 (no bf16 there); frames that overflow are redone in fp32. Cache mode therefore matches image mode only up to fp16
   rounding; the smoke run measures the gap.
5. **LoRA merged once after loading** (`merge.py`). The checkpoint stores the adapters unmerged (MVPruner runs them that way: 160 extra LoRA branches
   per decode step). Here each of the 160 modules is merged on its own in fp32 (`W + scale * B @ A`) and rounded to bf16 once, in memory (nothing is written
   to disk), then the LoRA modules are removed. Checks at every load: exactly 5 x 32 modules, each update equals peft's own `get_delta_weight`, no
   non-finite value, parameter count = original minus LoRA, and the logits of a real question text before vs after the merge (`merge.json`: max / mean
   |dlogit|, top-1 agreement; abort if top-1 < 0.8). The only numerical difference from the unmerged model is that single bf16 rounding of the weights
   (tiny random model, bf16: logit change 0.009 vs 0.78 for the adapters themselves, i.e. about 1%); the full-size effect is what `merge.json` reports.
6. **Scoring** (`scoring.py`): MCQ (id suffix 2,3,4,5,8) = accuracy with MVPruner's option extraction; the other 2243 questions = BLEU-1..4, METEOR, ROUGE-L, CIDEr
   on the Final Answer only. No Final Answer marker (case-insensitive, MVPruner's marker list without the bare "Answer") scores 0 (wrong / empty hypothesis,
   still counted). The no-marker count is reported separately.

## Attention export
`attn_last.npy` and `attn_mean.npy`: `[rows, 32 layers, 1536]` float32. Per layer: fp32 softmax over all causal keys of the post-RoPE q/k, mean over the 32 heads, restricted to the
1536 image keys. `last` = the final prompt token as query; `mean` = mean over every query after `</img>` (`\n question <|im_end|>\n<|im_start|>assistant\n`).
Nothing is averaged across layers. Row order = `samples.json` of the run.

## Resources
Every stage writes disk-used peak / growth, RSS and system-RAM peak, torch VRAM allocated / reserved peak and device-used peak to `resources.json`
(`python -m drivelmm_o1.cli resources --dir RUN` prints the table). Peaks are sampled every 0.5 s.

## Tests
`pip install -r requirements-dev.txt && pytest` (CPU, tiny random checkpoint with the real layout; the first run downloads ~1.6 MB of tokenizer files).
