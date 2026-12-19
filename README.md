# DriveLMM-o1 base runner

Runs **DriveLMM-o1** (`ayeshaishaq/DriveLMMo1`, InternVL2.5-8B + LoRA r16) on the 4634-question test split used by MVPruner, scores it,
and exports **per-layer attention** from the same pass. Improvements that prune image tokens *before* the LLM are added on top later.

| Part | Where | What |
|---|---|---|
| A `drivelmm_o1.vision_cache` | Kaggle T4 | ViT + pixel shuffle + `mlp1` for 539 frames -> fp16 cache `[539,1536,4096]` (~6.8 GB) |
| B `drivelmm_o1.runner` | Colab L4/A100/G4, RTX 4090 | LLM generation + attention, image mode or cache mode |

```
python -m drivelmm_o1.cli download  --checkpoint-dir CK --what vision|full --resources-dir OUT
python -m drivelmm_o1.cli cache     --checkpoint-dir CK --image-root IMG --out CACHE [--limit-frames N]
python -m drivelmm_o1.cli generate  --checkpoint-dir CK (--image-root IMG | --cache-dir CACHE) --out RUN [--smoke-per-type 15] [--batch-size 1]
python -m drivelmm_o1.cli score     --run-dir RUN
python -m drivelmm_o1.cli report    --run-dir RUN [--compare-with OTHER_RUN]
python -m drivelmm_o1.cli resources --dir RUN
```
Notebooks: `notebooks/partA_kaggle_cache.ipynb`, `notebooks/partB_colab.ipynb` (regenerate with `scripts/make_notebooks.py`).

## What is the same as MVPruner (`drivelmm-o1/evaluation/inference.py`, commit 53ecc44)
Annotation files (sha256-pinned), prompt prefix + `'\n<image>\n'` + question, `internvl2_5` template and system prompt, six 448x448 bicubic tiles with
ImageNet normalisation (1536 image tokens), bf16, greedy, `max_new_tokens=2000`, `min_new_tokens=1`, eos `<|im_end|>`, LoRA left **unmerged**.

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
5. **Scoring** (`scoring.py`): MCQ (id suffix 2,3,4,5,8) = accuracy with MVPruner's option extraction; the other 2243 questions = BLEU-1..4, METEOR, ROUGE-L, CIDEr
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
