# Design spec: port the MVPruner / FastV quality benchmark from the 2B repo to DriveLMM-o1

Written 2026-12-23. Source of the logic: `D:/AD/Visualize-InternVL2_5-2B` (branch `internvl2-5-2b-benchmark`, packages
`internvl_baseline_bench` + `internvl_online_pruning`). Target: this worktree (`D:/AD/Visualize-DriveLMMo1`, orphan branch `drivelmm-o1`).

Scope now: quality only. Generate answers for 4 pruning configs on the full test split, score ACC offline; GPT score is run later by the
user with the existing `drivelmm_o1.judge`. The efficiency (timing) harness is a separate, later task.

## A. Locked decisions (by the user, 2026-12-23; do not change without asking)
| Item | Value |
|---|---|
| Configs | `mvpruner_153`, `mvpruner_76`, `fastv_153`, `fastv_76`. No `base` rerun: base = the existing L4 run `D:/Downloads/drivelmm_o1_runs/o1l4/full/` |
| MVPruner | stage 1 (DRA+CCTS) before layer 0; stage 2 (IRA+ITS) before layer 16; attention captured at layer 15 (as in the paper / MVPruner drivelmm-o1 code) |
| MVPruner budgets | `mvpruner_153`: 262 -> 45; `mvpruner_76`: 141 -> 13 (same totals as the 2B repo) |
| FastV | last-prompt-token attention at layer 1, keep top-k before layer 2; keep 153 / 76 |
| MVPruner text span | the WHOLE question: from the token after the `\n` that follows `</img>` up to (excluding) `<|im_end|>`, for both stages (see C.3) |
| Generation | bf16, greedy (`do_sample=False`, `num_beams=1`), `max_new_tokens=2000`, `min_new_tokens=1`, EOS `<|im_end|>`; batch 4 (left padding, longest prompt first, as in the base run) |
| Data | full test split, 4,634 questions (`drivelmm_o1.data.load_samples`); input = Part A cache (cache mode, ViT dropped) |
| Hardware | RTX 4090 (single GPU), via a shell script |
| Scoring | ACC + GPT score only. No BLEU/METEOR/ROUGE/CIDEr. ACC offline on ALL 2,391 MCQ questions (id suffix 2,3,4,5,8) with MVPruner's exact `compute_mcq_score` (marker list includes bare "Answer"; no marker = search the whole text). Never drop MCQ rows because a GPT call failed. GPT score = existing `drivelmm_o1.judge`, run by the user |
| Not in scope | timing/efficiency, attention export, BLEU, base rerun, Colab/Kaggle notebooks |

## B. Hard rules
- New code only in a NEW package + new tests + a new script. Never modify existing files in `drivelmm_o1/`, `scripts/`, `tests/`
  (read-only reuse by import is fine).
- The branch is orphan: the 2B packages cannot be imported. Port their LOGIC (copy and adapt), with a comment naming the 2B source file.
- Anything unclear or different from this spec: stop, report it with file:line, and ask. Do not decide alone.
- TDD: test first, watch it fail, then code. Run the repo's full `pytest` before saying done and report every failure by name.
- No commit, no push, no API call, no GPU run without the user's order.

## C. Facts verified on 2026-12-23 (re-check them in Phase 1)
1. DriveLMM-o1: InternVL2.5-8B + LoRA, 32 LLM layers (`drivelmm_o1/runner.py:24`); the image block is 6 views x 256 = 1,536 contiguous
   `<IMG_CONTEXT>` tokens inside one `<img>...</img>` (`drivelmm_o1/prompt.py`, `spans()`).
2. MVPruner original (`D:/AD/Repo_code/MVPruner/drivelmm-o1/`): `evaluation/inference.py:95-124` (stage1_layer 0, stage2_layer 16,
   attention_layer 15); `inference.py:224-225` (`--max-new-tokens 2000`, `--min-new-tokens 1`); `modeling/modeling_internvl_chat.py:385`
   (EOS = template sep); stage-2 scores = head mean, then mean over the text queries, of the text-to-image attention
   (`modeling/modeling_internlm2_mvpruner.py:1116-1126`).
3. MVPruner's text span (`modeling/modeling_internvl_chat.py:38-44`) counts `\n` tokens (id 364) from the end of the prompt. 2,391 of the
   4,634 questions contain newlines (the MCQ option lines), so the original span is only the LAST line of those questions. The user chose
   the whole question (A). On DriveLM (2B repo) both definitions are identical.
4. FastV query = the last prompt token (the `\n` after `<|im_start|>assistant`), as in the 2B repo.
5. ACC: `drivelmm_o1/judge_prompt.py:210-219` `compute_mcq_score` = MVPruner verbatim. `drivelmm_o1/judge.py:351-359` and MVPruner's
   `evaluation/evaluation_script.py:312-315,393` drop rows whose GPT call failed; the ACC of this benchmark must not.
6. `drivelmm_o1.judge.read_predictions` (`judge.py:275-287`) reads `<run_dir>/predictions.jsonl` lines with `id` and `answer`.

## D. Reuse in DriveLMM-o1 (read-only imports)
- `drivelmm_o1.model.load_model(checkpoint_dir, device, dtype=torch.bfloat16, drop_vision=True, capture=None)`: strict load, LoRA merged once
  in memory, SDPA attention installed, `LastPositionHead`. Do not re-implement any of this.
- `drivelmm_o1.model.load_tokenizer`; `drivelmm_o1.runner.Engine.encode` (query exactly like `model.chat`, plus `spans`);
  `drivelmm_o1.runner.CacheSource` with `drivelmm_o1.vision_cache.cache.FeatureStore.open(cache_dir)`.
- `drivelmm_o1.data.load_samples` (4,634 samples, sha256-pinned; `EXPECTED_MCQ = 2391`).
- `drivelmm_o1.judge_prompt.compute_mcq_score` for ACC.
- `drivelmm_o1.monitor` / `drivelmm_o1.files` helpers where they fit (resources.json, write_json).

## E. Logic to port from the 2B repo (read-only source: `D:/AD/Visualize-InternVL2_5-2B`)
- `internvl_online_pruning/engine.py`: `PruningSession` (per-layer KV buffers `LayerBuffers` with per-layer capacity, prefill-only
  selection, `_compact` keeps the ORIGINAL RoPE positions, `question_attention` = chunked head mean then query mean, decode with one mask
  per token-count group, `recompute` for the uncached oracle); helpers `_gather`, `_positions`, `_queries`, `_compact`, `_bias`.
- `internvl_online_pruning/selection.py`: `allocate_bounded_budget`, `stage1_indices` (DRA+CCTS), `stage2_indices` (IRA+ITS).
- `internvl_baseline_bench/engine.py`: `BaselinePruningSession` (base / mvpruner / fastv in one prefill loop, `_last_query_mask` for FastV,
  `validate_method`).
- `internvl_baseline_bench/selection.py`: `fastv_indices`. `internvl_baseline_bench/config.py`: `METHODS`, `layer_token_counts`.
- Test patterns: `tests/test_internvl_baseline_bench.py` (cached decode == uncached recompute with frozen selection; batch == single with
  frozen selection; RoPE positions kept; every camera kept; FastV top-k checked against full attention).
- Adapt to the vendored `drivelmm_o1/remote/modeling_internlm2.py` (attention forward signature, `rotary_emb(v, seq_len=...)`,
  `apply_rotary_pos_emb`, `repeat_kv`, tuple `past_key_value`) and to `InternVLChatModel.generate(..., visual_features=...)`
  (`drivelmm_o1/remote/modeling_internvl_chat.py:357-366`), which builds `inputs_embeds` and calls the language model's `generate`.
  Not verified yet: the view of a visual token = index // 256 (true in the 2B repo; check here).

## F. Configs on 32 layers (expected per-layer visual-token counts; tests must assert them)
| Config | layers 0-1 | layers 2-15 | layers 16-31 | Mean over 32 layers |
|---|---|---|---|---|
| `mvpruner_153` | 262 | 262 | 45 | 153.5 |
| `mvpruner_76` | 141 | 141 | 13 | 77.0 |
| `fastv_153` | 1536 | 153 | 153 | 239.4375 |
| `fastv_76` | 1536 | 76 | 76 | 167.25 |

## G. New code (names are proposals; propose better ones and ask)
- `drivelmm_o1_prune/` (new package at the repo root):
  - `config.py`: the 4 configs (`name`, `family`, `stages`, `attention_layer`), the generation policy of A, `layer_token_counts`.
  - `selection.py`: ported `allocate_bounded_budget`, `stage1_indices`, `stage2_indices`, `fastv_indices`.
  - `positions.py`: per sample, from the `Engine.encode` output: `image_positions` (1,536), `question_positions` (whole question, A / C.3),
    `query_position` (last prompt token). Validates the spans.
  - `engine.py`: pruning session on the vendored InternLM2 + `generate_batch` (greedy, EOS, 2,000 tokens, batch 4 with left padding).
    Equal budgets for every row of a batch.
  - `runner.py`: resumable run of one config over the 4,634 samples. `run.json` identity (config spec, generation policy, dtype, ids sha256,
    sha256 of the new package files); refuse a mismatching identity; skip done rows. `predictions.jsonl` with `row`, `id`, `answer`,
    `new_tokens`, `eos`, `prompt_tokens` (same as `RunStore.put`), so `python -m drivelmm_o1.judge --run-dir OUT/<config>` works unchanged.
    `stages.jsonl` (selected token indices per stage, per-view counts). `resources.json` (VRAM/RAM/disk peaks, like the base run).
  - `acc.py`: offline ACC over all MCQ rows with `compute_mcq_score`; writes `acc.json` (overall, per question type, counts, rows without
    any marker). Also computes the same ACC for the base L4 run so the table compares like with like (the base run's 0.6144 used the other
    rule, `drivelmm_o1.scoring.score_mcq`).
  - `__main__.py`: `python -m drivelmm_o1_prune generate --config NAME --checkpoint-dir CK --cache-dir CACHE --out OUT [--limit N]
    [--batch-size 4]` and `python -m drivelmm_o1_prune acc --run-dir RUN [--base-run BASE]`.
- `scripts/run_prune_4090.sh`: `set -euo pipefail`; env vars VENV_PATH, CHECKPOINT_DIR, CACHE_DIR, OUTPUT_DIR, CONFIGS; logs host, time,
  `nvidia-smi`, Python/torch/transformers versions; runs the configs one after another (resume), then `acc`. The venv must have
  `transformers==4.46.3` (`requirements.txt`).
- `tests/test_drivelmm_o1_prune.py`.

## H. Verification to run and report (real output)
- Phase 1 (before code): re-check every fact in C, D, E and the counts of F against the files; report each as confirmed / different (file:line).
- CPU tests with a tiny vendored InternLM2 (few layers, small hidden size):
  - no stage scheduled -> logits equal the unpatched model;
  - pruned cached decode == uncached recompute with the frozen selection;
  - batch of 4 with left padding == each row alone (frozen selection);
  - compaction keeps the original RoPE positions; every view keeps at least one token when the budget allows (as in 2B);
  - per-layer counts of F (scaled-down layer count in the model tests, plus a pure-config test of the 32-layer table);
  - FastV picks the top-k of the last-token attention (checked against full attention);
  - the ACC function equals `compute_mcq_score` on every MCQ row; non-MCQ rows are ignored; MCQ count = 2,391;
  - `drivelmm_o1.judge.read_predictions` reads the produced `predictions.jsonl`;
  - resume skips done rows; a changed identity is refused.
- With the real tokenizer (CPU, no model): on all 4,634 prompts, `question_positions` decodes exactly to the question text and
  `query_position` is the last prompt token.
- Full `pytest` of the repo: pass/fail counts and the failing test names.
- `git status`: only new files.
- GPU (only when the user says so): a small smoke (`--limit`) per config on the 4090; check peak VRAM and the recorded per-layer counts;
  then the full run.
