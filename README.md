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

`stop` does nothing unless `FORCE_STOP=1`: stop the runtime only when you decide to (an idle L4 still burns about 2.7 CU/h).
Progress: `scripts/colab_progress.sh [SESSION] [RUN]` (one read-only report) or `scripts/colab_watch.sh [SESSION] [RUN] [SECONDS]` (one self-updating line).

### Backup to Drive and restore after a lost runtime
- `drive`: checks `/content/drive/MyDrive`; if missing it runs `colab drivemount`, which needs you to approve the browser prompt and press Enter within about two minutes.
- `backup`: starts `scripts/vm_backup.py` on the runtime (idempotent, every `BACKUP_MINUTES`, default 15) into `MyDrive/drivelmm_o1_runs/full/`: run files, the log,
  only the finished lines of `predictions.jsonl`, and the attention rows that are new since the last pass as `attn_chunks/rows_<first>_<last>_<ts>.npz` (fp32, so lossless).
  A last pass runs when `<RUN>.exit` appears.
- `restore` (on a new runtime, after `up -> setup -> model -> cache -> drive`): `scripts/restore_run.py` rebuilds `runs/full` from Drive. A row is kept only when it has both its prediction
  line and its attention in a valid chunk (a cut last line or a truncated/non-finite chunk is skipped with a warning; the remaining rows are simply generated again). It refuses to
  write into a run that already has data; `--report-only` writes nothing; `--compare-with LIVE_RUN` checks the rebuilt rows bit-for-bit against a running job.
  Then run `calibrate` if the GPU is not the same L4 (pick `BATCH`), `backup`, and `full`, which continues from the restored rows.
- Do not edit `runner.py`, `model.py` or `attention.py` between the interrupted run and the resumed one: `run.json` records the identity and a different one is refused.
  Batch size and GPU are not part of the identity, but a different batch can change a few answers slightly (padding), so compare by rows rather than expecting identical text.
- Checked: `tests/test_restore_run.py` (restored then resumed run equals an uninterrupted one, answers and both attention arrays) and, on the live L4 runtime, 3400 backed-up rows
  against the running job: 0 attention rows and 0 prediction lines differ.

## Judge scoring exactly like MVPruner (full 4634, or fixed samples of 100 / 10)
`drivelmm_o1/judge.py` reproduces MVPruner's `drivelmm-o1/evaluation/evaluation_script.py` (commit 53ecc44). `drivelmm_o1/judge_prompt.py` is generated
from that file by `scripts/gen_judge_prompt.py`: system prompt, 13 keys, JSON schema and the functions `extract_final_answer`, `extract_options`,
`parse_score_json`, `compute_mcq_score`, `summarize` are its source text. `tests/test_judge_mvpruner.py` runs MVPruner's own `process_item`,
`evaluate_steps`, `summarize` and `write_csv` on all 4634 questions of a run and checks byte for byte the same requests, rows, summary and CSV.
Standard library only (any Python 3.10+). The key comes from the environment of the window you run in; it is never printed or stored:
```
cmd:  set OPENAI_API_KEY=sk-...        PowerShell:  $env:OPENAI_API_KEY="sk-..."

python -m drivelmm_o1.judge --probe [--batch]                         # one synthetic request / a 2-request batch
python -m drivelmm_o1.judge --run-dir RUN --set 10                    # one request at a time, as MVPruner
python -m drivelmm_o1.judge --run-dir RUN --set 100 --batch           # OpenAI Batch API: the same requests, half price, <= 24 h
python -m drivelmm_o1.judge --run-dir RUN --set full --batch          # all 4634 questions
python -m drivelmm_o1.judge --run-dir RUN --set full --status | --dry-run | --batch-status | --batch-cancel
```
What MVPruner does, and so what this does, for every question (MCQ and open alike, including the 41 with an empty reference):
- question = the prompt the model saw (`prompt + "\n<image>\n" + question`, as MVPruner's inference.py stores it), ground truth =
  `**Step-by-Step Reasoning**: <steps> **Final Answer**: <final answer>`, response = the model's whole answer;
- gpt-4o-mini, temperature 0, max_tokens 500, strict JSON schema with 13 keys (12 metrics + "Overall Score", which the judge computes itself);
- an API failure is retried (the openai client's 2 own retries inside each of MVPruner's 3 attempts, 2 s / 4 s apart); an unreadable reply is
  not retried; a question that still fails is dropped and never sent again; scores = mean over the judged questions x10.
  "Overall Score" x10 is MVPruner's Overall Reasoning (baseline 74.37 in its Table 1). `summary.json` also carries MVPruner's `mcq_accuracy`
  (letter match, no AI, over the judged questions; not in the paper). `scores.json` of the run is unchanged.

Output `results/judge/<run>/<set>_<model>[_<--out-name>]/` inside this repo (`<run>` = last two parts of `--run-dir`, e.g. `o1l4_full`; `results/` is git-ignored; `--results-dir` changes the base): `eval.json`, `eval.csv`, `summary.json` (MVPruner's files and format),
`judgments.jsonl` (outcome, raw reply, usage, the model version the API returned), `extras.json` (dropped questions, per type, Overall without the
41 empty references, cost, and for the samples an estimate of the full set with a bootstrap interval), `meta.json`, `batch.json` (batch mode).
- Samples (`drivelmm_o1/data/judge_ids_100.json`, `python -m drivelmm_o1.judge_select`): 100 of the 4593 questions with a reference, all 10 types in
  proportion (11/10/11/11/11/10/9/9/8/10), PAM k-medoids on TF-IDF of the inputs, one per frame; the 10 = per type the chosen question of the largest
  cluster. MVPruner has no such samples; on them the same formula applies.
- Batch mode: batches of `--chunk` (1000) requests one after another; an error line counts as one attempt (resent up to 3), a question an expired or
  cancelled batch never reached is resent without counting. Ctrl-C leaves the batch running; the same command collects it.
- What cannot be the same: the gpt-4o-mini version behind the name (recorded), temperature-0 noise, and the generation itself (see below).
- `--provider nvidia` sends the same requests plus `enable_thinking: false` to Nemotron: not comparable with MVPruner.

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

## Attention and entropy per layer (`attn_last.npy` / `attn_mean.npy`)

`python -m drivelmm_o1.attention_report --attn PATH/attn_last.npy [--out results/attention]` (numpy + matplotlib only, no model, no GPU) reads **one** attention export
`[samples, layers, 1536]` and writes `attention_<name>/` (and `attention_<name>.zip`): `figures/` (PNG + PDF: `curves`, `token_atlas`, `spatial_atlas`, `layer_histogram`),
`summary.npz` (sample-mean map `[layers, 1536]`, the curves, their std) and `summary.json` (file sha256, formula, note). Layers are read from the file (32 here).
- **Mean attention per image token**, per layer: the mean over the samples and over all 1536 image tokens (the six cameras together) = the image attention mass / 1536; band = +-1 std across samples.
- **Normalised entropy**, per layer: `p = v / sum(v)` over the 1536 image tokens, `H = -sum p ln p / ln 1536` (uniform = 1, one token = 0), mean over samples, band = std across samples.
  MVPruner (Fig. 2b) gives no formula ("entropy of text-to-vision attention at each layer"); this one is our choice and is not confirmed by the paper.
- `attn_last` is one query, so its entropy is that of one attention row. `attn_mean` is already the mean over the queries after `</img>`, so its entropy is that of the averaged map
  (>= the mean of the per-query entropies); per-query entropies would need a new generation run.
- A row of zeros (an unfinished run), NaN, a negative value or image attention above 1 stops the run with a count; nothing is written.
- Kaggle: `notebooks/attention_report_kaggle.ipynb` (built by `scripts/make_notebooks.py`): attach a dataset holding `attn_last.npy` / `attn_mean.npy`, turn Internet on (the code is cloned from the
  `drivelmm-o1` branch, which must be pushed), set `ATTN_FILE` to the one file to draw, run; download `/kaggle/working/attention_<name>.zip`. Change `ATTN_FILE` and run the last cells for the other file.

## AgilePruner token rule: measurements on the saved data (`drivelmm_o1_select/agile_report.py`)

Before any LLM run: how much the rule of AgilePruner (ICLR 2026, Sec. 4.3) changes the 76 tokens of `qcts_mean_q_76`, with the LLM attention scores in place of the [CLS] attention.
Kaggle, CPU only: `notebooks/agile_report_kaggle.ipynb` (datasets `huyhuy12334/cache-drivelmmo1-test` and `huynguyn12123/attn-mean-2b`, Internet on, the `drivelmm-o1` branch pushed);
locally `python -m drivelmm_o1_select.agile_report --attn DIR --cache DIR`. Output `agile_report.zip`: `summary.json`, `per_frame.npz`, `per_question.npz`, figures.

- Rule: tokens from the highest score down; a kept token removes those within `tau = min(rank * slope * factor, cap)` (cosine distance on the projected features, all six cameras together);
  too few survivors are filled with the best-scored rest. `slope`: 0.01 (paper) or `cap / 76` (ours).
- `factor`: `same` (1), `erank` (erank of the frame / mean over the frames), `erank_stretch` (1 + 0.2 x z-score; ours, o1 erank hardly varies), `entropy` and `exp_entropy`
  (of the question's scores / mean over all questions). The paper adapts on erank and, as a variant, on attention entropy.
- `T`: largest cap (step 0.05) at which 95% of the questions get 76 tokens without the fill; measured caps are T/4, T/2, 3T/4, T and 0.25.
- `data/mcq_hits_76.npz`: right/wrong of the finished `div_76` and `qcts_mean_q_76` runs on the 2391 MCQ questions, only to see whether diversity helps more on some frames.

## Sum32, MAP (QCTS) and Prune2Drive (`drivelmm_o1_select`)

| Config | Visual tokens kept | Cut before layer | Token choice |
|---|---|---|---|
| `sum32_76` | 76 | 0 | attention of the last prompt token summed over the 32 layers; top 76 over the six cameras |
| `qcts_76` | 76 | 0 | layer with the largest Jensen-Shannon divergence from the reference question "What is shown in these images?"; top 76 of that layer. Query = last token (MAP averages the question tokens), no diversification |
| `qcts_mean_q_76` | 76 | 0 | as `qcts_76`, but the attention is averaged over the question tokens (MAP Eq. 1), for the question and for the reference question; multiple choice: only the question, up to its `?` |
| `qcts_mean_qa_76` | 76 | 0 | as `qcts_mean_q_76`, averaged over the whole question text including "Choose from ..." and the options. Open questions: same tokens, so their answers are copied from `qcts_mean_q_76` (`reused.json`) |
| `sum32_mean_qa_76` | 76 | 0 | as `sum32_76`, but the attention of each layer is the mean over the question text including "Choose from ..." and the options (the `qa` tokens of `qcts_mean_qa_76`) instead of the last prompt token |
| `sum32_mean_q_76` | 76 | 0 | as `sum32_mean_qa_76`, mean over the question only (the `q` tokens of `qcts_mean_q_76`); open questions keep the same tokens as `sum32_mean_qa_76` |
| `qcts_mean_q_57_div19` | 76 | 0 | the 57 best tokens of `qcts_mean_q_76` + 19 diverse tokens: each step adds the token with the largest part outside the span of the kept ones (MAP Eq. 4 without its attention factor, every token scaled to length 1) |
| `div_76` | 76 | 0 | 76 diverse tokens, no attention and no question: the same for every question of a frame. First token: lowest mean cosine to the whole image |
| `div_raw_76` | 76 | 0 | as `div_76`, but on the features as they are, so longer tokens are also preferred. First token: the longest |
| `prune2drive_153` | 153 | 1 | T-FPS per camera, 16/58/26/16/26/11 tokens (FL, F, FR, BR, B, BL) |
| `prune2drive_76` | 76 | 1 | T-FPS per camera, 8/29/13/8/13/5 tokens |
| `prune2drive_109` | 109 | 1 | T-FPS per camera, 11/41/19/11/19/8 tokens: 90% pruned on average over the layers |
| `prune2drive_30` | 30 | 1 | T-FPS per camera, 3/12/5/3/5/2 tokens: 95% pruned on average over the layers |
| `tfps_pre_76` | 76 | 0 | `prune2drive_76` moved before the LLM: same rule, counts and first tokens, on the projected image features |
| `prune2drive_76_pre` | 76 | 0 | exactly the tokens the finished `prune2drive_76` run kept after layer 0, cut before the LLM instead (analysis only: choosing them needs layer 0) |
| `hawk_153`, `hawk_76` | 153 / 76 | 0 | HAWK: query / key projections of layer 0 without RoPE, mean over the question and options, unit length per head, weighted sum over the heads; top-k over the six cameras |
| `hawk_all_153`, `hawk_all_76` | 153 / 76 | 0 | the same with the head weights measured over all layers (`hawk_weights_8b_all_layers.json`) |
| `prunesid_dyn_153`, `prunesid_dyn_76` | 153 / 76 on average over the questions | 0 | PruneSID, Dyn version, on the image features only: PCA groups, redundant tokens dropped, a share per group. Every frame has its own number of tokens (more for a more varied image) |
| `agile_76` | 76 | 0 | the scores of `qcts_mean_q_76` with the rule of AgilePruner: from the best token down, a kept token removes the later ones with a cosine distance below `min(0.01 x rank, 0.55)` |
| `agile_erank_76` | 76 | 0 | as `agile_76`, `0.01 x rank` times the erank of the frame / its mean over the 539 frames. erank on the 1536 tokens, every camera centred on its own mean token |
| `agile_stretch_76` | 76 | 0 | as `agile_76`, times `1 + 0.2 x` the z-score of that erank (ours; the erank of o1 varies little and mostly separates night from day) |
| `agile_exph_76` | 76 | 0 | as `agile_76`, times exp(H) / its mean over the questions, H = entropy of the question's scores (the paper's variant uses H itself) |
| `agile_minent_76` | 76 | 0 | as `agile_76`, on the attention of the layer where the question's attention has the lowest entropy, out of layers 12 to 24 (no reference question) |
| `agile_minent500_76` | 76 | 0 | as `agile_minent_76`, the entropy of a layer computed on its 500 largest values only |
| `agile_layer19_76` | 76 | 0 | as `agile_76`, on the attention of layer 19 for every question (the layer `agile_minent_76` takes most often) |

"Visual tokens kept" is the number after the cut. Layer 0 of Prune2Drive sees all 1536 tokens, so `prune2drive_153` / `prune2drive_76` average 196.2 / 121.6 tokens per layer
(87.2% / 92.1% pruned). The papers count the average over the layers: `prune2drive_109` / `prune2drive_30` average 153.6 / 77.1, next to 153.5 / 77 of `mvpruner_153` / `mvpruner_76`.

The per-camera ratios are `[0.06, 0.22, 0.10, 0.06, 0.10, 0.04]`, a commented line of the DriveLMM-o1 modeling file the Prune2Drive author attached to
[issue #3](https://github.com/MinhaoXiong/Prune2Drive/issues/3), scaled to the budget (no TPE search). The first T-FPS token is random, seeded by (0, question row, camera).
Kept tokens keep their original positions; bf16, greedy, batch 8 (reference pass: 4), at most 2000 new tokens.

Commands: `python -m drivelmm_o1_select {attention,reference,select,generate}` (see `--help`); ACC: `python -m drivelmm_o1_prune acc --run-dir OUT/<config>`.
`attention` measures `attn_last.npy` + `run.json` for all questions, so that `select` compares questions and reference measured on the same GPU. With an export of another machine, pass it to
`reference --attn`: 8 questions are measured again and the run stops if they differ (cosine < 0.99).

RTX 4090, one command (after pushing this branch): `scripts/rtx_4090/submit_select_quality.sh` (the usage lines are at its top). Run `LIMIT=10` first.
Results: `~/my_drivelmmo1/outputs_quality/<config>/`; reference attention and selections: `~/my_drivelmmo1/selection/`; question attention: `~/my_drivelmmo1/attention_4090/`.

The two `qcts_mean_*` configs have their own command: `scripts/rtx_4090/submit_qcts_mean.sh` (attention: `~/my_drivelmmo1/attention_4090_mean/`, ~1.8 GB; same results folder).

The two `sum32_mean_*` configs measure nothing: `scripts/rtx_4090/submit_sum32_mean.sh` downloads `attn_mean_qa.npy`, `attn_mean_q.npy` + `run.json` (files of `attention_4090_mean/`) from the public
Kaggle dataset `huynguyn12123/attn-mean-2b` (the DriveLMM-o1 8B files despite the name), selects, then generates and computes ACC for both configs in one job (same results and selection folders;
usage at the top of the script).

The diversity configs (`qcts_mean_q_57_div19`, `div_76`, `div_raw_76`) have one command: `scripts/rtx_4090/submit_diversity.sh`. It downloads the attention from the same Kaggle dataset, selects from the
attention and the Part A feature cache (`select --cache-dir`), then generates and computes ACC for the three in one job (same results and selection folders).

`prune2drive_109`, `prune2drive_30` and `tfps_pre_76`: `scripts/rtx_4090/submit_p2d_1gpu.sh` runs them one after the other on one GPU (`--gpu-memory 26000`).
For two GPUs: `scripts/rtx_4090/submit_p2d_2gpu.sh` (`--gpu-memory 26000 --gpus 2`). It downloads the cache and the checkpoint once;
one GPU runs `tfps_pre_76` then `prune2drive_30`, the other `prune2drive_109` (logs: `outputs_quality/log_p2d_gpu{0,1}.txt`; same results and selection folders).

`prune2drive_76_pre`: `scripts/rtx_4090/submit_p2d_76_pre.sh` (one GPU, `--gpu-memory 26000`). Its tokens are in `drivelmm_o1_select/data/`, made by
`python -m drivelmm_o1_select select --config prune2drive_76_pre --from-run <prune2drive_76 run> --out drivelmm_o1_select/data`.

AgilePruner rule: `scripts/rtx_4090/submit_agile.sh` selects, generates and computes ACC for `agile_76`, `agile_exph_76`, `agile_stretch_76` and
`agile_erank_76` (one GPU, `--gpu-memory 26000`); `scripts/rtx_4090/submit_agile_layers.sh` does the same for `agile_minent_76`, `agile_layer19_76` and `agile_minent500_76`.

PruneSID: `scripts/rtx_4090/submit_prunesid.sh` selects, generates and computes ACC for its two configs (one GPU, `--gpu-memory 26000`).

HAWK takes two jobs, one after the other (same options):
1. `scripts/rtx_4090/submit_hawk_weights.sh` measures the weights of the 32 heads of layer 0, which the authors only released for Qwen2.5-VL: the rise of the loss on the reference
   answers of 1,500 train questions (`drivelmm_o1_select/data/hawk_calibration.json`: 150 per question type) when the image is hidden from one head. Result: `~/my_drivelmmo1/hawk_weights/` (`weights.json`
   also holds the weights of the two halves of the questions and their correlation). After checking them, copy `weights.json` to `drivelmm_o1_select/data/hawk_weights_8b.json` and push.
   `scripts/rtx_4090/submit_hawk_weights_all_layers.sh` is the same measurement with the head of the same number hidden in every layer (the paper does not say which layers it ablates).
   Result: `~/my_drivelmmo1/hawk_weights_all_layers/`; its `weights.json` is `drivelmm_o1_select/data/hawk_weights_8b_all_layers.json`, used by `scripts/rtx_4090/submit_hawk_all_layers.sh`
   (`hawk_all_153`, `hawk_all_76`).
2. `scripts/rtx_4090/submit_hawk.sh` selects, generates and computes ACC for its two configs; it stops at once when the weights file is not in the repo.

Differences from the released PruneSID code: mean similarity by Eq. 4 of the paper, kept tokens in image order for both budgets, and the budget per image (Eq. 7), which that code does not contain;
the randomised PCA is seeded with 0 before every frame. HAWK keeps exactly 153 (its code would round up to 154); the head weights come from the loss, the paper uses benchmark scores.

Latency (efficiency benchmark, Prune2Drive 153 only): `scripts/rtx_4090/submit_efficiency_p2d.sh`, results in `~/my_drivelmmo1/outputs_eff_p2d/`.
Prune2Drive 109 (90% on average over the layers): `scripts/rtx_4090/submit_efficiency_p2d_109.sh`, same protocol, results in `~/my_drivelmmo1/outputs_eff_p2d_109/`; it stops if the GPU is busy.
`Sel. (ms)` covers T-FPS (all six cameras at once) and the compaction.
HAWK 153 (all-layer head weights) and PruneSID-Dyn 153, one job, same protocol: `scripts/rtx_4090/submit_efficiency_hawk_prunesid.sh`, results in `~/my_drivelmmo1/outputs_eff_hawk_prunesid/`.
The whole choice is inside the prefill time, the budget of the image and the CPU part of PruneSID included; `tokens.jsonl` holds the chosen tokens and, for PruneSID, the CPU part in ms.
