"""Build the seven output-free Kaggle notebooks of internvl_driving_pruners.

Reuses (imports, does not modify) the shared source-sync cell of the analysis notebooks.
"""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
BRANCH = 'duong-ablation'

INPUTS = '''
PROJECTED_CACHE_INPUT = ''  # unpacked projected cache folder ({cache})
MERGED_MODEL_INPUT = ''     # optional: existing merged FP16 LoRA model folder
ADAPTER_REPO = ''           # required if no merged model is attached/found
ADAPTER_REVISION = 'main'
BASE_INPUT = ''
PREPARED_INPUT = ''         # optional local folder with train/val/test.jsonl
BATCH_SIZE = 8              # per GPU
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        _token = UserSecretsClient().get_secret('HF_TOKEN')
        if _token:
            os.environ['HF_TOKEN'] = _token
        del _token
    except Exception:
        pass
COMMON = dict(projected_cache_input=PROJECTED_CACHE_INPUT, merged_model_input=MERGED_MODEL_INPUT,
              adapter_repo=ADAPTER_REPO, adapter_revision=ADAPTER_REVISION, base_input=BASE_INPUT,
              prepared_input=PREPARED_INPUT, source_identity=SOURCE_IDENTITY)
'''


def header(output_dir):
    from scripts.build_internvl_analysis_notebooks import setup
    text = setup()
    for old, new in (
        ("SOURCE_BRANCH = 'internvl2-5-2b-benchmark'", f"SOURCE_BRANCH = '{BRANCH}'"),
        ("OUTPUT_ROOT = Path('/kaggle/working/internvl_analysis_outputs')", f"OUTPUT_ROOT = Path('/kaggle/working/{output_dir}')"),
        ("PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')",
         "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_topk_benchmark', 'internvl_sum24', 'internvl_driving_pruners', 'drivevqa_eval')"),
        ("SOURCE/'internvl_analysis/requirements.txt'", "SOURCE/'internvl_driving_pruners/requirements.txt'"),
    ):
        if old not in text:
            raise RuntimeError(f'Shared setup cell changed; cannot find {old!r}')
        text = text.replace(old, new)
    text += ('\nimport shutil\nif shutil.which("java") is None:  # METEOR and PTB tokenizer need Java\n'
             '    subprocess.run(["apt-get", "update", "-qq"], check=True)\n'
             '    subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-17-jre-headless"], check=True)\n')
    return text


def notebook(intro, codes):
    cells = [dict(cell_type='markdown', metadata={}, source=textwrap.dedent(intro).strip().splitlines(keepends=True))]
    for code in codes:
        code = textwrap.dedent(code).strip('\n') + '\n'
        ast.parse(code)
        cells.append(dict(cell_type='code', metadata={}, source=code.splitlines(keepends=True),
                          execution_count=None, outputs=[]))
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                           language_info=dict(name='python', version='3.12')),
                nbformat=4, nbformat_minor=5)


def benchmark():
    intro = f'''
    # InternVL2.5-2B (LoRA): Prune2Drive / MVPruner / MAP on DriveLM test

    New package `internvl_driving_pruners` (branch `{BRANCH}`). Enable **Internet + T4 x2**.
    Each entry of `CONFIGS` is one experiment over the full test split (16,817 questions):
    greedy natural-EOS (max 512 tokens), scored with `drivevqa_eval` (PTB COCOEvalCap BLEU1-4 / METEOR /
    ROUGE-L / CIDEr + ACC on 7,525 closed-vocabulary questions). Smoke subsets are not scored.

    * `prune2drive`: per-view T-FPS before decoder layer `layer` (official: 1), keeping `total_tokens`
      visual tokens from that layer on (paper convention, e.g. 153 / 76). `ratios='tpe:/path/best.json'` from the
      TPE notebook, `'uniform'` or six numbers. The TPE `best.json` holds raw ratios of ONE search; here they are
      normalised so the kept tokens equal `total_tokens` (official: change the hard-coded 0.1), so the same file
      serves 153 and 76.
    * `mvpruner`: stage 1 before `stage1_layer` (paper: 0), stage 2 before `stage2_layer` (team: 12 of 24).
      `total_tokens` = visual tokens averaged over all 24 layers (paper's budget; stages keep r and r^2),
      or explicit `r1`, `r2`. `relevance_norm='raw'` is the paper; `'minmax'` is an optional deviation.
    * `map`: needs the predictor `best.pt` from the MAP training notebook; `mode` = `global` or `per_view`.
    * `full`: no pruning (reference).

    `tokens_per_view` = average kept tokens per camera (default 64 of 256).
    Re-running resumes; adding new configs to an existing OUTPUT is allowed, changing one is not.
    '''
    codes = [header('internvl_driving_pruners_outputs'), INPUTS.format(cache='test-only or all-split') + '''
# best.json of the Prune2Drive TPE notebook (one search; attach its output as an input).
TPE_BEST = '/kaggle/input/<tpe-notebook>/internvl_driving_pruners_tpe/search/best.json'
# Configs generated in THIS version; configs finished in earlier versions stay in OUTPUT and are reported.
CONFIGS = [
    dict(method='prune2drive', layer=1, total_tokens=153, ratios='tpe:' + TPE_BEST),
    dict(method='prune2drive', layer=1, total_tokens=76, ratios='tpe:' + TPE_BEST),
    # dict(method='prune2drive', layer=1, total_tokens=153, ratios='uniform'),
    # dict(method='mvpruner', stage1_layer=0, stage2_layer=12, total_tokens=153, relevance_norm='raw'),
    # dict(method='full'),
]
LIMIT = None           # e.g. 200 for a quick smoke run (use a separate OUTPUT)
PREVIOUS_OUTPUT = ''   # earlier version's OUTPUT folder (contains run.json), attached as an input; '' = none
OUTPUT = OUTPUT_ROOT / ('benchmark' if LIMIT is None else f'smoke{LIMIT}')
''', '''
# 3. Resolve model/cache/test prompts and freeze every config.
from internvl_driving_pruners.runtime import prepare_benchmark
ROOT, RUN = prepare_benchmark(OUTPUT, configs=CONFIGS, batch_size=BATCH_SIZE, limit=LIMIT,
                              previous_output=PREVIOUS_OUTPUT, **COMMON)
from internvl_driving_pruners.runtime import completed_configs
from internvl_benchmark.store import read_json
print(ROOT, RUN['fingerprint'])
print('finished earlier:', completed_configs(ROOT))
for name in read_json(ROOT / 'requested.json')['configs']:
    config = read_json(ROOT / 'configs' / name / 'config.json')
    print('run now:', name, config.get('ratios'))
''', '''
# 4. Launch one worker per GPU (configs are split round-robin) and wait. Rerun to reconnect.
from internvl_driving_pruners.runtime import launch_benchmark
from internvl_driving_pruners.jobs import wait
if launch_benchmark(ROOT) is not None:
    wait(ROOT)
''', '''
# 5. Score and summarise every config finished so far (this and earlier versions).
from internvl_driving_pruners.reporting import score_benchmark
NAMES = completed_configs(ROOT)
summary = score_benchmark(ROOT, names=NAMES)
import pandas as pd
display(pd.DataFrame(summary).drop(columns=['params']))
''', '''
# 6. Result ZIP (predictions, metrics, summary; no model/cache).
from internvl_driving_pruners.reporting import bundle
from IPython.display import FileLink
display(FileLink(str(bundle(ROOT, NAMES))))
''']
    return notebook(intro, codes)


def tpe():
    intro = f'''
    # Prune2Drive: view-adaptive ratio search (TPE)

    Branch `{BRANCH}`. Enable **Internet + T4 x2** (the search uses one GPU). Needs the **all-split** projected
    cache (the frames of test_llama.json rows 500-1000 are DriveLM train frames). Paper Sec. 3.2 + Suppl. Table 8;
    official code `scripts/run_drive_nni.py`, `drive_nni.py`, `llava_arch.py`. Settings and where they come from:

    * data: the official **`test_llama.json`** (Prune2Drive commit `91396f7`, later deleted; sha256-pinned). Upload
      it as a Kaggle dataset and set `LLAMA_INPUT`. Rows `ROWS = (500, 1000)` in file order (official
      `data_all[500:1000]`); question = text after the leading `<image>\\n` (official `question[8:]`),
    * `TPE_TRIALS = 100`, each view ratio alpha ~ U[0.01, 1], first trial all 0.9 (paper Table 8; code: 1000, [0.1, 1]),
    * kept tokens of view v in a trial = int(256 * alpha_v * 0.1 * 6), **not normalised**, as the official code
      (`llava_arch.py`: `fastv_r = fused * 0.1 * 6`), so sum(alpha) sets the total and the penalty acts on it,
    * score = 0.5 * language + 0.5 * ACC - `PENALTY` * sum(alpha), `PENALTY = 0.05` (paper Eq. 2 + Table 8; code 0.03);
      ACC rows = rows whose GT is **one letter** (official `drive_nni.py`, 127 rows here); ACC = **first
      character** of the output == GT (your choice: the model answers `'C. Going ahead.'`; the official code
      compares the whole output);
      language = BLEU1-4/4/3 + ROUGE-L/3 + CIDEr/10/3 (PTB) on all other rows (yes/no included).
      Deviation: pairs follow the GT row by row (the official code splits predictions and GTs separately),
    * greedy decoding, max 1024 new tokens (official `drive_nni.py`),
    * pruning before decoder layer 1 (official inference `fastv_k=1`; the search script used 3).

    **Run order**: first `SMOKE = True` (1 trial, all ratios 0.9, separate OUTPUT), look at how the model answers
    the one-letter rows in the last cell, decide, then `SMOKE = False` for the full search.
    `best.json` keeps the **raw** ratios found here. The benchmark notebook normalises them so the kept tokens
    equal 153 or 76 (one search for both budgets, as changing the official 0.1).
    Trials run one after another in one worker (official `trial_concurrency = 1`). Every trial's raw outputs are
    saved in `trial_outputs/`.
    **Splitting over several Kaggle versions**: attach the previous version's output and set `PREVIOUS_OUTPUT` to
    the folder that contains `run.json` (e.g. `/kaggle/input/<this-notebook>/internvl_driving_pruners_tpe/search`);
    finished trials are kept. Keep the same commit and Kaggle environment between versions.
    '''
    codes = [header('internvl_driving_pruners_tpe'), INPUTS.format(cache='all-split, 4072 frames') + '''
LLAMA_INPUT = ''          # official Prune2Drive test_llama.json (file, or a folder holding it)
SMOKE = True              # True: 1 trial (all 0.9) in OUTPUT smoke/; False: full search in OUTPUT search/
LAYER = 1                 # official fastv_k at inference
ROWS = (500, 1000)        # official drive_nni.py: data_all[500:1000] of test_llama.json (file order)
PENALTY = 0.05            # paper Eq. 2 / Table 8: score - 0.05 * sum(alpha)
TPE_TRIALS = 1 if SMOKE else 100  # paper: max iteration 100
SEARCH_SPACE = (0.01, 1.0)  # paper: ratio lower/upper bound
INITIAL_RATIO = 0.9       # paper: initial pruning ratio (first trial, all views)
SEED = 2026               # TPE sampler seed (NNI in the official code has none)
PREVIOUS_OUTPUT = ''      # earlier version's OUTPUT (contains run.json); '' = none
''', '''
if not LLAMA_INPUT:
    raise ValueError('Set LLAMA_INPUT to the official test_llama.json')
from internvl_driving_pruners.runtime import prepare_tpe
from internvl_driving_pruners.tpe import finished_trials
ROOT, run = prepare_tpe(OUTPUT_ROOT / ('smoke' if SMOKE else 'search'), layer=LAYER, rows=ROWS, penalty=PENALTY,
                        trials=TPE_TRIALS, search_space=SEARCH_SPACE, initial_ratio=INITIAL_RATIO,
                        llama_input=LLAMA_INPUT, seed=SEED, batch_size=BATCH_SIZE, previous_output=PREVIOUS_OUTPUT,
                        **COMMON)
from internvl_benchmark.store import read_jsonl
inputs = read_jsonl(ROOT / 'inputs.jsonl')
print(ROOT, run['fingerprint'], 'finished trials:', finished_trials(ROOT))
print('rows', inputs[0]['sample_id'], '...', inputs[-1]['sample_id'], '| one-letter GT (ACC):',
      sum(r['acc_type'] == 'choice' for r in inputs), '| language:', sum(r['acc_type'] is None for r in inputs))
''', '''
# One sequential worker on GPU 0; rerun to reconnect.
from internvl_driving_pruners.runtime import launch_tpe
from internvl_driving_pruners.jobs import wait
if launch_tpe(ROOT, gpu=0) is not None:
    wait(ROOT)
''', '''
from internvl_driving_pruners.tpe import write_best
from internvl_driving_pruners.prune2drive import view_counts
best = write_best(ROOT)  # also works on a partial study (best so far)
print(json.dumps(best, indent=1))
print('kept tokens in the search:', best['search_tokens'], '(sum of ratios', round(best['sum_ratios'], 3), ')')
for total in (153, 76):
    print(total, 'tokens in the benchmark -> per view', view_counts(best['ratios'], total))
print('Benchmark ratios: ' + repr('tpe:' + str(ROOT / 'best.json')))
''', '''
# How the model answers the one-letter (A/B/C/D) rows in the first trial.
import collections
first = read_jsonl(ROOT / 'trial_outputs' / 'trial_0000.jsonl')
choice = [r for r in first if r['acc_type'] == 'choice']
print('one-letter rows:', len(choice), '| first char == GT (ACC):', sum(r['prediction'][:1] == r['reference'] for r in choice),
      '| raw output == GT:', sum(r['prediction'] == r['reference'] for r in choice),
      '| output is one letter:', sum(len(r['prediction']) == 1 and r['prediction'].isalpha() for r in choice))
print(collections.Counter(r['prediction'] for r in choice).most_common(15))
question = {r['sample_id']: r['question'] for r in inputs}
for r in choice[:10]:
    print('-' * 80); print('Q:', question[r['sample_id']]); print('GT:', repr(r['reference']), '| output:', repr(r['prediction']))
''']
    return notebook(intro, codes)


def map_train():
    intro = f'''
    # MAP ("MAPML", arXiv 2608.06411): teacher extraction + predictor training

    1. `teacher_ref`: attention of the reference question "What is shown in this image?" at all 24 layers, once per frame.
    2. `teacher`: attention of each real question at all layers; QCTS picks l* = argmax JS(p^l, p^l_ref).
    3. `train`: AttentionPredictor (MLP + W_Q/W_K + RoPE) with KL(teacher || prediction); best epoch by validation KL.

    The paper gives no predictor sizes, d, optimiser, epochs or K0: the defaults below are our choices.
    `DATASET` selects the dataset adapter (only `drivelm` implemented). Needs the **all-split** cache.
    Every phase resumes after interruption. Output: `predictor/best.pt` for the benchmark notebook.
    '''
    codes = [header('internvl_driving_pruners_map'), INPUTS.format(cache='all-split, 4072 frames') + '''
DATASET = 'drivelm'
TRAIN_SAMPLES = 20000
VAL_SAMPLES = 2000
SEED = 2026
PREDICTOR = dict(hidden_dim=1024, proj_dim=128, rope_base=1_000_000.0)
EPOCHS = 3
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.0
TRAIN_BATCH_SIZE = 16
OUTPUT = OUTPUT_ROOT
''', '''
from internvl_driving_pruners.runtime import prepare_map
ROOT, RUN = prepare_map(OUTPUT, dataset=DATASET, train_samples=TRAIN_SAMPLES, val_samples=VAL_SAMPLES, seed=SEED,
                        batch_size=BATCH_SIZE, predictor=PREDICTOR, epochs=EPOCHS, learning_rate=LEARNING_RATE,
                        weight_decay=WEIGHT_DECAY, train_batch_size=TRAIN_BATCH_SIZE, **COMMON)
print(ROOT, RUN['fingerprint'])
''', '''
# Phases run in order; rerun this cell after any interruption.
from internvl_driving_pruners.runtime import launch_map
from internvl_driving_pruners.jobs import wait
for PHASE in ('teacher_ref', 'teacher', 'train'):
    print('phase', PHASE)
    if launch_map(ROOT, PHASE) is not None:
        wait(ROOT)
''', '''
from internvl_benchmark.store import read_json
history = read_json(ROOT / 'predictor' / 'history.json')
print(history)
print('Predictor for the benchmark notebook:', ROOT / 'predictor' / 'best.pt')
''']
    return notebook(intro, codes)


def direct_pruning():
    intro = f'''
    # Direct pruning on DriveLM test: Sum24 vs MAP-QCTS (top-K) vs MAP-QCTS + diversity (Eq. 4)

    Branch `{BRANCH}`. Enable **Internet + T4 x2**. No predictor or learned scorer: every score comes from the
    full post-LoRA model's own attention, then tokens are chosen over all 6 cameras together (1536 visual tokens)
    and pruned before LLM layer 0. Greedy natural EOS (max 512), scored with `drivevqa_eval` (PTB + ACC; full split only).

    | Config | Score per visual token | Selection |
    |---|---|---|
    | `direct_sum24-last_t0153` | sum over 24 layers of the last-prompt-token attention (existing prompt-attention export) | top-K |
    | `direct_sum24-mean_t0153` | same sum with MAP Eq. 1 attention, renormalised per layer (only if `'mean'` in `SUM24_QUERIES`) | top-K |
    | `direct_sum24-meanraw_t0153` | same sum of the question-token-averaged attention, NOT renormalised per layer (as `last`; only if `'meanraw'` in `SUM24_QUERIES`) | top-K |
    | `direct_qcts-mean_t0153_topk` | MAP Eq. 1 attention at l* = argmax_l JS(p^l, p^l_ref) (Eq. 2) | top-K |
    | `direct_qcts-mean_t0153_k0-0115` | same | MAP Eq. 4: top-K0, then greedy p_i * residual norm |
    | `direct_qcts-last_t0153_topk` / `_k0-0115` | QCTS on the last-prompt-token attention (as Sum24; only if `'last'` in `QCTS_QUERIES`) | top-K / Eq. 4 |

    Eq. 1 = head-averaged, then question-token-averaged text-to-vision attention, L1-normalised. The reference
    question (`REFERENCE_QUESTION`, default plural "What is shown in these images?" for 6 cameras; the paper's
    text is "What is shown in this image?") is run once per frame. The paper gives no K0: default round(0.75*K) like the team (K0=48 for K=64); set it per budget in `K0`.

    Steps: teacher_ref (reference question per frame) -> teacher (Eq. 1 attention of all 24 layers on the test
    rows; skipped if no 'mean'/'meanraw' source) -> scores -> benchmark -> checks.
    Sum24 with the question-token mean only: `SUM24_QUERIES = ['mean', 'meanraw']`, `QCTS_QUERIES = []` (no export
    needed; teacher_ref still runs because the teacher phase also computes QCTS).
    Run first with `SMOKE_ROWS = 200`, then `SMOKE_ROWS = None` (full 16,817 questions, separate OUTPUT).
    Re-running resumes every step. Adding configs (e.g. `'mean'` to `SUM24_QUERIES`) to an OUTPUT is allowed.

    **Splitting the full run over several Kaggle versions** (Save Version > Save & Run All each time):
    1. Version 1: `RUN_CONFIGS = []` builds only the teacher and the scores (or list one or two configs too).
    2. Next version: attach the previous version's output as an input, set `PREVIOUS_OUTPUT` to the folder that
       contains `run.json` (e.g. `/kaggle/input/<this-notebook>/internvl_direct_pruning_outputs/full`), and list the
       configs to generate in `RUN_CONFIGS`. Finished configs, teacher and scores are copied over and never redone.
    3. Every version scores and zips all configs finished so far, so the last version has the whole table.
    Keep the same commit and Kaggle environment between versions (Settings > Environment: pin to original);
    a code or library change makes the run refuse to continue.
    '''
    codes = [header('internvl_direct_pruning_outputs'), INPUTS.format(cache='test-only or all-split') + '''
ATTENTION_INPUT = ''          # unpacked complete prompt-attention export (needed for any 'last'); '' = auto-find
TOTAL_TOKENS = [153, 76]      # 90% and 95% pruning of 1536 visual tokens
K0 = {153: 115, 76: 57}       # absolute K0 of the +diversity (Eq. 4) config, one per budget (default round(0.75*K), as the team's 48/64)
SUM24_QUERIES = ['last']      # 'last' (export), 'mean' (question-token mean, Eq. 1 renormalised per layer),
                              # 'meanraw' (question-token mean, not renormalised, like 'last')
QCTS_QUERIES = ['mean']       # 'mean' = MAP Eq. 1 (paper); add 'last' for QCTS on the same query as Sum24
REFERENCE_QUESTION = 'What is shown in these images?'
SMOKE_ROWS = 200              # None = full test split
OUTPUT = OUTPUT_ROOT / ('full' if SMOKE_ROWS is None else f'smoke{SMOKE_ROWS}')
RUN_CONFIGS = None            # configs to generate in THIS version: None = all, [] = teacher + scores only,
                              # e.g. ['direct_sum24-last_t0153', 'direct_qcts-mean_t0153_topk'] (names printed by Cell 3)
PREVIOUS_OUTPUT = ''          # earlier version's OUTPUT folder (contains run.json), attached as an input; '' = none
''', '''
from internvl_driving_pruners.runtime import direct_status, prepare_direct
from internvl_benchmark.store import read_json
ROOT, RUN = prepare_direct(OUTPUT, total_tokens=TOTAL_TOKENS, k0=K0, sum24_queries=SUM24_QUERIES,
                           qcts_queries=QCTS_QUERIES, reference_question=REFERENCE_QUESTION,
                           attention_input=ATTENTION_INPUT, batch_size=BATCH_SIZE, limit=SMOKE_ROWS,
                           run_configs=RUN_CONFIGS, previous_output=PREVIOUS_OUTPUT, **COMMON)
RUN_NOW = read_json(ROOT / 'requested.json')['configs']
print(ROOT, RUN['fingerprint'])
for name, done in direct_status(ROOT):
    print(f"  {'done ' if done else ('RUN  ' if name in RUN_NOW else 'later')}  {name}")
''', '''
# Teacher: attention of all 24 layers for the reference question (per frame), then Eq. 1 for every test row.
from internvl_driving_pruners.runtime import launch_direct
from internvl_driving_pruners.jobs import wait
for PHASE in ('teacher_ref', 'teacher'):
    print('phase', PHASE)
    if launch_direct(ROOT, PHASE) is not None:
        wait(ROOT)
''', '''
# Scores per test row (CPU): '*-last' from the export, '*-mean' from the teacher.
from internvl_driving_pruners.direct import build_scores
manifest = build_scores(ROOT)
for source, histogram in manifest['layer_histograms'].items():
    print(f'{source}: l* histogram over layers 0..23:', histogram)
''', '''
# Generation of RUN_CONFIGS only: one worker per GPU; rerun to reconnect.
if launch_direct(ROOT, 'benchmark') is not None:
    wait(ROOT)
NAMES = [name for name, done in direct_status(ROOT) if done]  # every config finished so far (this and earlier versions)
print('finished:', NAMES)
''', '''
# Checks: exact budget per row, top-K equals the stable top-K of its scores, Eq. 4 keeps the top-K0 and differs.
from internvl_driving_pruners.direct import check
import pandas as pd
display(pd.DataFrame(check(ROOT, NAMES)))
''', '''
from internvl_driving_pruners.reporting import score_benchmark
summary = score_benchmark(ROOT, names=NAMES)
display(pd.DataFrame(summary).drop(columns=['params']))
''', '''
from internvl_driving_pruners.reporting import bundle
from IPython.display import FileLink
display(FileLink(str(bundle(ROOT))))
''']
    return notebook(intro, codes)



HAWK_FIGURE = '''
# 6. Figure: effect of every head (as paper Fig. 2, right) and the Eq. 3 weight it gets. Reads weights/*.json only, so
#    it can be edited and rerun without touching the runs.
import matplotlib.pyplot as plt
import numpy as np
from internvl_benchmark.store import read_json
TITLES = dict(layer0='Head masked at layer 0 only', all='Same head masked at all 24 layers')
RECORDS = {s: read_json(ROOT / 'weights' / f'{s}.json') for s in TITLES if (ROOT / 'weights' / f'{s}.json').exists()}

def effect(w):
    \"\"\"ACC with the head masked / base ACC, and the half width of its 95% interval over questions (paired).\"\"\"
    n, lost, gained = w['questions'], np.array(w['lost']), np.array(w['gained'])
    change = (gained - lost) / n
    return np.array(w['ablated_acc']) / w['base_acc'], 1.96 * np.sqrt((lost + gained) / n - change ** 2) / np.sqrt(n) / w['base_acc']

INK, MUTED, GRID, BLUE = '#191919', '#666666', '#e6e6e6', '#257de0'
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED})
fig, axes = plt.subplots(len(RECORDS), 2, figsize=(12, 3.4 * len(RECORDS) + 0.6), sharex=True, squeeze=False, layout='constrained')
fig.get_layout_engine().set(hspace=0.06, wspace=0.04)
for row, (scope, w) in zip(axes, RECORDS.items()):
    ratio, half = effect(w)
    heads = np.arange(len(ratio))
    clear = np.abs(ratio - 1) > half
    row[0].axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    row[0].errorbar(heads, ratio, yerr=half, fmt='none', ecolor=BLUE, elinewidth=1.5, zorder=2)
    row[0].scatter(heads[clear], ratio[clear], s=36, color=BLUE, edgecolor=BLUE, linewidth=1.5, zorder=3)
    row[0].scatter(heads[~clear], ratio[~clear], s=36, facecolor='white', edgecolor=BLUE, linewidth=1.5, zorder=3)
    row[0].set_title(f"{TITLES[scope]}\\nbase ACC {w['base_acc']:.1%}, {w['questions']:,} val questions"
                     + (' (SMOKE)' if w['smoke'] else ''), loc='left', fontsize=11, color=INK)
    row[0].set_ylabel('ACC ratio (masked / base)' + ('\\nscale differs per row' if len(RECORDS) > 1 else ''))
    row[1].bar(heads, w['weights'], width=0.62, color=BLUE)
    row[1].axhline(1 / len(heads), color=MUTED, lw=1, ls=(0, (4, 3)))
    row[1].set_title('Head weight from Eq. 3\\ndashed: equal weights', loc='left', fontsize=11, color=INK)
    row[1].set_ylabel('Weight')
    for ax in row:
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color(GRID)
        ax.tick_params(length=0, labelbottom=True)
        ax.set_xticks(heads)
for ax in axes[-1]:
    ax.set_xlabel('Attention head')
handles = [plt.Line2D([], [], ls='', marker='o', ms=7, mec=BLUE, mfc=c, mew=1.5) for c in (BLUE, 'white')]
fig.legend(handles, ['95% interval excludes 1', '95% interval includes 1'], loc='outside lower left', ncols=2, frameon=False)
(ROOT / 'figures').mkdir(exist_ok=True)
for suffix in ('png', 'pdf'):
    fig.savefig(ROOT / 'figures' / f'head_effect.{suffix}', dpi=200, facecolor='white')
display(fig)
plt.close(fig)
'''


def hawk_ablation():
    intro = f'''
    # HAWK (arXiv 2604.07812), notebook 1 of 2: effect of every attention head

    Branch `{BRANCH}`. Enable **Internet + T4 x2**. Needs the **all-split** projected cache (questions come from val).
    Details and sources: `docs/setup/hawk.md`.

    The full model answers `SAMPLES` closed-answer val questions, then again with the visual tokens hidden from one head at
    a time. Eq. 3 turns the ACC drops into 16 head weights. Neither the paper nor the official code says at which layer a
    head is masked, so two versions are measured: `layer0` (head i of layer 0 only) and `all` (head i of all 24
    layers). 1 + 16 + 16 = 33 runs.

    Output: `weights/layer0.json`, `weights/all.json` (input of notebook 2, `kaggle_internvl_hawk_benchmark.ipynb`) and
    `figures/head_effect.png` / `.pdf`.

    **Run order**: `SMOKE = True` first (few questions, separate OUTPUT; the weights are not meaningful and notebook 2
    refuses them on the full test split). Cell 5 prints a time estimate for the full run. Then `SMOKE = False`.

    **Splitting over several Kaggle versions**: attach the previous version's output and set `PREVIOUS_OUTPUT` to its
    `internvl_hawk_head_ablation_outputs/full` folder; finished runs are kept. Keep the same commit and Kaggle environment.
    '''
    codes = [header('internvl_hawk_head_ablation_outputs'), INPUTS.format(cache='all-split, 4072 frames') + '''
SMOKE = True              # True: SMOKE_ROWS questions per run, separate OUTPUT; False: full run
SMOKE_ROWS = 32
SCOPES = ['layer0', 'all']  # versions to measure in this Kaggle version (the base run is shared)
SAMPLES = 4000            # closed-answer val questions (user choice; the paper gives no number)
SEED = 2026
PREVIOUS_OUTPUT = ''      # earlier version's OUTPUT folder (contains run.json), attached as an input; '' = none
OUTPUT = OUTPUT_ROOT / ('smoke' if SMOKE else 'full')
''', '''
# 3. Val questions and the runs of this version.
import collections
from internvl_driving_pruners.runtime import completed_configs, prepare_hawk_weights
from internvl_benchmark.store import read_json, read_jsonl
ROOT, RUN = prepare_hawk_weights(OUTPUT, scopes=SCOPES, samples=SMOKE_ROWS if SMOKE else SAMPLES, split='val', seed=SEED,
                                 batch_size=BATCH_SIZE, previous_output=PREVIOUS_OUTPUT, **COMMON)
print(ROOT, RUN['fingerprint'])
print('question types:', dict(collections.Counter(r['acc_type'] for r in read_jsonl(ROOT / 'inputs.jsonl'))))
print('finished earlier:', len(completed_configs(ROOT)), 'runs | requested now:',
      len(read_json(ROOT / 'requested.json')['configs']))
''', '''
# 4. Run the full model and the ablations (one worker per GPU). Rerun to reconnect.
from internvl_driving_pruners.runtime import launch_benchmark
from internvl_driving_pruners.jobs import wait
if launch_benchmark(ROOT) is not None:
    wait(ROOT)
''', '''
# 5. Eq. 3 weights, one table per version, and the measured time.
import pandas as pd
from internvl_driving_pruners.hawk import build_weights
WEIGHTS = build_weights(ROOT, smoke=SMOKE)
for scope, w in WEIGHTS.items():
    print(f"{scope}: base ACC {w['base_acc']:.4f} | {w['questions']} questions | split-half correlation of the drops: "
          f"{w['split_half_correlation']}" + (' | FLAT: placeholder uniform weights' if w['flat'] else ''))
    display(pd.DataFrame(dict(head=range(len(w['weights'])), ACC=w['ablated_acc'], drop=w['drop'],
                              right_to_wrong=w['lost'], wrong_to_right=w['gained'], weight=w['weights'])))
gpu_seconds = max(w['seconds']['base'] + w['seconds']['ablations'] for w in WEIGHTS.values()) / (17 * w['questions'])
print(f'{gpu_seconds:.3f} GPU-seconds per question and run; {SAMPLES} questions x 33 runs on 2 GPUs = about '
      f'{gpu_seconds * SAMPLES * 33 / 2 / 3600:.1f} hours')
''', HAWK_FIGURE, '''
# 7. Files to download.
from IPython.display import FileLink
for path in sorted((ROOT / 'weights').glob('*.json')) + sorted((ROOT / 'figures').glob('head_effect.*')):
    display(FileLink(str(path)))
''']
    return notebook(intro, codes)


def hawk_benchmark():
    intro = f'''
    # HAWK (arXiv 2604.07812), notebook 2 of 2: DriveLM test benchmark

    Branch `{BRANCH}`. Enable **Internet + T4 x2**. Details and sources: `docs/setup/hawk.md`.
    Needs the head weights of notebook 1 (`kaggle_internvl_hawk_head_ablation.ipynb`): attach its output as an input.

    Layer-0 question-to-visual Q K^T without RoPE, L2-normalised per head (official code), summed with the head weights;
    global top-K over the 6 cameras, pruned before layer 0. Two weight versions x 153 / 76 tokens = 4 configs on the full
    test split (16,817 questions), greedy natural EOS (max 512), scored with `drivevqa_eval`.

    **Run order**: `LIMIT = 200` first (separate OUTPUT, not scored), then `LIMIT = None`.
    **Splitting over several Kaggle versions**: list fewer `SCOPES` / `TOTAL_TOKENS`, then attach this output to the next
    version and set `PREVIOUS_OUTPUT` to the folder that contains `run.json`. Finished configs are kept and reported.
    '''
    codes = [header('internvl_hawk_benchmark_outputs'), INPUTS.format(cache='test-only or all-split') + '''
# Folder with layer0.json and all.json from notebook 1.
WEIGHTS_INPUT = '/kaggle/input/<head-ablation-notebook>/internvl_hawk_head_ablation_outputs/full/weights'
SCOPES = ['layer0', 'all']   # head-weight versions to benchmark in this Kaggle version
TOTAL_TOKENS = [153, 76]     # kept visual tokens of 1536
LIMIT = 200                  # None = full test split
PREVIOUS_OUTPUT = ''         # earlier version's OUTPUT folder (contains run.json), attached as an input; '' = none
OUTPUT = OUTPUT_ROOT / ('full' if LIMIT is None else f'smoke{LIMIT}')
CONFIGS = [dict(method='hawk', scope=s, weights=str(Path(WEIGHTS_INPUT) / f'{s}.json'), total_tokens=t)
           for t in TOTAL_TOKENS for s in SCOPES]
missing = [c['weights'] for c in CONFIGS if not Path(c['weights']).is_file()]
if missing:
    raise ValueError(f'Head weights not found: {sorted(set(missing))}; set WEIGHTS_INPUT to the weights folder of notebook 1')
''', '''
# 3. Freeze the weights into the configs and resolve the test prompts.
from internvl_driving_pruners.runtime import completed_configs, prepare_benchmark
from internvl_benchmark.store import read_json
ROOT, RUN = prepare_benchmark(OUTPUT, configs=CONFIGS, batch_size=BATCH_SIZE, limit=LIMIT,
                              previous_output=PREVIOUS_OUTPUT, **COMMON)
print(ROOT, RUN['fingerprint'])
print('finished earlier:', completed_configs(ROOT))
for name in read_json(ROOT / 'requested.json')['configs']:
    print('run now:', name, [round(w, 3) for w in read_json(ROOT / 'configs' / name / 'config.json')['weights']])
''', '''
# 4. Launch one worker per GPU (configs are split round-robin) and wait. Rerun to reconnect.
from internvl_driving_pruners.runtime import launch_benchmark
from internvl_driving_pruners.jobs import wait
if launch_benchmark(ROOT) is not None:
    wait(ROOT)
''', '''
# 5. Score and summarise every config finished so far (full test split only).
import pandas as pd
from internvl_driving_pruners.reporting import score_benchmark
NAMES = completed_configs(ROOT)
display(pd.DataFrame(score_benchmark(ROOT, names=NAMES)).drop(columns=['params']))
''', '''
# 6. Result ZIP (predictions, metrics, summary; no model/cache).
from internvl_driving_pruners.reporting import bundle
from IPython.display import FileLink
display(FileLink(str(bundle(ROOT, NAMES))))
''']
    return notebook(intro, codes)


def prunesid_benchmark():
    intro = f'''
    # PruneSID-Dyn (ICLR 2026, arXiv 2603.09480): DriveLM test benchmark

    Branch `{BRANCH}`. Enable **Internet + T4 x2**. Details and sources: `docs/setup/prunesid.md`.
    Same token choice as the team's 8B branch (`origin/drivelmm-o1`): PCA groups over the 1536 projected tokens of the six
    cameras, redundant tokens dropped inside each group, a share per group, a budget per frame (more tokens for a more
    varied frame). The question is not used, so tokens are chosen once per frame, on the CPU, and removed before layer 0.

    Two configs, 153 and 76 visual tokens **on average over the test questions**, on the full test split (16,817
    questions), greedy natural EOS (max 512), scored with `drivevqa_eval`. No training, no head weights, no attention export.

    **Run order**: `LIMIT = 200` first (separate OUTPUT, not scored), then `LIMIT = None`. The budgets are always scaled on
    all test questions, so the mean over a smoke subset differs a little from 153 / 76.
    **Splitting over several Kaggle versions**: list one budget in `TOTAL_TOKENS`, then attach this output to the next
    version and set `PREVIOUS_OUTPUT` to the folder that contains `run.json`. Finished configs are kept and reported.
    '''
    codes = [header('internvl_prunesid_benchmark_outputs'), INPUTS.format(cache='test-only or all-split') + '''
TOTAL_TOKENS = [153, 76]     # mean kept visual tokens of 1536, over the test questions
SEED = 0                     # start of the randomised PCA, the same for every frame (as the 8B branch)
LIMIT = 200                  # None = full test split
PREVIOUS_OUTPUT = ''         # earlier version's OUTPUT folder (contains run.json), attached as an input; '' = none
OUTPUT = OUTPUT_ROOT / ('full' if LIMIT is None else f'smoke{LIMIT}')
CONFIGS = [dict(method='prunesid', total_tokens=t, seed=SEED) for t in TOTAL_TOKENS]
''', '''
# 3. Resolve the test prompts and choose the tokens of every frame (CPU).
from internvl_driving_pruners.runtime import completed_configs, prepare_benchmark
from internvl_benchmark.store import read_json
ROOT, RUN = prepare_benchmark(OUTPUT, configs=CONFIGS, batch_size=BATCH_SIZE, limit=LIMIT,
                              previous_output=PREVIOUS_OUTPUT, **COMMON)
print(ROOT, RUN['fingerprint'])
print('finished earlier:', completed_configs(ROOT))
for name in read_json(ROOT / 'requested.json')['configs']:
    print('run now:', name, json.dumps(read_json(ROOT / 'configs' / name / 'selection.json')['stats'], indent=1))
''', '''
# 4. Launch one worker per GPU (configs are split round-robin) and wait. Rerun to reconnect.
from internvl_driving_pruners.runtime import launch_benchmark
from internvl_driving_pruners.jobs import wait
if launch_benchmark(ROOT) is not None:
    wait(ROOT)
''', '''
# 5. Check that every row kept the tokens chosen for its frame, then score (full test split only).
import pandas as pd
from internvl_driving_pruners.prunesid import check
from internvl_driving_pruners.reporting import score_benchmark
NAMES = completed_configs(ROOT)
display(pd.DataFrame(check(ROOT, NAMES)))
display(pd.DataFrame(score_benchmark(ROOT, names=NAMES)).drop(columns=['params']))
''', '''
# 6. Result ZIP (predictions, chosen tokens, metrics, summary; no model/cache).
from internvl_driving_pruners.reporting import bundle
from IPython.display import FileLink
display(FileLink(str(bundle(ROOT, NAMES))))
''']
    return notebook(intro, codes)


NOTEBOOKS = {
    'kaggle_internvl_driving_pruners_benchmark.ipynb': benchmark,
    'kaggle_internvl_prune2drive_tpe.ipynb': tpe,
    'kaggle_internvl_map_train.ipynb': map_train,
    'kaggle_internvl_direct_pruning.ipynb': direct_pruning,
    'kaggle_internvl_hawk_head_ablation.ipynb': hawk_ablation,
    'kaggle_internvl_hawk_benchmark.ipynb': hawk_benchmark,
    'kaggle_internvl_prunesid_benchmark.ipynb': prunesid_benchmark,
}

if __name__ == '__main__':
    for name, build in NOTEBOOKS.items():
        path = ROOT / 'notebooks' / name
        path.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
        print(path)
