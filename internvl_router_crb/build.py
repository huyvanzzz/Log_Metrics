"""Generate the single Kaggle notebook. Run from any directory with Python 3."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB = HERE.parent/'notebooks'
TARGET = NB/'kaggle_layer17_crb.ipynb'

INTRO = """# Generation NLL · Layer 17 · Cross-modal Residual Boosting

Enable **Internet** and a GPU (preferably **2 × T4**). Attach three unpacked datasets.

1. Generation NLL from the four-router study with `router_nll.json`, `manifest.json` and `export.json`.
2. [All-splits projected cache](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector).
3. [Official prompt attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl) for Layer 17 token ranking at generation time.

The setup cell embeds the CRB package and downloads the pinned benchmark. Set Kaggle secret `HF_TOKEN` if needed.
Run all cells. Training uses the original **27,313 / 3,412 / 3,413** frame split, Soft BCE, 10 epochs,
best validation MSE and K = 8, 16, 32, 64, 128, 256, 512. No training attention export is required.

| ID | Router | Training |
|---|---|---|
| E0 | Question CLS → seven logits | Text baseline |
| E1 | Original self-attention over question and MP4 features | Joint |
| E2 | E0 logits + uniform visual mean residual | Both branches |
| E3 | E0 logits + uniform visual mean residual | Frozen E0 |

E2 and E3 start from the same best E0 and zero final residual layer. Each 16×16 camera grid is averaged
in 4×4 blocks before LN → projection → mean over 96 tokens. No visual embeddings in E2/E3.
Lambda is calibrated separately from predictions at target mean K = 64. Check actual mean K and reached.

**Resume** by attaching the previous unpacked `crb_layer17` output and setting RESUME_ROOT below.
Keep the same code and software. The ZIP excludes partial generation journals. Preserve the whole output
folder for interrupted runs. Official generation runs **2 × 16,817** examples and may span sessions.
"""

CONFIG = """import gc
import torch
import numpy as np
import pandas as pd
from IPython.display import display, FileLink, Image
from internvl_benchmark.store import read_json, digest
from internvl_router_crb import VARIANTS, RESIDUAL
from internvl_router_crb.runner import prepare_output, waves, bundle
from internvl_router_crb.report import plot, table

GENERATION_NLL = ''          # router_nll.json, auto-discover when blank
PROJECTED_CACHE_INPUT = ''   # cache directory
PROMPT_ATTENTION_INPUT = ''  # official attention export
BASE_INPUT = ''              # optional local base model
PREPARED_INPUT = ''          # optional official test.jsonl
RESUME_ROOT = ''             # previous unpacked crb_layer17 directory
BENCH_BATCH = 8

if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        pass
if not torch.cuda.is_available():
    raise RuntimeError('Enable GPU in Kaggle settings.')
TRAIN, TEST = WORK/'train', WORK/'official'
OFFICIAL = OUTPUT_ROOT/'official'
prepare_output(TRAIN, OUTPUT_ROOT, VARIANTS, RESUME_ROOT, 'crb')
TEST.mkdir(parents=True, exist_ok=True)
OFFICIAL.mkdir(exist_ok=True)
shutil.copyfile(TRAIN/'version.json', TEST/'version.json')
print('GPUs', torch.cuda.device_count(), 'Output', OUTPUT_ROOT)
"""

PREP = """from internvl_router_crb.data import prepare_train
from internvl_router_crb.reference import SPLIT
prepare_train(TRAIN, OUTPUT_ROOT, SPLIT, GENERATION_NLL, PROJECTED_CACHE_INPUT, BASE_INPUT)
"""

FIT = """# Complete E0 before starting either residual variant, including on a single GPU.
for variants in (('E0','E1'), RESIDUAL):
    for completed in waves('train', variants, TRAIN, OUTPUT_ROOT, SOURCE):
        print('Completed', completed)
summary = plot(OUTPUT_ROOT, VARIANTS)
display(pd.DataFrame(summary))
for name in ('curves','pareto'):
    display(Image(filename=str(OUTPUT_ROOT/(name+'.png'))))
"""

ANALYZE = """from internvl_router_crb.diagnostics import analyze
tables = analyze(TRAIN, OUTPUT_ROOT)
for key in ('interventions', 'coverage', 'shuffle_summary', 'correction'):
    display(tables[key])
for name in ('comparison','budgets','contributions','errors','residuals'):
    display(Image(filename=str(OUTPUT_ROOT/(name+'.png'))))
gc.collect()
torch.cuda.empty_cache()
display(FileLink(str(bundle(OUTPUT_ROOT, 'test'))))
"""

PREP_TEST = """from internvl_router_crb.data import prepare_test
from internvl_benchmark.scoring import metric_preflight
if shutil.which('java') is None:
    subprocess.run(['apt-get', 'update', '-qq'], check=True)
    subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
metric_preflight()
reader = prepare_test(TEST, OUTPUT_ROOT, PROJECTED_CACHE_INPUT, PROMPT_ATTENTION_INPUT,
                      BASE_INPUT, PREPARED_INPUT, str(TRAIN/'merged'))
"""

ROUTE = """from internvl_router_crb.training import route
from internvl_router_crb.benchmark import plan
for name in RESIDUAL:
    classes = route(TEST, OUTPUT_ROOT, OFFICIAL, name)
    plan(TEST, OFFICIAL, reader, name, classes, BENCH_BATCH, digest(OUTPUT_ROOT/name/'checkpoints/best.pt'))
gc.collect()
torch.cuda.empty_cache()
"""

GENERATE = """from internvl_router_crb.benchmark import score
scores = []
for completed in waves('test', RESIDUAL, TEST, OFFICIAL, SOURCE):
    for name in completed:
        scores.append(score(TEST, OFFICIAL, name))
    table(OUTPUT_ROOT/'official_comparison.csv', scores)
    display(pd.DataFrame(scores))
    display(FileLink(str(bundle(OUTPUT_ROOT, 'test'))))
"""


def build():
    files = {p.name:p.read_text(encoding='utf8') for p in sorted(HERE.glob('*.py'))
             if p.name != 'build.py' and not p.name.startswith('test_')}
    for name, source in files.items():
        compile(source, name, 'exec')
    version = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:12]
    nb = json.loads((NB/'kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    setup = ''.join(nb['cells'][1]['source'])
    setup = setup.replace('/kaggle/working/routers_layer17', '/kaggle/working/crb_layer17')
    setup = setup.replace('/kaggle/tmp/router-layer17-', f'/kaggle/tmp/crb-{version}-')
    setup += f"""
WORK = Path('/kaggle/tmp/crb_data_{version}')
package = SOURCE/'internvl_router_crb'
package.mkdir(exist_ok=True)
for filename, content in {files!r}.items():
    (package/filename).write_text(content, encoding='utf8')
activate_source(SOURCE, packages=('internvl_router_crb',))
"""
    content = [INTRO, setup, CONFIG, '## 1 · Prepare the original frame split and MP4 features', PREP,
               '## 2 · Train E0–E3 and compare validation and internal test curves\n\nThe 40-point λ sweep includes fixed K and oracle references. Large markers target mean K ≈ 64. FLOPs include router matmuls and LLM prefill.', FIT,
               """## 3 · Internal test interventions

G_comp = BCE(E0) − BCE(full). G_branch = BCE(disabled) − BCE(full). S_visual = BCE(shuffled) − BCE(full).
Shuffle all cameras together across frames or across recording logs within identical questions or templates.
Templates replace angle-bracket object references with a placeholder. Five seeds use the same matched rows.
See shuffle_runs.csv for paired E0, full and shuffled metrics per seed. Zero coverage means no valid matches.
For E2 the prior is its updated text branch. For E3 the disabled prediction must reproduce E0.
Positive correlation indicates alignment. Check ΔMAE and error reduction rate for overshoot.""", ANALYZE,
               """## 4 · Official DriveLM generation · E2 and E3 only

Use Layer 17 attention to rank the original 1,536 tokens after the router chooses K.
Official scores use generated answers. Degradation metrics above use the labeled internal test only.
Progress is written to official/E2.log and official/E3.log.""", PREP_TEST, ROUTE, GENERATE]
    nb['cells'] = []
    for i, source in enumerate(content):
        markdown = source.startswith('# ') and i == 0 or source.startswith('## ')
        cell = dict(id=f'crb-{i}', metadata={}, cell_type='markdown' if markdown else 'code',
                    source=(source.strip()+'\n').splitlines(keepends=True))
        if not markdown:
            compile(source, cell['id'], 'exec')
            cell.update(outputs=[], execution_count=None)
        nb['cells'].append(cell)
    TARGET.write_text(json.dumps(nb, indent=1, ensure_ascii=False)+'\n', encoding='utf8')


if __name__ == '__main__':
    build()
