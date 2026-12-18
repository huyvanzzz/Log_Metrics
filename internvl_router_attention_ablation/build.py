"""Build two self-contained Kaggle notebooks from the pinned four-router setup."""
from pathlib import Path
import hashlib
import json
import textwrap

HERE = Path(__file__).resolve().parent
NB = HERE.parent/'notebooks'
PACKAGE = HERE.name
COMMON = """
Enable Internet and preferably **T4 ×2**. The notebook embeds the ablation package and fetches
the same pinned InternVL revision as the four-router experiment. No local checkout is needed.
Choose a subset in VARIANTS to split sessions. Preserve Kaggle output to resume in another session.
Mount your own saved output, set RESUME_ROOT to the previous unpacked output folder and keep the same versions.
"""

TRAIN = """
# Generation NLL · Layer 17 · Five router ablations

Attach three unpacked datasets.
- [Train attention](https://www.kaggle.com/datasets/cinminhcit/internvl-router-attention-34000) with attention.npy, metadata, samples and manifest.
- Generation NLL with router_nll.json, manifest.json and export.json.
- [All-splits cache](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector).

E0 text · E0.2 original text + vision · E1 attention statistics · E2 text + statistics · E3 text + vision + statistics.
All runs use the original frame split (27,313 / 3,412 / 3,413), seven sigmoid outputs, Soft BCE,
10 epochs, and the best validation MSE. Statistics are standardized on training rows only.
The Pareto plot uses the original 40 λ values and the same fixed-K and oracle curves.
Large markers show the operating point targeting 64 tokens. FLOPs count router matmuls and LLM prefill,
excluding feature extraction and the cost of producing teacher attention.
Upload **attention_train.zip** from the last completed wave to the test notebook.
"""

TEST = """
# Layer-17 ablation · Official DriveLM generation

Attach **attention_train.zip** from training (or its unpacked folder),
the [projected cache](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector)
and [official attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl).
The same layer-17 ranking applies to all five configurations. E0 and E0.2 do not see attention
when allocating K. Each model calibrates λ on its unlabeled predictions at mean K ≈ 64.
The default runs 5 × 16,817 generations. For interrupted tests mount the previous **attention_test**
output directory including its batch journals. The compact ZIP contains final results, not partial batches.
"""

CONFIG = """
import os, shutil, sys, zipfile
import numpy as np
import pandas as pd
from IPython.display import display, FileLink, Image
from internvl_router_attention_ablation.runner import prepare_output, waves, bundle
from internvl_benchmark.store import read_json, digest

VARIANTS = ('E0', 'E0.2', 'E1', 'E2', 'E3')
PROJECTED_CACHE_INPUT = ''
BASE_INPUT = ''
RESUME_ROOT = ''
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret('HF_TOKEN')
        if token:
            os.environ['HF_TOKEN'] = token
    except Exception:
        pass
"""

TRAIN_CONFIG = """
GENERATION_NLL = ''  # path to router_nll.json
TRAIN_ATTENTION = '' # path to layer-17 attention.npy
"""

TEST_CONFIG = """
TRAINED_INPUT = ''   # attention_train folder or attention_train.zip
PROMPT_ATTENTION_INPUT = ''  # official prompt export directory
PREPARED_INPUT = ''
BENCH_BATCH = 8
"""

TRAIN_DATA = """
from internvl_router_attention_ablation.data import prepare_train
from internvl_router_attention_ablation.reference import SPLIT
prepare_train(WORK, OUTPUT_ROOT, SPLIT, GENERATION_NLL, TRAIN_ATTENTION, PROJECTED_CACHE_INPUT, BASE_INPUT)
"""

TRAIN_RUN = """
from internvl_router_attention_ablation.report import plot
for completed in waves('train', VARIANTS, WORK, OUTPUT_ROOT, SOURCE):
    ready = [v for v in VARIANTS if (OUTPUT_ROOT/v/'offline.json').exists()]
    summary = plot(OUTPUT_ROOT, ready)
    display(pd.DataFrame(summary))
    display(FileLink(str(bundle(OUTPUT_ROOT, 'train'))))
"""

TEST_DATA = """
from internvl_router_attention_ablation.data import prepare_test
from internvl_benchmark.scoring import metric_preflight
if shutil.which('java') is None:
    subprocess.run(['apt-get', 'update', '-qq'], check=True)
    subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
metric_preflight()
if TRAINED_INPUT:
    trained = Path(TRAINED_INPUT)
else:
    options = [p.parent for p in Path('/kaggle/input').rglob('scaler.json') if (p.parent/'version.json').exists()]
    options = options or list(Path('/kaggle/input').rglob('attention_train.zip'))
    if len(options) != 1:
        raise ValueError('Set TRAINED_INPUT to the saved attention_train folder or ZIP')
    trained = options[0]
if trained.is_file():
    with zipfile.ZipFile(trained) as archive:
        trained = WORK/'uploaded'
        for rel in ['scaler.json','version.json'] + [v+'/'+f for v in VARIANTS for f in ('model.json','checkpoints/best.pt')]:
            path = trained/rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read('attention_train/'+rel))
version = read_json(trained/'version.json')
if version['mode'] != 'train' or version['ablation'] != read_json(WORK/'version.json')['ablation']:
    raise ValueError('Choose the corresponding ablation training output')
for v in VARIANTS:
    if not (trained/v/'checkpoints/best.pt').is_file():
        raise FileNotFoundError(f'Missing {v} checkpoint. Use the final training bundle or select available variants.')
reader = prepare_test(WORK, trained, PROJECTED_CACHE_INPUT, PROMPT_ATTENTION_INPUT, BASE_INPUT, PREPARED_INPUT)
"""

TEST_ROUTE = """
import torch, gc
from internvl_router_attention_ablation.training import route
from internvl_router_attention_ablation.benchmark import plan
for v in VARIANTS:
    classes = route(WORK, trained, OUTPUT_ROOT, v)
    plan(WORK, OUTPUT_ROOT, reader, v, classes, BENCH_BATCH, digest(trained/v/'checkpoints/best.pt'))
gc.collect()
torch.cuda.empty_cache()
"""

TEST_RUN = """
from internvl_router_attention_ablation.benchmark import score
from internvl_router_attention_ablation.report import table
for completed in waves('test', VARIANTS, WORK, OUTPUT_ROOT, SOURCE):
    for v in completed:
        score(WORK, OUTPUT_ROOT, v)
    scores = [read_json(OUTPUT_ROOT/v/'scores.json') for v in VARIANTS if (OUTPUT_ROOT/v/'scores.json').exists()]
    table(OUTPUT_ROOT/'official_comparison.csv', scores)
    display(pd.DataFrame(scores))
    display(FileLink(str(bundle(OUTPUT_ROOT, 'test'))))
"""


def build(mode):
    files = {f.name:f.read_text(encoding='utf8') for f in sorted(HERE.glob('*.py'))
             if f.name != 'build.py' and not f.name.startswith('test_')}
    for name, code in files.items():
        compile(code,name,'exec')
    version = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:12]
    nb = json.loads((NB/'kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf8'))
    setup = ''.join(nb['cells'][1]['source'])
    setup = setup.replace('/kaggle/working/routers_layer17', f'/kaggle/working/attention_{mode}')
    setup = setup.replace('/kaggle/tmp/router-layer17-', f'/kaggle/tmp/ablation-{version}-')
    setup += f"""
WORK = Path('/kaggle/tmp/attention_{mode}_{version}')
package = SOURCE/'{PACKAGE}'
package.mkdir(exist_ok=True)
for filename, content in {files!r}.items():
    (package/filename).write_text(content, encoding='utf8')
activate_source(SOURCE, packages=('{PACKAGE}',))
"""
    train = mode == 'train'
    config = CONFIG + (TRAIN_CONFIG if train else TEST_CONFIG)
    prep = f"prepare_output(WORK, OUTPUT_ROOT, VARIANTS, RESUME_ROOT, '{mode}')\n"
    cells = [(TRAIN if train else TEST)+COMMON, setup, config]
    if train:
        cells += [prep+TRAIN_DATA, TRAIN_RUN, "for plot_name in ('curves','pareto'):\n    display(Image(str(OUTPUT_ROOT/(plot_name+'.png'))))"]
    else:
        cells += [prep+TEST_DATA, TEST_ROUTE, TEST_RUN]
    nb['cells'] = []
    for i, content in enumerate(cells):
        code = textwrap.dedent(content).strip()+'\n'
        cell = dict(id=f'attention-{mode}-{i}', metadata={}, cell_type='code' if i else 'markdown',
                    source=code.splitlines(keepends=True))
        if i:
            compile(code,cell['id'],'exec')
            cell.update(outputs=[],execution_count=None)
        nb['cells'].append(cell)
    path = NB/f'kaggle_layer17_attention_ablation_{mode}.ipynb'
    path.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf8')


if __name__ == '__main__':
    for mode in ('train','test'):
        build(mode)
