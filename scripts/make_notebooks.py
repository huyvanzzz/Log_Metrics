"""Writes notebooks/partA_kaggle_cache.ipynb and notebooks/partB_colab.ipynb (plain JSON, no nbformat needed)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, text):
    lines = text.strip('\n').splitlines(keepends=True)
    base = dict(cell_type=kind, metadata={}, source=lines)
    return dict(base, outputs=[], execution_count=None) if kind == 'code' else base


def notebook(cells):
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                           language_info=dict(name='python')), nbformat=4, nbformat_minor=5)


SETUP = '''
import os, subprocess, sys
REPO_URL = 'https://github.com/huyvanzzz/Log_Metrics.git'
BRANCH = 'drivelmm-o1'
CODE = '/content/drivelmm-o1' if os.path.exists('/content') else '/kaggle/working/drivelmm-o1'
if not os.path.exists(CODE):
    subprocess.run(['git', 'clone', '--depth', '1', '--branch', BRANCH, REPO_URL, CODE], check=True)
os.chdir(CODE); sys.path.insert(0, CODE)
# keep the runtime's own torch / torchvision / numpy; install everything else from the pinned file
frozen = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout.splitlines()
open('constraints.txt', 'w').write('\\n'.join(l for l in frozen if l.split('==')[0].lower() in ('torch', 'torchvision', 'numpy')))
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt', '-c', 'constraints.txt'], check=True)
check = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True).stdout
ours = ('transformers', 'tokenizers', 'peft', 'accelerate', 'huggingface-hub', 'torch', 'numpy', 'einops', 'sentencepiece', 'pycocoevalcap', 'kagglehub', 'safetensors')
mine = [l for l in check.splitlines() if any(l.startswith(n + ' ') or (' requires ' + n) in l for n in ours)]
print('\\n'.join(mine) or 'pip check: no conflict involving the packages this code uses')
assert not mine, 'dependency conflict in the packages this code uses: stop and fix before running'
'''

PART_A = [
    cell('markdown', '''
# Part A: everything before the LLM (Kaggle, T4)
InternViT + pixel shuffle + `mlp1` of **DriveLMM-o1** for the 539 test frames -> one fp16 cache `[539, 1536, 4096]` (about 6.8 GB).
Attach the DriveLM **val** images (`v1_1_val_nus_q_only` dataset) as input. Needs the `drivelmm-o1` branch pushed to the repo below.
Disk / RAM / VRAM peaks of each stage are written to `resources.json` next to the cache and printed at the end.'''),
    cell('code', SETUP),
    cell('code', '''
import glob
IMAGE_ROOT = '/kaggle/input'             # any folder above the images: they are found by relative path, else by unique file name
CKPT = '/kaggle/working/ckpt'            # shards 1 and 4 only (about 8.5 GB), deleted after the cache is built
OUT = '/kaggle/working/drivelmm_o1_cache'
LIMIT_FRAMES = 20                        # 20 = first check; set None for all 539 frames (use a NEW OUT folder when you change it)
'''),
    cell('code', '''
!python -m drivelmm_o1.cli download --checkpoint-dir {CKPT} --what vision --resources-dir {OUT}
'''),
    cell('code', '''
args = f'--limit-frames {LIMIT_FRAMES}' if LIMIT_FRAMES else ''
!python -m drivelmm_o1.cli cache --checkpoint-dir {CKPT} --image-root {IMAGE_ROOT} --out {OUT} {args}
'''),
    cell('code', '''
import json, numpy as np, pathlib
from drivelmm_o1.vision_cache.cache import FeatureStore
store = FeatureStore.open(OUT, verify=True)
stats = store.state['stats']
print('frames', len(store.manifest['frames']), 'shape', store.manifest['shape'], 'sha256', store.manifest['sha256'][:16])
print('fp32 fallbacks:', sum(s['fp32_fallback'] for s in stats.values()), '| max |feature|:', max(s['absmax'] for s in stats.values()))
!python -m drivelmm_o1.cli resources --dir {OUT}
'''),
    cell('code', '''
import shutil
shutil.rmtree(CKPT, ignore_errors=True)   # free ~8.5 GB before saving the notebook output
print(sorted(p.name for p in pathlib.Path(OUT).iterdir()))
# Save version -> publish /kaggle/working/drivelmm_o1_cache as a Kaggle dataset; Part B downloads it with kagglehub.
'''),
]

PART_B = [
    cell('markdown', '''
# Part B: LLM generation + per-layer attention (Colab L4 / A100 / G4 or an RTX 4090 box)
One pass produces the answer **and** the attention of all 32 layers (`attn_last.npy`, `attn_mean.npy`, `[rows, 32, 1536]`, fp32, never averaged across layers).
Two modes: **image** (6 x 448 tiles through the model's ViT, like MVPruner) and **cache** (Part A features, ViT not loaded).
Every stage logs disk / RAM / VRAM peaks into `<out>/resources.json`.'''),
    cell('code', SETUP),
    cell('code', '''
import shutil, subprocess
if shutil.which('java') is None:      # scoring (METEOR) needs Java
    subprocess.run('apt-get install -y -qq default-jre-headless', shell=True, check=True)
!python -m drivelmm_o1.cli preflight
'''),
    cell('code', '''
import torch
CKPT = '/content/ckpt'                                  # full checkpoint, 16.2 GB
OUT = '/content/runs'                                   # one sub folder per run
IMAGE_ROOT = '/content/images'                          # image mode: folder holding samples/CAM_*/ (DriveLM val images)
CACHE_DATASET = 'username/drivelmm-o1-cache'            # cache mode: the Kaggle dataset published by Part A
SMOKE_PER_TYPE = 15                                     # 15 x 10 question types = 150 samples; None = all 4634
BATCH = 1                                               # L4: 1. A100 / G4: run the calibration cell
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2**30, 'GiB')
'''),
    cell('code', '''
!python -m drivelmm_o1.cli download --checkpoint-dir {CKPT} --what full --resources-dir {OUT}/shared
'''),
    cell('markdown', '## 0. A100 / G4 only: pick the batch size (L4 stays at 1)'),
    cell('code', '''
!python -m drivelmm_o1.cli calibrate --checkpoint-dir {CKPT} --image-root {IMAGE_ROOT} --out {OUT}/calibration --smoke-per-type 15 --new-tokens 700
'''),
    cell('markdown', '## 1. Smoke run, image mode (look at the no-marker count here before the full run)'),
    cell('code', '''
sm = f'--smoke-per-type {SMOKE_PER_TYPE}' if SMOKE_PER_TYPE else ''
!python -m drivelmm_o1.cli generate --checkpoint-dir {CKPT} --image-root {IMAGE_ROOT} --out {OUT}/smoke_image --batch-size {BATCH} {sm}
!python -m drivelmm_o1.cli score  --run-dir {OUT}/smoke_image
!python -m drivelmm_o1.cli report --run-dir {OUT}/smoke_image
!python -m drivelmm_o1.cli resources --dir {OUT}/smoke_image
'''),
    cell('markdown', '## 2. Smoke run, cache mode, same samples, then compare with image mode'),
    cell('code', '''
import kagglehub
CACHE = kagglehub.dataset_download(CACHE_DATASET)
!python -m drivelmm_o1.cli generate --checkpoint-dir {CKPT} --cache-dir {CACHE} --out {OUT}/smoke_cache --batch-size {BATCH} {sm}
!python -m drivelmm_o1.cli score  --run-dir {OUT}/smoke_cache
!python -m drivelmm_o1.cli report --run-dir {OUT}/smoke_cache --compare-with {OUT}/smoke_image
'''),
    cell('markdown', '## 3. Full run (resumable: run the cell again after a disconnect)'),
    cell('code', '''
MODE = '--cache-dir ' + CACHE            # or: '--image-root ' + IMAGE_ROOT
!python -m drivelmm_o1.cli generate --checkpoint-dir {CKPT} {MODE} --out {OUT}/full --batch-size {BATCH}
!python -m drivelmm_o1.cli score --run-dir {OUT}/full
!python -m drivelmm_o1.cli resources --dir {OUT}/full
'''),
]

if __name__ == '__main__':
    (ROOT / 'notebooks').mkdir(exist_ok=True)
    for name, cells in (('partA_kaggle_cache', PART_A), ('partB_colab', PART_B)):
        (ROOT / 'notebooks' / f'{name}.ipynb').write_text(json.dumps(notebook(cells), indent=1, ensure_ascii=False), encoding='utf-8')
        print('wrote', name)
