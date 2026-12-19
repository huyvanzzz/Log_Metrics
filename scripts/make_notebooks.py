"""Writes notebooks/partA_kaggle_cache.ipynb (plain JSON, no nbformat needed). Part B has no notebook: scripts/colab_partB.sh drives Colab from the local machine."""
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

if __name__ == '__main__':
    (ROOT / 'notebooks').mkdir(exist_ok=True)
    for name, cells in (('partA_kaggle_cache', PART_A),):
        (ROOT / 'notebooks' / f'{name}.ipynb').write_text(json.dumps(notebook(cells), indent=1, ensure_ascii=False), encoding='utf-8')
        print('wrote', name)
