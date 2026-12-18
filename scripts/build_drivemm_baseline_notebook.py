"""Build the output-free Colab notebook: DriveMM-7B baseline (no pruning) from the cached features, with resource peaks."""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ('internvl_benchmark', 'drivemm_cache', 'drivemm_baseline')
OFFICIAL_PIP = 'git+https://github.com/zhijian11/RoboTron-Drive@d384f4363f1a882c8e92e96eb60268c84f879eac'
NOTEBOOK = 'colab_drivemm_baseline.ipynb'

INTRO = """# DriveMM-7B baseline (no pruning) on Colab: scores + peak VRAM / RAM / disk

Choose a GPU runtime (L4, A100 or G4), push branch `drivemm-7b`, then run the cells in order.

- **Input:** the DriveMM feature cache built on Kaggle (`CACHE_DATASET = 'owner/dataset/versions/N'`, public) and the pinned
  `huyvanzzz/prepared_data` test questions (16,817). Images are not needed: the cache holds the vision tower + projector output.
- **Model:** `DriveMM/DriveMM` at a pinned commit, official `llava` code, fp16, `sdpa`, SigLIP tower not loaded.
- **Prompt and decoding:** the MVPruner / Prune2Drive inference prompt, greedy, `max_new_tokens=1024`.
- **Batch size:** measured once on the worst case (longest prompts, longest reference answer) for 1, 2, 4, ... until the first
  out-of-memory; the fastest size that fits is used. Set `BATCH_SIZE` to override. Batch 1 is always measured: that row is the
  number to compare with a 24 GB GPU (RTX 4090).
- **Persistent state:** `DRIVE_RUN` on Drive (receipts, calibration, resources, predictions, metrics). Reuse the same folder to resume.
  Downloads go to Colab's local disk (`/content`).
- **Outputs:** `metrics.json` (BLEU-1..4, METEOR, ROUGE-L, CIDEr), `predictions.jsonl`, `calibration.json`, `resources.json`.
"""


def setup():
    header = '''
        # 1. Push the `drivemm-7b` branch first. Colab's CUDA torch/torchvision and its numpy are kept.
        import os, sys, subprocess, json, tempfile, importlib.metadata
        from pathlib import Path
        SOURCE_REPOSITORY = 'https://github.com/huyvanzzz/Log_Metrics.git'
        SOURCE_BRANCH = 'drivemm-7b'
        SOURCE = Path('/content/visualize-drivemm-source')
        OUTPUT_ROOT = Path('/content/drivemm_baseline')
        os.environ['USE_TF'] = '0'
        os.environ['USE_FLAX'] = '0'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    '''
    helper = (ROOT / 'scripts/kaggle_source_setup.py').read_text(encoding='utf-8')
    tail = f'''
        ensure_no_workers([OUTPUT_ROOT])
        PACKAGES = {PACKAGES!r}
        SOURCE_IDENTITY = sync_source(SOURCE_REPOSITORY, SOURCE_BRANCH, SOURCE, packages=PACKAGES)
        CUDA_PACKAGES = {{n: importlib.metadata.version(n) for n in ('torch', 'torchvision', 'numpy')}}
        with tempfile.TemporaryDirectory() as directory:
            constraints = Path(directory)/'cuda-constraints.txt'
            constraints.write_text(''.join(n+'=='+v+'\\n' for n,v in CUDA_PACKAGES.items()))
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-c', str(constraints),
                '--only-binary=tokenizers', '-r', str(SOURCE/'drivemm_baseline/requirements.txt')], check=True)
            # Official DriveMM package (llava), without its dependency pins (they would replace torch and numpy).
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', {OFFICIAL_PIP!r}], check=True)
        if any(importlib.metadata.version(n)!=v for n,v in CUDA_PACKAGES.items()):
            raise RuntimeError('torch/torchvision/numpy changed; restore the Colab runtime.')
        activate_source(SOURCE, packages=PACKAGES)
        import transformers, tokenizers
        if transformers.__version__ != '4.46.3' or tokenizers.__version__ != '0.20.3':
            raise RuntimeError('Restart the runtime after the dependency install, then rerun Cell 1.')
        print(SOURCE_IDENTITY)
    '''
    return textwrap.dedent(header) + '\n' + helper + '\n' + textwrap.dedent(tail)


CONFIG = '''
    # 2. Inputs. DRIVE_RUN holds receipts, calibration, resources and results: reuse the same folder to resume.
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_RUN = Path('/content/drive/MyDrive/drivemm_baseline_run')
    CACHE_DATASET = ''      # pinned Kaggle Dataset version holding the DriveMM cache: owner/dataset/versions/N
    BATCH_SIZE = None       # None = measured on this GPU; or a positive integer
    PREPARED_INPUT = ''     # optional folder/file with the pinned test.jsonl (empty = download the pinned revision)
    OUTPUT = OUTPUT_ROOT    # local disk: downloads, status, logs
'''

HF_TOKEN = '''
    # Optional Colab secret HF_TOKEN (never printed).
    if not os.environ.get('HF_TOKEN'):
        try:
            from google.colab import userdata
            token = userdata.get('HF_TOKEN')
            if token: os.environ['HF_TOKEN'] = token
            del token
        except Exception:
            pass
'''

CELLS = ['''
    # 3. Download the cache (6.3 GiB) to local disk and keep the peak RAM/disk of this step.
    from drivemm_baseline import runtime
    CACHE_DIR = runtime.fetch_cache(OUTPUT, DRIVE_RUN, CACHE_DATASET)
    print(CACHE_DIR)
''', '''
    # 4. Download the pinned DriveMM checkpoint (~16 GiB; no SigLIP tower from Google) and check every file.
    MODEL_DIR = runtime.fetch_model(OUTPUT, DRIVE_RUN)
    print(MODEL_DIR)
''', '''
    # 5. Validate the cache, tokenize the 16,817 prompts (kept on Drive) and create or reopen the run.
    RUN_CONFIG = runtime.prepare(OUTPUT, DRIVE_RUN, cache_dir=CACHE_DIR, model_dir=MODEL_DIR,
                                 prepared_input=PREPARED_INPUT, batch_size=BATCH_SIZE)
''', '''
    # 6. Start the GPU worker: it loads the model, measures the batch size once, then answers every pending question.
    print(runtime.launch(RUN_CONFIG))
''', '''
    # 7. Progress and the calibration table. Rerun this cell to reconnect; the worker keeps running.
    print(runtime.wait(RUN_CONFIG))
''', '''
    # 8. Score with the repository's scorer (needs Java).
    import shutil
    if shutil.which('java') is None:
        subprocess.run(['apt-get', 'update', '-qq'], check=True)
        subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
    METRICS = runtime.score(RUN_CONFIG)
    print(METRICS['generation'])
''', '''
    # 9. Peak VRAM / RAM / disk per stage (also in DRIVE_RUN/resources.json).
    RESOURCES = runtime.report(RUN_CONFIG)
''']


def make_notebook():
    config = textwrap.dedent(CONFIG).lstrip('\n') + textwrap.dedent(HF_TOKEN)
    codes = [setup(), config] + [textwrap.dedent(c).lstrip('\n') for c in CELLS]
    cells = [dict(cell_type='markdown', metadata={}, source=INTRO.splitlines(keepends=True))]
    for code in codes:
        ast.parse(code)
        cells.append(dict(cell_type='code', metadata={}, source=code.splitlines(keepends=True), execution_count=None, outputs=[]))
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                           language_info=dict(name='python', version='3.12'),
                                           accelerator='GPU'), nbformat=4, nbformat_minor=5)


if __name__ == '__main__':
    (ROOT / 'notebooks' / NOTEBOOK).write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
