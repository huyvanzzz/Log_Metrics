"""Build the two output-free Kaggle notebooks: the DriveMM test feature cache, and its parity check vs the official model."""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ('internvl_benchmark', 'drivemm_cache')
OFFICIAL_PIP = 'git+https://github.com/zhijian11/RoboTron-Drive@d384f4363f1a882c8e92e96eb60268c84f879eac'
NOTEBOOKS = {'cache': 'kaggle_drivemm_test_cache.ipynb', 'parity': 'kaggle_drivemm_cache_parity.ipynb'}


def setup(output_root, extra_install=''):
    header = f'''
        # 1. Push the `drivemm-7b` branch first. Kaggle's CUDA torch/torchvision and its numpy are kept.
        import os, sys, subprocess, json, tempfile, importlib.metadata
        from pathlib import Path
        SOURCE_REPOSITORY = 'https://github.com/huyvanzzz/Log_Metrics.git'
        SOURCE_BRANCH = 'drivemm-7b'
        SOURCE = Path('/kaggle/working/visualize-drivemm-source')
        OUTPUT_ROOT = Path('/kaggle/working/{output_root}')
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
                '--only-binary=tokenizers', '-r', str(SOURCE/'drivemm_cache/requirements.txt')], check=True)
            # EXTRA_INSTALL
        if any(importlib.metadata.version(n)!=v for n,v in CUDA_PACKAGES.items()):
            raise RuntimeError('torch/torchvision/numpy changed; restore the Kaggle runtime.')
        activate_source(SOURCE, packages=PACKAGES)
        import transformers, tokenizers
        if transformers.__version__ != '4.46.3' or tokenizers.__version__ != '0.20.3':
            raise RuntimeError('Restart the kernel after the dependency install, then rerun Cell 1.')
        print(SOURCE_IDENTITY)
    '''
    extra = ''.join('    ' + line + '\n' for line in textwrap.dedent(extra_install).strip('\n').splitlines())
    tail = textwrap.dedent(tail).replace('    # EXTRA_INSTALL\n', extra)
    return textwrap.dedent(header) + '\n' + helper + '\n' + tail


HF_TOKEN = '''
    # Optional Kaggle secret HF_TOKEN (never printed).
    if not os.environ.get('HF_TOKEN'):
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret('HF_TOKEN')
            if token: os.environ['HF_TOKEN'] = token
            del token
        except Exception:
            pass
'''

def _with_token(code):
    """A configuration cell followed by the optional HF token lookup, each dedented on its own."""
    return textwrap.dedent(code).lstrip('\n') + textwrap.dedent(HF_TOKEN)


CACHE_INTRO = """# DriveMM test feature cache (vision tower + projector, fp16)

Enable **Internet + GPU T4 x2** (one GPU also works). Push branch `drivemm-7b` before Cell 1.
Attach the **nuScenes test images** as a Kaggle input and set `IMAGE_INPUT` in Cell 2: images are read only from there
(found by path, else by unique file name); nothing is downloaded and a missing image stops the run.
Questions/frames come from the pinned `huyvanzzz/prepared_data` test.jsonl; weights from `DriveMM/DriveMM` at a pinned
commit (only `config.json`, the index and shard 4, ~2 GB, which hold the whole vision tower and projector).

The vision path is the official DriveMM code (vendored byte-for-byte): SigLIP so400m with its last layer deleted,
penultimate hidden state, mm_projector, fp16, one forward per frame of 6 images. Output: `features.npy`
`[189, 6, 729, 4096]` fp16 (~6.3 GiB), `index.json`, `manifest.json` (hashes, provenance, versions). The
`image_newline` token DriveMM appends to each camera is **not** included.

Interrupted? Rerun Cell 3 and Cell 4 (committed frames are kept), then Cell 5. Save the output folder as a Kaggle
Dataset to reuse the cache; run the parity notebook on it once.
"""

PARITY_INTRO = """# DriveMM cache parity vs the official model

Enable **Internet + a GPU** (T4 is fine). Attach the finished cache (from the cache notebook) and the same test images.
Cell 1 also installs the official DriveMM package (`llava`, RoboTron-Drive at a pinned commit, no dependencies).
Cell 3 builds the model with the official classes, up to (not including) the LLM: the official vision tower and
projector with the DriveMM checkpoint's own tensors, fp16 (~4 GB download; the Llama-3 LLM is replaced by a tiny
stub because `encode_images` never reaches it). One GPU is enough.
For 5 fixed frames it compares the official `process_images` with the vendored preprocessing, and the official
`model.encode_images` with the cached rows. Pass = bit-identical for every frame. Result: `parity_report.json`.
"""


def cache_notebook():
    codes = [setup('drivemm_test_cache'), _with_token('''
        # 2. Inputs. IMAGE_INPUT is required; the others may stay empty (pinned HF downloads).
        IMAGE_INPUT = ''        # Kaggle input folder containing the nuScenes test images (any layout)
        MODEL_INPUT = ''        # optional local folder with config.json, model.safetensors.index.json, shard 4
        PREPARED_INPUT = ''     # optional folder/file with the pinned test.jsonl
        COMMIT_FRAMES = 8       # frames per durable receipt
        OUTPUT = OUTPUT_ROOT
        print(dict(image_input=IMAGE_INPUT, model_input=MODEL_INPUT, output=str(OUTPUT)))
    '''), '''
        # 3. Prepare: check the model files, test frames and every image; create or reopen the run.
        from drivemm_cache.runtime import prepare
        RUN_CONFIG = prepare(OUTPUT, image_input=IMAGE_INPUT, model_input=MODEL_INPUT, prepared_input=PREPARED_INPUT,
                             commit_frames=COMMIT_FRAMES)
    ''', '''
        # 4. Launch one worker per GPU on the frames not yet committed.
        from drivemm_cache.runtime import launch
        print(launch(RUN_CONFIG))
    ''', '''
        # 5. Wait (rerun to reconnect), then finalize and validate the whole cache.
        from drivemm_cache.runtime import wait
        MANIFEST = wait(RUN_CONFIG)
    ''', '''
        # 6. Summary. Keep OUTPUT (features.npy, index.json, manifest.json, README.md) as a Kaggle Dataset.
        print(json.dumps({k: MANIFEST[k] for k in ('shape', 'dtype', 'max_abs', 'features_sha256', 'fingerprint', 'runtime')}, indent=1))
        for name in ('features.npy', 'index.json', 'manifest.json', 'README.md'):
            print(name, (OUTPUT/name).stat().st_size)
    ''']
    return _notebook(CACHE_INTRO, codes)


def parity_notebook():
    install = f'''
        # Official DriveMM package (llava) at the pinned commit, without its dependency pins (they would replace CUDA torch
        # and numpy). Only einops is needed to import its model classes; no accelerate/tokenizer is used.
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-c', str(constraints), 'einops'], check=True)
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', {OFFICIAL_PIP!r}], check=True)
    '''
    codes = [setup('drivemm_cache_parity', extra_install=install), _with_token('''
        # 2. Inputs.
        CACHE_INPUT = ''        # the finished cache folder (features.npy, index.json, manifest.json)
        IMAGE_INPUT = ''        # the same test images the cache was built from (hashes are checked)
        MODEL_INPUT = ''        # optional local folder with config.json, index and shard 4; empty = pinned HF download
        PREPARED_INPUT = ''
        FRAMES, SEED = 5, 42
        OUTPUT = OUTPUT_ROOT
    '''), '''
        # 3. Load the official model and compare. Pass = bit-identical pixels and features for every frame.
        from drivemm_cache.parity import compare
        REPORT = compare(CACHE_INPUT, IMAGE_INPUT, model_input=MODEL_INPUT, prepared_input=PREPARED_INPUT,
                         frames=FRAMES, seed=SEED, output=OUTPUT)
        if not REPORT['passed']:
            raise RuntimeError('Parity failed: see parity_report.json before using the cache.')
    ''']
    return _notebook(PARITY_INTRO, codes)


def _notebook(intro, codes):
    cells = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(keepends=True))]
    for code in codes:
        code = textwrap.dedent(code).lstrip('\n')
        ast.parse(code)
        cells.append(dict(cell_type='code', metadata={}, source=code.splitlines(keepends=True), execution_count=None,
                          outputs=[]))
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                           language_info=dict(name='python', version='3.11')), nbformat=4, nbformat_minor=5)


def make_notebooks():
    return {NOTEBOOKS['cache']: cache_notebook(), NOTEBOOKS['parity']: parity_notebook()}


if __name__ == '__main__':
    for name, notebook in make_notebooks().items():
        (ROOT / 'notebooks' / name).write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
