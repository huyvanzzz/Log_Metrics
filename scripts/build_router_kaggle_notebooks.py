"""Generate portable notebooks, embedding the branch-local Router implementation."""

import ast
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[1]

SETUP = r"""
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO = 'https://github.com/huyvanzzz/Log_Metrics.git'
SOURCE_REVISION = '21b0740edef0247b8725f5209791ebaddb87bdee'
SOURCE = Path('/tmp/router-internvl-source') / SOURCE_REVISION
SCRATCH = Path('/tmp/router-internvl-runtime')
SCRATCH.mkdir(parents=True, exist_ok=True)
os.environ.update(USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false')
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret('HF_TOKEN')
        if token:
            os.environ['HF_TOKEN'] = token
        del token
    except Exception:
        pass  # Defaults are public.

if not (SOURCE / '.git').exists():
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'clone', '--branch', 'internvl2-5-2b-benchmark',
                    '--single-branch', REPO, str(SOURCE)], check=True)
    subprocess.run(['git', '-C', str(SOURCE), 'checkout', '--detach', SOURCE_REVISION], check=True)
head = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
if head != SOURCE_REVISION:
    raise RuntimeError('Pinned InternVL dependency checkout differs')

cuda_versions = {name: importlib.metadata.version(name) for name in ('torch', 'torchvision')}
with tempfile.TemporaryDirectory() as directory:
    constraints = Path(directory) / 'constraints.txt'
    constraints.write_text(''.join(f'{name}=={version}\n' for name, version in cuda_versions.items()))
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-c', str(constraints),
                    '--only-binary=tokenizers', '-r', str(SOURCE/'internvl_analysis/requirements.txt')], check=True)
sys.path.insert(0, str(SOURCE))
import torch, transformers, tokenizers
if transformers.__version__ != '4.46.3' or tokenizers.__version__ != '0.20.4':
    raise RuntimeError('Restart kernel after dependency changes and Run All')
if not torch.cuda.is_available():
    raise RuntimeError('Enable a Kaggle GPU accelerator and Internet')
print('GPU:', torch.cuda.get_device_name(0), '| InternVL dependency:', head)
"""

COMMON = """
# HF: minhdang0901/drivelm-nuscenes-v1-0 / multi_frame/data-input-data-generation-router.json
SUBSET_INPUT = ''  # optional absolute local Kaggle input instead of Hugging Face
SUBSET_REVISION = 'main'  # preferably the Hugging Face commit containing the uploaded JSON
PROJECTED_CACHE_INPUT = ''  # blank searches attached Kaggle inputs
BASE_INPUT = ''  # blank uses pinned OpenGVLab base
GPU_COUNT = 'auto'  # auto uses up to 2 GPUs; set 2 to require T4 x2, or 1 for one GPU
"""

TARGET_PREPARE = """
rows, frames, subset_id = read_subset(SUBSET_INPUT, SUBSET_REVISION)
base, base_id = get_base(BASE_INPUT)
devices = gpu_devices(GPU_COUNT)
receipt = find_cache(PROJECTED_CACHE_INPUT, frames, base_id, local=OUTPUT / 'projected_cache')
if receipt is None:
    print('No compatible cache attached; projecting only subset keyframes.')
    receipt = build_cache(OUTPUT / 'projected_cache', frames, base, base_id, IMAGE_INPUT,
                          SCRATCH / 'requested_images', devices=devices)
print(f'{len(rows):,} QA; {len(frames):,} frames; cache fingerprint {cache_id(receipt)}')
"""

TARGET_MEASURE = """
merged, model_id = prepare_llm(base, SCRATCH)
policy = dict(subset_id=subset_id, cache_id=cache_id(receipt), model=model_id,
              dependency_revision=SOURCE_REVISION)
targets = run_parallel('target', rows, receipt, base, merged, OUTPUT, policy, devices,
                       options=dict(batch_size=TARGET_BATCH))
print('Target complete:', OUTPUT / TARGET_DIRECTORY, targets.shape, targets.dtype)
print('Attach the target directory and exactly the same projected cache to Notebook 2.')
"""

NLL_PREPARE = """
rows, frames, subset_id, source = read_subset(SUBSET_INPUT, SUBSET_REVISION, include_source=True)
target_dir, target_manifest = find_target(TARGET_INPUT, len(rows), subset_id)
base, base_id = get_base(BASE_INPUT)
devices = gpu_devices(GPU_COUNT)
receipt = find_cache(PROJECTED_CACHE_INPUT, frames, base_id,
                     required_id=target_manifest['policy']['cache_id'])
if receipt is None:
    raise FileNotFoundError('Attach the exact projected cache used by Notebook 1.')
print(f'{len(rows):,} QA; target {target_dir}; cache {receipt["path"]}')
"""

NLL_MEASURE = """
merged, model_id = prepare_llm(base, SCRATCH)
policy = dict(subset_id=subset_id, cache_id=cache_id(receipt), model=model_id,
              dependency_revision=SOURCE_REVISION)
targets = open_target(target_dir, rows, policy)
del targets
nll_path = run_parallel('nll', rows, receipt, base, merged, OUTPUT,
                        dict(policy, targets_sha256=target_manifest['targets_sha256'],
                             target_schema=target_manifest['policy']['schema'],
                             target_layers=target_manifest['policy']['layers']), devices,
                        options=dict(chunk_rows=CHUNK_ROWS, batch_sizes=BATCH_SIZES), target_dir=target_dir)
train_nll_path = export_train_nll(nll_path, rows, source)
print('Train-format Router NLL:', train_nll_path)
print('Raw Router scores:', nll_path)
"""


def notebook(title, instructions, config, prepare, measure, implementation):
    sources = [("markdown", f"# {title}\n\n{instructions}"), ("code", SETUP),
               ("code", config), ("code", implementation), ("code", prepare), ("code", measure)]
    cells = []
    for index, (kind, source) in enumerate(sources):
        source = dedent(source).strip() + "\n"
        cell = dict(cell_type=kind, id=f"router-{index}", metadata={}, source=source.splitlines(keepends=True))
        if kind == "code":
            ast.parse(source)
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return dict(cells=cells, nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                              language_info=dict(name="python")))


def main():
    from hashlib import sha256
    source = (ROOT / "drivelm_analysis/router_kaggle.py").read_text(encoding="utf-8")
    source_id = sha256(source.encode()).hexdigest()[:16]
    implementation = f"""
        WORKER_CODE = SCRATCH / 'worker-{source_id}'
        WORKER_CODE.mkdir(parents=True, exist_ok=True)
        WORKER_MODULE = WORKER_CODE / 'router_kaggle.py'
        WORKER_MODULE.write_text({source!r}, encoding='utf-8')
        if 'router_kaggle' in sys.modules and Path(sys.modules['router_kaggle'].__file__) != WORKER_MODULE:
            raise RuntimeError('Restart the kernel to load the changed embedded worker implementation')
        sys.path.insert(0, str(WORKER_CODE))
        from router_kaggle import (TARGET_DIRECTORY, read_subset, get_base, gpu_devices, find_cache, build_cache, cache_id,
                                   prepare_llm, run_parallel, find_target, open_target, export_train_nll)
    """
    target_config = COMMON + """
OUTPUT = Path('/kaggle/working/router_target_alpha07_layer17')
IMAGE_INPUT = ''  # optional local image root; otherwise download pinned DriveLM images
TARGET_BATCH = 8  # per GPU
"""
    nll_config = COMMON + """
OUTPUT = Path('/kaggle/working/router_nll_alpha07_layer17')
TARGET_INPUT = ''  # blank finds the layer 17 target directory in attached inputs
CHUNK_ROWS = 128
BATCH_SIZES = dict(nll_ref=4, nll_8=16, nll_16=16, nll_32=16, nll_64=12,
                   nll_128=8, nll_256=8, nll_512=6)
"""
    notebooks = {
        "kaggle_router_alpha07_cache_target.ipynb": notebook(
            "Router α = 0.7 · Visual cache and last-prompt layer 17",
            "Enable **Internet and GPU T4 ×2**. Auto uses both devices when available. Upload the native subset JSON to the Hugging Face path in "
            "configuration, or attach the file and set SUBSET_INPUT. You can reuse a compatible projected cache. "
            "The notebook verifies index coverage, shape and checksums. "
            "If you cannot attach a compatible cache, leave PROJECTED_CACHE_INPUT empty; the notebook downloads "
            "the pinned source images and projects the required subset keyframes.\n\n"
            "The target uses the final valid native prompt token and averages the attention heads in layer index 17.\n\n"
            "Persist target_last_layer17/ (targets.npy, samples.jsonl and manifest.json) and attach "
            "it to Notebook 2. Attach the same all-splits cache to both notebooks. If fallback projection ran, "
            "also persist projected_cache/ (projected.npy, index.json and manifest.json) as a Kaggle input. "
            "The notebook does not publish data. A partial run can resume from a surviving output directory.",
            target_config, TARGET_PREPARE, TARGET_MEASURE, implementation),
        "kaggle_router_alpha07_nll.ipynb": notebook(
            "Router α = 0.7 · Teacher-forced NLL with layer 17 targets",
            "Enable **Internet and GPU T4 ×2**. Auto uses both devices when available. Attach Notebook 1's layer 17 target, the exact projected cache used by "
            "Notebook 1, and use the same subset JSON/revision. This notebook verifies input identity, "
            "runs an NLL parity probe, then writes router_nll.json in train format. The first object contains the original QA fields "
            "and all eight NLL scores. The second contains the six original camera paths. "
            "The raw router_nll.jsonl also keeps the sample IDs and NLL scores. "
            "Each feature chunk is held in RAM across the eight settings. Resume uses committed chunks "
            "in the same output directory and with the same configuration.",
            nll_config, NLL_PREPARE, NLL_MEASURE, implementation),
    }
    for name, data in notebooks.items():
        (ROOT / "notebooks" / name).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
