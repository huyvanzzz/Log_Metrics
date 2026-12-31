"""Build three self-contained Kaggle stages without changing the CRB notebooks."""
import base64
import hashlib
import json
from pathlib import Path
import textwrap
import zlib

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = 'internvl_router_independent'


def package_files():
    files = {}
    for name in ('internvl_router_crb', PACKAGE):
        for path in sorted((ROOT/name).glob('*.py')):
            if path.name != 'build.py' and not path.name.startswith('test_'):
                files[path.relative_to(ROOT).as_posix()] = path.read_text(encoding='utf-8')
    # The four-router setup intentionally filters out top-level helpers. The
    # independent cache stage needs this one to resolve the original image index.
    files['router_kaggle.py'] = (ROOT/'drivelm_analysis/router_kaggle.py').read_text(encoding='utf-8')
    return files


COMMON = '''
import gc
import numpy as np
import pandas as pd
import torch
from IPython.display import display, FileLink, Image
from internvl_benchmark.store import read_json, digest, atomic_json
from internvl_router_independent import VARIANTS as ALL_VARIANTS
from internvl_router_independent.data import find_cache
from internvl_router_independent.runner import prepare_output, waves, bundle, checkpoint_input
from internvl_router_independent.report import plot, write_table

if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret('HF_TOKEN')
        if token:
            os.environ['HF_TOKEN'] = token
    except Exception:
        pass
if not torch.cuda.is_available():
    raise RuntimeError('Enable a GPU in Kaggle settings')
'''

CACHE_CONFIG = '''
# Create once; attach the output folder as a dataset to train/test notebooks.
GENERATION_NLL = ''
PROJECTED_CACHE_INPUT = ''
PROMPT_ATTENTION_INPUT = ''
BASE_INPUT = ''
PREPARED_INPUT = ''
IMAGE_INPUT = ''        # optional local root preserving the pinned HF image paths
IMAGE_DOWNLOAD_DIR = '/kaggle/working/independent_images'  # preserve separately for session resume
IMAGE_DOWNLOAD_WORKERS = 2  # lower request concurrency; set 1 for stricter throttling
IMAGE_DOWNLOAD_RETRIES = 8  # per request; Retry-After cooldown applies to ALL workers
IMAGE_REUSE_ROOTS = ()      # mounted previous independent_images folder(s), if any
TRAIN_IMAGE_INDEX = ''  # optional original multi_frame/data-input-data-generation-router.json
EXTRACTION_BATCH_FRAMES = 8
RESUME_ROOT = ''        # previous independent_cache output, including partial feature progress
'''

CACHE_RUN = '''
from internvl_router_independent.data import build_cache, export_cache
if RESUME_ROOT:
    # Resume the full scratch cache, or reuse a completed exported cache directly.
    previous = Path(RESUME_ROOT)
    if (previous/'independent_cache.json').exists():
        cache = export_cache(find_cache(previous), OUTPUT_ROOT)
    else:
        shutil.copytree(previous, OUTPUT_ROOT, dirs_exist_ok=True)
        cache = None
else:
    cache = None
if cache is None:
    scratch = build_cache(WORK, nll=GENERATION_NLL, projected=PROJECTED_CACHE_INPUT,
        attention=PROMPT_ATTENTION_INPUT, base=BASE_INPUT, prepared=PREPARED_INPUT,
        image_input=IMAGE_INPUT, train_image_index=TRAIN_IMAGE_INDEX,
        batch_frames=EXTRACTION_BATCH_FRAMES, artifact_output=OUTPUT_ROOT,
        image_download_dir=IMAGE_DOWNLOAD_DIR, image_download_workers=IMAGE_DOWNLOAD_WORKERS,
        image_download_retries=IMAGE_DOWNLOAD_RETRIES, image_reuse_roots=IMAGE_REUSE_ROOTS)
    cache = scratch
display(read_json(cache/'independent_cache.json'))
for stage in ('train','official'):
    display(read_json(cache/stage/'efficientnet.json')['profile'])
print('Attach this output folder as a Kaggle dataset:', cache)
'''

TRAIN_CONFIG = '''
CACHE_INPUT = ''        # folder containing independent_cache.json, or autodiscover
VARIANTS = ALL_VARIANTS # may select a subset to split GPU sessions
RESUME_ROOT = ''       # unpacked previous independent_train output
TARGET_MEAN_K = 64
BUDGET_TARGETS = (32, 64, 128)  # calibrate each point on validation, then freeze
RUN_MODALITY_DIAGNOSTICS = True
'''

TRAIN_RUN = '''
cache = find_cache(CACHE_INPUT)
prepare_output(OUTPUT_ROOT, VARIANTS, RESUME_ROOT, cache=cache,
               target=TARGET_MEAN_K, budget_targets=BUDGET_TARGETS)
for completed in waves('train', VARIANTS, cache, OUTPUT_ROOT, SOURCE):
    ready = [v for v in VARIANTS if (OUTPUT_ROOT/v/'offline.json').exists()]
    display(pd.DataFrame(plot(cache, OUTPUT_ROOT, ready)))
    display(FileLink(str(bundle(OUTPUT_ROOT))))
for name in ('learning_curves','pareto'):
    display(Image(filename=str(OUTPUT_ROOT/(name+'.png'))))
'''

DIAGNOSTICS = '''
if RUN_MODALITY_DIAGNOSTICS:
    if 'E0' not in VARIANTS:
        print('Include E0 in the final session to run paired modality comparisons.')
    else:
        from internvl_router_independent.diagnostics import analyze
        results = analyze(cache, OUTPUT_ROOT, VARIANTS, TARGET_MEAN_K)
        display(pd.DataFrame(results['coverage']))
        display(pd.DataFrame(results['measurements']))
display(FileLink(str(bundle(OUTPUT_ROOT))))
'''

TEST_CONFIG = '''
CACHE_INPUT = ''
TRAINED_INPUT = ''      # unpacked independent_train folder with settings.json
PROJECTED_CACHE_INPUT = ''
PROMPT_ATTENTION_INPUT = ''
BASE_INPUT = ''
PREPARED_INPUT = ''
VARIANTS = ALL_VARIANTS
TARGET_MEAN_K = 64      # must already exist in validation calibration artifacts
BENCH_BATCH = 8
RESUME_ROOT = ''       # previous complete output directory, including partial batch journals
RUN_ONLINE_PROFILE = True
ONLINE_PROFILE_SAMPLES = 8
IMAGE_INPUT = ''        # optional root of pinned raw images for online latency sample
'''

TEST_PREP = '''
from internvl_router_independent.data import prepare_official
from internvl_benchmark.scoring import metric_preflight
cache = find_cache(CACHE_INPUT)
trained = checkpoint_input(TRAINED_INPUT)
prepare_output(OUTPUT_ROOT, VARIANTS, RESUME_ROOT, mode='test',
               cache=cache, trained=trained, target=TARGET_MEAN_K)
settings = read_json(trained/'settings.json')
if settings['cache_fingerprint'] != read_json(cache/'independent_cache.json')['fingerprint']:
    raise ValueError('Attach the same feature cache used for training')
if shutil.which('java') is None:
    subprocess.run(['apt-get','update','-qq'], check=True)
    subprocess.run(['apt-get','install','-y','-qq','openjdk-17-jre-headless'], check=True)
metric_preflight()
reader = prepare_official(WORK, cache, trained, PROJECTED_CACHE_INPUT,
                           PROMPT_ATTENTION_INPUT, BASE_INPUT, PREPARED_INPUT)
'''

TEST_ROUTE = '''
from internvl_router_independent.training import route
from internvl_router_independent.benchmark import plan
for name in VARIANTS:
    classes = route(cache, trained, OUTPUT_ROOT, name, TARGET_MEAN_K)
    checkpoint = digest(trained/name/'checkpoints/best.pt')
    calibration = read_json(OUTPUT_ROOT/name/'lambda.json')
    # Bind generation journal identity to the exact checkpoint AND validation policy.
    from internvl_benchmark.store import identity
    plan(WORK, OUTPUT_ROOT, reader, name, classes, BENCH_BATCH,
         identity(dict(checkpoint=checkpoint, calibration=calibration)))
    display(calibration)
gc.collect()
torch.cuda.empty_cache()
'''

TEST_RUN = '''
from internvl_router_independent.benchmark import score
for completed in waves('test', VARIANTS, WORK, OUTPUT_ROOT, SOURCE):
    for name in completed:
        score(WORK, OUTPUT_ROOT, name)
    ready = [read_json(OUTPUT_ROOT/v/'scores.json') for v in VARIANTS if (OUTPUT_ROOT/v/'scores.json').exists()]
    write_table(OUTPUT_ROOT/'official_comparison.csv', ready)
    display(pd.DataFrame(ready))
    display(FileLink(str(bundle(OUTPUT_ROOT))))
'''

ONLINE = '''
# Small, separate batch=1 timing sample. Includes actual VLM visual extraction,
# EfficientNet when applicable, router, online Layer-17 ranking and generation.
if RUN_ONLINE_PROFILE:
    from internvl_router_independent.online import profile_online
    profiles = profile_online(WORK, cache, trained, OUTPUT_ROOT, VARIANTS,
        target=TARGET_MEAN_K, count=ONLINE_PROFILE_SAMPLES, image_input=IMAGE_INPUT)
    display(pd.DataFrame([dict(variant=p['variant'], **p['mean_ms'],
        peak_allocated_bytes=p['peak_allocated_bytes']) for p in profiles]))
display(FileLink(str(bundle(OUTPUT_ROOT))))
'''


def build():
    files = package_files()
    for name, source in files.items():
        compile(source, name, 'exec')
    encoded = base64.b64encode(zlib.compress(json.dumps(files, sort_keys=True).encode('utf-8'))).decode('ascii')
    version = hashlib.sha256(encoded.encode()).hexdigest()[:12]
    original = json.loads((ROOT/'notebooks/kaggle_router_layer17_train_four.ipynb').read_text(encoding='utf-8'))
    original_setup = ''.join(original['cells'][1]['source'])
    for stage in ('cache', 'train', 'test'):
        setup = original_setup.replace('/kaggle/working/routers_layer17', f'/kaggle/working/independent_{stage}')
        setup = setup.replace('/kaggle/tmp/router-layer17-', f'/kaggle/tmp/independent-src-{version}-')
        setup += f'''
import base64, zlib
EMBEDDED_FILES = json.loads(zlib.decompress(base64.b64decode({encoded!r})))
for relative, contents in EMBEDDED_FILES.items():
    path = SOURCE/relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding='utf-8')
activate_source(SOURCE, packages=('internvl_router_crb','{PACKAGE}','router_kaggle'))
import router_kaggle
if Path(router_kaggle.__file__).resolve() != (SOURCE/'router_kaggle.py').resolve():
    raise RuntimeError('router_kaggle must load from this notebook source bundle')
WORK = Path('/kaggle/tmp/independent_{stage}_{version}')
WORK.mkdir(parents=True, exist_ok=True)
'''
        intros = dict(
            cache='''# 1 · Independent visual encoder · Offline cache

Enable Internet + GPU. Attach Generation NLL, the all-splits VLM projected cache,
and official Layer-17 attention. Raw images are required; provide IMAGE_INPUT or
download the pinned images automatically. No NLL targets are regenerated.

This stage preserves CRB text features/splits and extracts frozen torchvision
EfficientNet-B0 once per keyframe/camera, producing both global and spatial caches.
Output includes train and official inputs. Merged VLM weights/raw downloads stay
in scratch and are excluded from the exported feature dataset.

Save output as a Kaggle dataset for stages 2 and 3. Extraction progress and
partial feature arrays are committed directly to OUTPUT_ROOT for resume.
Raw downloads are saved separately in IMAGE_DOWNLOAD_DIR. Keep that folder too;
mount it in IMAGE_REUSE_ROOTS on another session to avoid downloading valid images again.
''',
            train='''# 2 · Independent visual encoder · Train and validation calibration

Attach the completed stage-1 feature dataset. No raw images or attention export
are required here. E0/E1 are the unchanged CRB model classes; all six variants use
Soft BCE, 10 epochs, batch 64, seed 42 and best validation MSE.

Each selected best checkpoint calibrates lambda ONLY on validation. The policy
is frozen for internal/official tests and all visual interventions. Actual test
mean K may drift. Save the output as an unpacked dataset for stage 3.
''',
            test='''# 3 · Independent visual encoder · Official test

Attach stage-1 features, stage-2 training output, the original projected cache
and official Layer-17 ranking export. No training or calibration runs here.
The notebook revalidates native input ordering and model artifacts, then uses
the saved validation lambda for all 16,817 official QA per selected variant.

Generation is resumable through the original batch journal. A compact ZIP omits
partial batch journals; preserve the entire output directory for resume.

After scoring, a small optional raw-image online timing sample includes VLM
vision/connector, EfficientNet, router, full Layer-17 ranking replay and decoding.
This timing is separate from the cache-assisted full-test generation benchmark.
''')
        blocks = [intros[stage], setup, COMMON]
        if stage == 'cache':
            blocks += [CACHE_CONFIG, "print('Resumable feature output:', OUTPUT_ROOT, 'Model/image scratch:', WORK)", CACHE_RUN]
        elif stage == 'train':
            blocks += [TRAIN_CONFIG, TRAIN_RUN, DIAGNOSTICS]
        else:
            blocks += [TEST_CONFIG, TEST_PREP, TEST_ROUTE, TEST_RUN, ONLINE]
        cells = []
        for i, block in enumerate(blocks):
            source = textwrap.dedent(block).strip()+'\n'
            cell = dict(id=f'independent-{stage}-{i}', cell_type='markdown' if i == 0 else 'code',
                        metadata={}, source=source.splitlines(keepends=True))
            if i:
                compile(source, cell['id'], 'exec')
                cell.update(execution_count=None, outputs=[])
            cells.append(cell)
        notebook = dict(nbformat=4, nbformat_minor=5, metadata=original['metadata'], cells=cells)
        output = ROOT/f'notebooks/kaggle_router_independent_{stage}.ipynb'
        output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
        print(output)


if __name__ == '__main__':
    build()
