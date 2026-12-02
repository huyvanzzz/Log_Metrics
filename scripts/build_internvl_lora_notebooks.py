"""Build output-free cache and SFT notebooks with identical pull/worker guards."""
import ast
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]


def setup(platform):
    kaggle=platform=='kaggle'
    source='/kaggle/working/visualize-internvl-source' if kaggle else '/content/visualize-internvl-source'
    output='/kaggle/tmp/internvl_lora_cache' if kaggle else '/content/internvl_lora_outputs'
    requirements='requirements-cache.txt' if kaggle else 'requirements.txt'
    header=f'''
        # Pull the entire branch before importing model code. Push local changes first.
        import os, sys, subprocess, json, tempfile, importlib.metadata
        from pathlib import Path
        SOURCE_REPOSITORY = 'https://github.com/huyvanzzz/Log_Metrics.git'
        SOURCE_BRANCH = 'internvl2-5-2b-benchmark'
        SOURCE = Path({source!r})
        OUTPUT = Path({output!r})
        os.environ['USE_TF'] = '0'
        os.environ['USE_FLAX'] = '0'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    '''
    helper=(ROOT/'scripts/kaggle_source_setup.py').read_text(encoding='utf-8')
    tail=f'''
        ensure_no_workers([OUTPUT])
        PACKAGES = ('internvl_benchmark', 'internvl_lora')
        SOURCE_IDENTITY = sync_source(SOURCE_REPOSITORY, SOURCE_BRANCH, SOURCE, packages=PACKAGES)
        cuda_versions = {{name: importlib.metadata.version(name) for name in ('torch', 'torchvision')}}
        with tempfile.TemporaryDirectory() as temporary:
            constraints = Path(temporary)/'cuda-constraints.txt'
            constraints.write_text(''.join(name+'=='+version+'\\n' for name,version in cuda_versions.items()))
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-c', str(constraints),
                '--only-binary=tokenizers', '-r', str(SOURCE/'internvl_lora/{requirements}')], check=True)
        if any(importlib.metadata.version(name)!=value for name,value in cuda_versions.items()):
            raise RuntimeError('CUDA Torch/torchvision changed; restore runtime before proceeding')
        activate_source(SOURCE, packages=PACKAGES)
        import transformers, tokenizers
        if transformers.__version__!='4.46.3' or tokenizers.__version__!='0.20.4':
            raise RuntimeError('Restart kernel after dependency installation, then rerun setup')
        if not transformers.utils.is_sentencepiece_available():
            raise RuntimeError('Restart kernel after installing SentencePiece, then rerun setup')
        print(SOURCE_IDENTITY)
    '''
    return textwrap.dedent(header)+ '\n'+helper+'\n'+textwrap.dedent(tail)


def notebook(intro,codes):
    cells=[dict(cell_type='markdown',metadata={},source=intro.splitlines(keepends=True))]
    for code in codes:
        code=textwrap.dedent(code).lstrip('\n');ast.parse(code)
        cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=code.splitlines(keepends=True)))
    return dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python',version='3.12')),nbformat=4,nbformat_minor=5)


def make_notebooks():
    cache=notebook('''# InternVL2.5-2B: all-split frozen projected cache

Enable Internet and **T4 x2**, push branch `internvl2-5-2b-benchmark`.
Add Kaggle Secret **KAGGLE_API_TOKEN**, or **KAGGLE_USERNAME + KAGGLE_KEY**,
and allow this notebook access.
Set DATASET_HANDLE once to your own `owner/dataset-slug` before running.

Full source splits: 341,381 train / 19,785 val / 16,817 test questions.
4,072 camera groups / 24,432 images, one 448x448 image per camera.
FP16 projected `[4072,6,256,2048]`, 23.86 GiB, on scratch.
Only image download + vision/projector extraction; no LLM training here.
Native preflight selects tested cache batch 1/2/4 camera groups per GPU.

Run cells in order. The last cell publishes a **public Kaggle Dataset** with
features, index, manifest and README, without Q/A. Copy its pinned handle to Colab.
Save Version does not preserve scratch. Publish must finish before ending the session.
Existing compatible complete cache skips image download and GPU extraction.
Interrupting wait leaves workers running; rerun wait to reconnect. Do not pull then.
''',[setup('kaggle'),'''
        # 2. Your dataset handle is the only required setting.
        DATASET_HANDLE = ''  # e.g. huyhuy12334/internvl2-5-2b-drivelm-projected
        CHECKPOINT = ''
        PREPARED_INPUT = ''
        IMAGE_INPUT = ''
        IMAGE_DOWNLOAD_WORKERS = 8
        from internvl_lora.publishing import preflight_publish
        if not DATASET_HANDLE:
            raise ValueError('Set DATASET_HANDLE to your Kaggle owner/dataset-slug')
        publisher = preflight_publish(DATASET_HANDLE)  # fail before downloading large artifacts
        ''','''
        # 3. Pinned full prepared data + checkpoint; validate all split coverage.
        from internvl_lora.sources import resolve_sources, frame_catalog
        artifacts = resolve_sources(CHECKPOINT, PREPARED_INPUT)
        catalog = frame_catalog(artifacts['prepared_files'])
        print(dict(counts=catalog['split_counts'], groups=len(catalog['frames'])))
        ''','''
        # 4. Resolve exact image metadata, download missing images in parallel, allocate scratch cache.
        from internvl_lora.cache import prepare_cache
        CACHE_RUN = prepare_cache(OUTPUT, artifacts, catalog,
            image_input=IMAGE_INPUT, download_workers=IMAGE_DOWNLOAD_WORKERS)
        print(CACHE_RUN)
        ''','''
        # 5. Two isolated vision/projector workers. Each runs native parity/profile first.
        from internvl_lora.cache import launch_cache
        launch_cache(CACHE_RUN)
        ''','''
        # 6. tqdm per GPU + total. Rerun this cell to reconnect.
        from internvl_lora.cache import wait_cache
        cache_receipt = wait_cache(CACHE_RUN)
        print(dict(shape=cache_receipt['manifest']['shape'], cache=cache_receipt['path']))
        ''','''
        # 7. Public, version-pinned cache Dataset. No duplicate local ZIP of 23.86 GiB.
        from internvl_lora.publishing import publish_cache
        published = publish_cache(cache_receipt, DATASET_HANDLE, publisher)
        print(published)
        from IPython.display import display, Markdown
        display(Markdown('Cache ready: ['+published['pinned_handle']+']('+published['url']+')'))
        print('Use in Colab: CACHE_DATASET =', repr(published['pinned_handle']))
        '''])
    colab=notebook('''# InternVL2.5-2B: frozen-projector LoRA on Colab

Choose A100 40/80 GB or G4 (RTX PRO 6000 Blackwell), then run setup.
Set the **version-pinned CACHE_DATASET** printed by the Kaggle notebook, or
PROJECTED_CACHE_INPUT to an extracted cache directory on Drive.

Rank32/alpha64/dropout0.05 on all five agreed modules in 24 layers.
Two epochs, effective batch64, random seed42 shuffle; no bucketing/packing.
Only answer + chat EOS supervised; no truncation or ground-truth generation quotas.
Vision/projector remain frozen. Cache and training inputs are read from local disk;
Drive holds reusable tokenized inputs, best adapter and verified resume checkpoints.

Cells 3-4 can prepare CPU inputs without allocating model GPU memory. Then select
the GPU and rerun setup/config/metadata cells as needed; prepare reuses Drive inputs.
Cache download is deferred until cell 5 so changing runtime does not discard a large download.

**Calibration is required before a new full run.** Inspect its table, then explicitly
set APPROVE_PROFILE=True in cell 7. The notebook deliberately stops there until you approve.
After starting, batch/GAS stay fixed; OOM stops instead of changing the objective.
Rerunning wait reconnects. Stop command is provided separately and is off by default.
Resume uses the same DRIVE_RUN and fixed batch/GAS/checkpointing. Each fresh session
prepares its own verified backend; FA2/SDPA may change without changing run identity.
Source/library/data/semantic-profile mismatches are rejected.

RUN_TEST=True by default: optional test is greedy natural-EOS <=512 tokens,
using **best validation-loss adapter**, then corpus BLEU/METEOR/ROUGE-L/CIDEr.
Report-only reruns may use cells 1,2,10,11 with an existing local run.json/output.
''',[setup('colab'),'''
        # 2. Persistent run directory: use the SAME path to resume another Colab session.
        from google.colab import drive
        drive.mount('/content/drive')
        DRIVE_RUN = Path('/content/drive/MyDrive/internvl2_5_2b_lora_run')
        RUN_MODE = 'auto'  # auto / measure / resume
        CACHE_DATASET = ''  # owner/dataset/versions/N from Kaggle's final cell
        PROJECTED_CACHE_INPUT = ''  # alternatively extracted complete cache directory on Drive
        CHECKPOINT = ''
        PREPARED_INPUT = ''
        RUN_TEST = True
        EVAL_BATCH_SIZE = None  # None -> auto: 64 on <70GB (A100 40GB), 128 on >=70GB (A100 80GB / G4)
        RUN_CONFIG = OUTPUT/'run.json'
        ''','''
        # 3. Tiny metadata only. No projected payload download or GPU allocation yet.
        from internvl_lora.workflow import cache_metadata
        metadata = cache_metadata(OUTPUT, cache_input=PROJECTED_CACHE_INPUT, dataset=CACHE_DATASET)
        print(dict(shape=metadata['manifest']['shape'], groups=len(metadata['index'])))
        ''','''
        # 4. Full-corpus native tokenizer validation once; reuse persisted inputs on Drive.
        from internvl_lora.workflow import prepare_colab_inputs
        artifacts = prepare_colab_inputs(OUTPUT, DRIVE_RUN, metadata,
            checkpoint=CHECKPOINT, prepared_input=PREPARED_INPUT)
        print(artifacts['inputs_receipt']['counts'])
        ''','''
        # 5. Copy/download projected payload once to LOCAL disk, then validate SHA256.
        from internvl_lora.workflow import local_cache
        cache_receipt = local_cache(OUTPUT, metadata,
            cache_input=PROJECTED_CACHE_INPUT, dataset=CACHE_DATASET)
        print(cache_receipt['path'])
        ''','''
        # 6. Actual GPU fused forward/backward + native loss/gradient oracle + bounded calibration.
        from internvl_lora.workflow import calibrate_training
        profile_report = calibrate_training(OUTPUT, DRIVE_RUN, artifacts, cache_receipt)
        print(json.dumps(profile_report, indent=2))
        ''','''
        # 7. Inspect cell 6 BEFORE approving. This is the only full-training approval gate.
        APPROVE_PROFILE = False  # change to True after reviewing the actual GPU profile
        from internvl_lora.runtime import approved_profile, prepare_run, launch_training
        profile = approved_profile(profile_report, APPROVE_PROFILE)
        RUN_CONFIG = prepare_run(OUTPUT, DRIVE_RUN, artifacts, cache_receipt, profile,
            mode=RUN_MODE, source_identity=SOURCE_IDENTITY, eval_batch_size=EVAL_BATCH_SIZE)
        print(launch_training(RUN_CONFIG))
        ''','''
        # 8. tqdm optimizer steps, elapsed/ETA, stage/loss/LR/committed samples.
        # Interrupting this wait leaves training running. Rerun to reconnect.
        from internvl_lora.runtime import wait_training
        training_status = wait_training(RUN_CONFIG)
        print(training_status)
        ''','''
        # 9. Optional graceful stop: off during Run All; stops at the next optimizer boundary.
        STOP_AFTER_CURRENT_UPDATE = False
        if STOP_AFTER_CURRENT_UPDATE:
            from internvl_lora.runtime import request_stop
            request_stop(RUN_CONFIG)
        ''','''
        # 10. Optional best-adapter full test. Scorers run only after generation.
        if RUN_TEST:
            import shutil
            if shutil.which('java') is None:
                subprocess.run(['apt-get', 'update', '-qq'], check=True)
                subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
            from internvl_lora.evaluation import evaluate_best
            metrics = evaluate_best(RUN_CONFIG, batch_size=EVAL_BATCH_SIZE)
            print(metrics['metrics'])
        else:
            print('Optional full test disabled; best adapter remains saved on Drive.')
        ''','''
        # 11. ZIP adapter + latest verified full resume checkpoint + provenance/results.
        from internvl_lora.workflow import zip_training_results
        from IPython.display import display, FileLink
        RESULTS_ZIP = zip_training_results(RUN_CONFIG)
        display(FileLink(str(RESULTS_ZIP)))
        '''])
    return {'kaggle_internvl2_5_2b_projected_cache.ipynb':cache,
            'colab_internvl2_5_2b_lora.ipynb':colab}


if __name__=='__main__':
    for name,value in make_notebooks().items():
        path=ROOT/'notebooks'/name
        path.write_text(json.dumps(value,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        print(path)
