"""Reproducible isolated InternVL Base/Top-K timing notebook."""
import ast
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]


def setup_cell():
    header='''\
        # 1. Push the new branch before running this cell. Keep Kaggle CUDA Torch.
        import os, sys, subprocess, json, time
        from pathlib import Path
        SOURCE_REPOSITORY = 'https://github.com/huyvanzzz/Log_Metrics.git'
        SOURCE_BRANCH = 'internvl2-5-2b-benchmark'
        SOURCE = Path('/kaggle/working/visualize-internvl-source')
        OUTPUT = Path('/kaggle/working/internvl2_5_2b_benchmark_outputs')
        os.environ['USE_TF'] = '0'
        os.environ['USE_FLAX'] = '0'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        os.environ['HF_HOME'] = '/kaggle/working/.cache/huggingface'
        # Check workers without importing the source that is about to be pulled.
        for pidfile in list(OUTPUT.glob('worker[01].json')) + list(OUTPUT.glob('cache_worker.json')):
            record = json.loads(pidfile.read_text())
            module = sys.modules.get('internvl_benchmark.runtime')
            process = getattr(module, '_PROCESSES', {}).get(record['pid']) if module else None
            if process is not None and process.poll() is not None:
                continue
            procstat = Path(f'/proc/{record["pid"]}/stat')
            if procstat.exists() and procstat.read_text().rsplit(')', 1)[-1].split()[0] == 'Z':
                continue
            try:
                os.kill(int(record['pid']), 0)
            except (OSError, ValueError):
                continue
            raise RuntimeError(f'Worker PID {record["pid"]} may be alive; finish it before pull: {pidfile}')
        '''
    helper=(ROOT/'scripts/kaggle_source_setup.py').read_text(encoding='utf-8')
    tail='''\
        ensure_no_workers([OUTPUT])
        PACKAGES = ('internvl_benchmark',)
        SOURCE_IDENTITY = sync_source(SOURCE_REPOSITORY, SOURCE_BRANCH, SOURCE, packages=PACKAGES)
        import importlib.metadata
        CUDA_PACKAGES = {name:importlib.metadata.version(name) for name in ('torch', 'torchvision')}
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=tokenizers',
                        '-r', str(SOURCE/'internvl_benchmark/requirements.txt')], check=True)
        import shutil
        if shutil.which('java') is None:
            subprocess.run(['apt-get', 'update', '-qq'], check=True)
            subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
        activate_source(SOURCE, packages=PACKAGES)
        import transformers, tokenizers
        if transformers.__version__ != '4.46.3' or tokenizers.__version__ != '0.20.4':
            raise RuntimeError('Dependencies changed in an imported kernel. Restart kernel, then rerun.')
        if not transformers.utils.is_sentencepiece_available():
            raise RuntimeError('Restart kernel after installing SentencePiece, then rerun cell 1.')
        if any(importlib.metadata.version(name) != version for name,version in CUDA_PACKAGES.items()):
            raise RuntimeError('CUDA Torch/torchvision changed unexpectedly; restore the Kaggle runtime before benchmarking.')
        print(SOURCE_IDENTITY)
        '''
    return textwrap.dedent(header)+'\n'+helper+'\n'+textwrap.dedent(tail)


def make_notebook():
    intro='''# InternVL2.5-2B: Base versus random Top-K timing

Enable **Internet + GPU T4 x2**. Push branch `internvl2-5-2b-benchmark` first.
Run the nine code cells in order. Defaults download pinned checkpoint/test metadata
and only **1,134 test images**, build FP16 projected cache once, and export its ZIP.
An existing compatible cache skips images/vision entirely.

**16,817 test questions; batch 16/GPU, FP16.** Both GPUs finish Base, then Top-K.
Top-K defaults to64 (editable in Cell 2), with fixed random seed 42, with original RoPE positions and all text retained.
Greedy generation has reference-token-length + EOS quotas, capped at 512; completed
rows remain padded in their original batches. These are controlled timing predictions,
not natural-EOS quality evaluation. OOM or failed parity stops without changing batch.

Tqdm shows elapsed/ETA. No attention, predictor or training. Cache build, warm-up,
preflight, scoring and ZIP are outside configuration test-loop timing.
Interrupting wait leaves workers running: rerun cell 7; do not pull while running.
Save the **entire OUTPUT directory** for partial-session resume.

Report-only: set `RUN_MODE='report'`, run cells **1,2,8,9** with the existing output.
No checkpoint/projected payload/GPU needed for scoring or results ZIP.
Cache ZIP contains **test only**, usable for later training only with frozen
vision/projector and separately prepared training-split cache.
'''
    codes=[setup_cell(),'''
        # 2. Optional local paths. Empty values use pinned HF artifacts/default cache.
        RUN_MODE = 'auto'  # auto / measure / resume / report
        CHECKPOINT = ''
        PREPARED_INPUT = ''
        IMAGE_INPUT = ''
        PROJECTED_CACHE_INPUT = ''  # complete cache directory, not ZIP; blank builds once
        IMAGE_DOWNLOAD_WORKERS = 8  # missing test images only; shared backoff on HTTP 429
        TOP_K = 64  # random visual-token selection size
        BATCH_SIZE = 16  # fixed per GPU; OOM stops, never auto-reduces
        from internvl_benchmark.workflow import resolve_mode
        MODE = resolve_mode(OUTPUT, RUN_MODE, top_k=TOP_K)
        RUN_CONFIG = OUTPUT/'run.json'
        print(dict(mode=MODE, output=str(OUTPUT), batch_per_gpu=BATCH_SIZE))
        ''','''
        # 3. Resolve pinned checkpoint + test only; tokenize once; check Java/scorers.
        if MODE != 'report':
            from internvl_benchmark.workflow import prepare_artifacts
            artifacts = prepare_artifacts(OUTPUT, mode=MODE, checkpoint=CHECKPOINT,
                prepared_input=PREPARED_INPUT, image_input=IMAGE_INPUT, top_k=TOP_K)
        else:
            print('Report mode: no checkpoint, tokenizer, image or cache loading.')
        ''','''
        # 4. Reuse complete projected cache, or download requested test images + project once.
        if MODE != 'report':
            from internvl_benchmark.workflow import ensure_cache
            cache_receipt = ensure_cache(OUTPUT, artifacts, projected_input=PROJECTED_CACHE_INPUT,
                download_workers=IMAGE_DOWNLOAD_WORKERS)
            print(dict(cache=cache_receipt['path'], shape=cache_receipt['manifest']['shape']))
        ''','''
        # 5. Cache ZIP is downloadable now; benchmark completion is not required.
        from IPython.display import display, FileLink
        if MODE != 'report':
            from internvl_benchmark.report import zip_cache
            CACHE_ZIP = zip_cache(cache_receipt, OUTPUT/'internvl2_5_2b_projected_test_cache.zip')
            display(FileLink(str(CACHE_ZIP)))
        ''','''
        # 6. Persistent workers: preflight, Base on both GPUs, then Top-K on both.
        if MODE != 'report':
            from internvl_benchmark.workflow import start_benchmark
            RUN_CONFIG = start_benchmark(OUTPUT, artifacts, cache_receipt, mode=MODE,
                top_k=TOP_K, source_commit=SOURCE_IDENTITY['commit'], source_sha256=SOURCE_IDENTITY['sha256'])
            print(RUN_CONFIG)
        ''','''
        # 7. tqdm elapsed/estimated remaining time; rerun this cell to reconnect.
        if MODE != 'report':
            from internvl_benchmark.runtime import wait_workers
            wait_workers(RUN_CONFIG)
        ''','''
        # 8. Verify complete coverage, corpus metrics, controller wall-clock summary.
        from IPython.display import display, FileLink
        from internvl_benchmark.report import report_run
        summary = report_run(RUN_CONFIG)
        for name, value in summary['configs'].items():
            print(name, {k:value.get(k) for k in ('count','clean_uninterrupted','wall_seconds',
                'samples_per_second','useful_quota_tokens','padded_token_slots')})
            print(value['metrics'])
        display(FileLink(str(OUTPUT/'summary.csv')))
        display(FileLink(str(OUTPUT/'summary.json')))
        ''','''
        # 9. Results ZIP: predictions, selections/quotas, timing, metrics and provenance.
        from IPython.display import display, FileLink
        from internvl_benchmark.report import zip_results
        RESULTS_ZIP = zip_results(RUN_CONFIG)
        display(FileLink(str(RESULTS_ZIP)))
        ''']
    cells=[dict(cell_type='markdown',metadata={},source=intro.splitlines(keepends=True))]
    for source in codes:
        source=textwrap.dedent(source).lstrip('\n')
        ast.parse(source)
        cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=source.splitlines(keepends=True)))
    return dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
                 language_info=dict(name='python',version='3.12')),nbformat=4,nbformat_minor=5)


if __name__=='__main__':
    path=ROOT/'notebooks/kaggle_internvl2_5_2b_timing_benchmark.ipynb'
    path.write_text(json.dumps(make_notebook(),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(path)
