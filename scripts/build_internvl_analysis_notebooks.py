"""Reproducible output-free Kaggle notebooks for the three approved analyses."""
import ast
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]


def setup():
    header='''
        # 1. Push source first. Keep Kaggle's CUDA Torch/torchvision.
        import os, sys, subprocess, json, tempfile, importlib.metadata
        from pathlib import Path
        SOURCE_REPOSITORY = 'https://github.com/huyvanzzz/Log_Metrics.git'
        SOURCE_BRANCH = 'internvl2-5-2b-benchmark'
        SOURCE = Path('/kaggle/working/visualize-internvl-source')
        OUTPUT_ROOT = Path('/kaggle/working/internvl_analysis_outputs')
        os.environ['USE_TF'] = '0'
        os.environ['USE_FLAX'] = '0'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    '''
    helper=(ROOT/'scripts/kaggle_source_setup.py').read_text(encoding='utf-8')
    tail='''
        ensure_no_workers([OUTPUT_ROOT])
        PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')
        SOURCE_IDENTITY = sync_source(SOURCE_REPOSITORY, SOURCE_BRANCH, SOURCE, packages=PACKAGES)
        CUDA_PACKAGES = {n: importlib.metadata.version(n) for n in ('torch', 'torchvision')}
        with tempfile.TemporaryDirectory() as directory:
            constraints = Path(directory)/'cuda-constraints.txt'
            constraints.write_text(''.join(n+'=='+v+'\\n' for n,v in CUDA_PACKAGES.items()))
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-c', str(constraints),
                '--only-binary=tokenizers', '-r', str(SOURCE/'internvl_analysis/requirements.txt')], check=True)
        if any(importlib.metadata.version(n)!=v for n,v in CUDA_PACKAGES.items()):
            raise RuntimeError('CUDA Torch/torchvision changed; restore the Kaggle runtime.')
        activate_source(SOURCE, packages=PACKAGES)
        import transformers, tokenizers
        if transformers.__version__!='4.46.3' or tokenizers.__version__!='0.20.4':
            raise RuntimeError('Restart kernel after dependency changes, then rerun Cell 1.')
        if not transformers.utils.is_sentencepiece_available():
            raise RuntimeError('Restart kernel after installing SentencePiece, then rerun Cell 1.')
        print(SOURCE_IDENTITY)
    '''
    return textwrap.dedent(header)+'\n'+helper+'\n'+textwrap.dedent(tail)


def make_notebooks():
    names={'prompt':'kaggle_internvl_prompt_attention.ipynb','generated':'kaggle_internvl_generated_attention.ipynb',
           'probing':'kaggle_internvl_causal_localization.ipynb'}
    result={}
    for kind,name in names.items():
        intro=f'''# InternVL after LoRA: {kind} analysis

Enable **Internet + T4 x2**. Push `internvl2-5-2b-benchmark` before Cell 1.
Attach a **complete InternVL projected cache** (unpacked folder): test-only189 frames or all-splits4072 frames.
In Cell 2 fill `ADAPTER_REPO` and set the adapter revision (prefer a commit SHA).
Only one analysis notebook may use the GPUs at a time. No training or pruning.

Merge runs in a fresh CPU process (FP32), exits, then two GPU workers load FP16.
Batch and causal K are editable in Cell 2 (default K64); OOM stops. Generation is greedy natural EOS, max64.
For plots only: Cell 1 → Cell 2 (`RUN_MODE='plot'`) → figure cells → ZIP.
To finalize completed shards after interruption: Cell 1 → Cell 2 → finalization cell.
Preserve the whole output for partial resume; the final ZIP is a portable result.
'''
        codes=[setup(),f'''
            # 2. Required adapter + optional paths. No automatic cache download/build.
            KIND = {kind!r}
            OUTPUT = OUTPUT_ROOT/KIND
            RUN_MODE = 'auto'  # auto / measure / resume / plot
            ADAPTER_REPO = ''  # e.g. your-name/internvl2-5-2b-lora
            ADAPTER_REVISION = 'main'  # resolved and pinned to a commit; prefer explicit SHA
            PROJECTED_CACHE_INPUT = ''  # complete InternVL test-only or all-split cache directory, not ZIP
            BASE_INPUT = ''  # blank uses pinned HF base
            PREPARED_INPUT = ''  # blank downloads pinned test metadata only
            IMAGE_INPUT = ''  # optional local original images for probing montage only
            CAUSAL_TOP_K = 64  # causal top/bottom/random selection size
            BATCH_SIZE = 8  # configurable per GPU; OOM stops, no automatic reduction
            # For a private adapter, enable a Kaggle Secret named HF_TOKEN.
            if not os.environ.get('HF_TOKEN'):
                try:
                    from kaggle_secrets import UserSecretsClient
                    token = UserSecretsClient().get_secret('HF_TOKEN')
                    if token: os.environ['HF_TOKEN'] = token
                    del token
                except Exception:
                    pass  # Public adapters need no token.
            from internvl_analysis.runtime import resolve_mode
            MODE = resolve_mode(OUTPUT, RUN_MODE, top_k=CAUSAL_TOP_K if KIND == 'probing' else None)
            RUN_CONFIG = OUTPUT/'run.json'
            print(dict(mode=MODE, output=str(OUTPUT), batch_per_gpu=BATCH_SIZE))
        ''','''
            # 3. Validate cache, pin adapter, CPU merge, then prepare immutable native prompts.
            if MODE != 'plot':
                from internvl_analysis.runtime import prepare_run
                RUN_CONFIG = prepare_run(KIND, OUTPUT, adapter_repo=ADAPTER_REPO,
                    adapter_revision=ADAPTER_REVISION, projected_cache_input=PROJECTED_CACHE_INPUT,
                    base_input=BASE_INPUT, prepared_input=PREPARED_INPUT, mode=RUN_MODE,
                    source_identity=SOURCE_IDENTITY, batch_size=BATCH_SIZE, top_k=CAUSAL_TOP_K)
                print(RUN_CONFIG)
        ''','''
            # 4. Launch two GPU workers; both must pass preflight before any full measurement.
            if MODE != 'plot':
                from internvl_analysis.runtime import launch_workers
                launch_workers(RUN_CONFIG)
        ''','''
            # 5. Live tqdm per GPU + total. Interrupting this cell leaves workers alive.
            if MODE != 'plot':
                from internvl_analysis.runtime import wait_workers
                wait_workers(RUN_CONFIG)
        ''','''
            # 6. Verify full coverage/finalize. CPU-only; never loads model or projected payload.
            from internvl_analysis.reporting import finalize_results
            summary = finalize_results(RUN_CONFIG)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
        ''']
        if kind=='prompt':
            for part,label in [('token','Token atlas: all 24 layers, 6 x 4'),('spatial','Spatial atlas: six cameras on one row per layer'),('histogram','Histogram:1536 sample-averaged positions per layer')]:
                codes.append(f'''
                    # {label}
                    from internvl_analysis.reporting import plot_results
                    from IPython.display import display, Image
                    for file in plot_results(RUN_CONFIG, part={part!r}):
                        if file.suffix == '.png': display(Image(filename=str(file)))
                ''')
        elif kind=='generated':
            codes.append('''
                # Three token-type lines (mean +/- SD) + visual-attention histogram, all24 layers.
                from internvl_analysis.reporting import plot_results
                from IPython.display import display, Image
                for file in plot_results(RUN_CONFIG):
                    if file.suffix == '.png': display(Image(filename=str(file)))
            ''')
        else:
            codes.extend(['''
                # Causal scatter and localization accuracy/coverage; no images downloaded here.
                from internvl_analysis.reporting import plot_results
                from IPython.display import display, Image
                for file in plot_results(RUN_CONFIG, part='numeric'):
                    if file.suffix == '.png': display(Image(filename=str(file)))
            ''','''
                # Montage only: download selected target/peak camera images, never the full dataset.
                # A failure preserves measurement results. Wait manually and rerun only this cell.
                for file in plot_results(RUN_CONFIG, part='montage', image_input=IMAGE_INPUT):
                    if file.suffix == '.png': display(Image(filename=str(file)))
            '''])
        codes.append('''
            # ZIP/download. ZIP excludes model, projected cache, work shards and original images.
            from internvl_analysis.reporting import bundle_results
            from IPython.display import display, FileLink
            archive = bundle_results(RUN_CONFIG)
            display(FileLink(str(archive)))
            display(FileLink(str(OUTPUT/'summary.json')))
            if KIND == 'prompt': display(FileLink(str(OUTPUT/'export'/'attention.npy')))
            print('Extract the ZIP before opening attention.npy with memory mapping.')
        ''')
        cells=[dict(cell_type='markdown',metadata={},source=intro.splitlines(keepends=True))]
        for code in codes:
            code=textwrap.dedent(code).lstrip('\n');ast.parse(code)
            cells.append(dict(cell_type='code',metadata={},source=code.splitlines(keepends=True),execution_count=None,outputs=[]))
        result[name]=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.12')),nbformat=4,nbformat_minor=5)
    return result


if __name__=='__main__':
    for name,notebook in make_notebooks().items():
        (ROOT/'notebooks'/name).write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
