"""Reproducible projected combined-attention configurable Top-K notebook."""
import ast
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]


def setup_cell():
    header=textwrap.dedent('''\
        # 1. Push source first; this cell clones/pulls the complete repository.
        import os
        from pathlib import Path
        SOURCE_REPOSITORY = 'https://github.com/huyvanzzz/Log_Metrics.git'
        SOURCE_BRANCH = 'smolvlm-attention'
        SOURCE = Path('/kaggle/working/visualize-github-source')
        OUTPUT_ROOT = Path('/kaggle/working/smolvlm_combined_topk_flexible')
        EXPERIMENT_CONFIG = SOURCE/'configs/smolvlm_combined_topk_benchmark.json'
        RUN_MODE = 'auto'  # auto / measure / resume / score
        os.environ['USE_TF'] = '0'
        os.environ['USE_FLAX'] = '0'
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        os.environ['HF_HOME'] = '/kaggle/working/.cache/huggingface'
        os.environ['PIP_CACHE_DIR'] = '/kaggle/working/.cache/pip'
        ''')
    helper=(ROOT/'scripts/kaggle_source_setup.py').read_text(encoding='utf-8').strip()
    tail=textwrap.dedent('''\

        ensure_no_workers([OUTPUT_ROOT, *OUTPUT_ROOT.glob('top*')])
        PACKAGES = ('smolvlm_combined_topk', 'smolvlm_predictor_io',
                    'smolvlm_topk_benchmark', 'smolvlm_attention', 'smolvlm_inference')
        identity = sync_source(SOURCE_REPOSITORY, SOURCE_BRANCH, SOURCE, packages=PACKAGES)
        SOURCE_COMMIT, SOURCE_SHA256 = identity['commit'], identity['sha256']
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=tokenizers',
            '-r', str(SOURCE/'smolvlm_topk_benchmark/requirements.txt')], check=True)
        import shutil
        if shutil.which('java') is None:
            if shutil.which('apt-get') is None:
                raise RuntimeError('METEOR requires Java 8+. Install Java, then rerun cell 1.')
            subprocess.run(['apt-get', 'update', '-qq'], check=True)
            subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
        activate_source(SOURCE, packages=PACKAGES)
        import transformers, tokenizers
        if transformers.__version__ != '4.46.3' or tokenizers.__version__ != '0.20.4':
            raise RuntimeError('Restart kernel after installing dependencies, then rerun cell 1.')
        from smolvlm_combined_topk.config import load_settings
        from smolvlm_combined_topk.runtime import resolve_run_mode
        SETTINGS = load_settings(EXPERIMENT_CONFIG)
        OUTPUT = OUTPUT_ROOT/f"top{SETTINGS['top_k']}"
        BOOT_MODE = resolve_run_mode(OUTPUT, RUN_MODE, settings=SETTINGS)
        RUN_CONFIG = OUTPUT/'combined_run.json'
        BENCHMARK_CONFIG = OUTPUT/'benchmark'/'benchmark_run.json'
        print(dict(mode=BOOT_MODE, output=str(OUTPUT), settings=SETTINGS,
                   worker_assignment=SETTINGS['worker_assignment'], source_commit=SOURCE_COMMIT))
        ''')
    return header+'\n'+helper+'\n'+tail


def make_notebook():
    intro='''# SmolVLM base: combined attention -> configurable global Top-K

Enable **Internet + T4 x2** and attach a completed projected cache containing
`projected.npy`, `index.json`, `manifest.json`. No raw feature cache or images are
needed. Push source to `smolvlm-attention` before running cell 1.

Edit **EXPERIMENT_CONFIG JSON**, not Python constants, to select `top_k` (1-384)
and ordered zero-based `layer_indices` (0-29). Defaults: **Top-16**, indices
**9,10,11,15,16,17,21,22,23,27**. Cell 1 prints the resolved settings and GPU schedule.
A new K uses a distinct `topK` output directory. For a changed layer list at the same
K, use a new OUTPUT_ROOT; an existing run with different settings is rejected.

Run **all ten cells**. Stage A splits the 16,817 questions across both GPUs; each GPU
collects every requested layer for its samples. FP32 export shape is
`[16817, number_of_requested_layers, 384]`; locate an axis using metadata `layer_ids`.
Within each layer: `S(q,v)=mean_heads(A)[q,v]+sum_t mean_heads(A)[q,t]*mean_heads(A)[t,v]`.
`q` is the last native-prompt token including assistant suffix; `t` includes every
valid non-visual token except `q`, including camera labels and special tokens.
Full causal-key softmax; no visual renormalization or cross-layer averaging.

Stage B selects stable global Top-K, source-sorts indices, and gathers **before block 0**.
It preserves non-visual tokens and original RoPE positions. The first ceil-half of
requested layers runs sequentially on GPU 0, the remainder on GPU 1. With defaults:
GPU 0 **9,10,11,15,16**; GPU 1 **17,21,22,23,27**. A one-layer run uses one benchmark
worker. Every config uses all test questions; **no unpruned base config** is added.
Both stages use fixed **64/GPU**, FP32, autocast/TF32 off. OOM fails without retries
at smaller batches. Native cached greedy generates up to **512 new tokens**, EOS-aware.

Wait cells display progress. Interrupting a wait leaves workers alive; rerun the cell
to reconnect. Never pull while workers are running. Save the **entire OUTPUT directory**
for partial resume. The final ZIP includes completed combined export, selections,
config, logs, predictions and corpus metrics; no model/cache payloads or work shards.
No external combined export input is added; this pipeline creates its own measurement.

`auto` resumes/skips valid completed phases. To rescore completed predictions without
GPU/checkpoint/projected payload, set `RUN_MODE='score'` and run cells **1,2,9**.
Cell 10 also needs the run's completed combined export. Extract ZIP before memmapping.
No training, predictors, teacher targets, latency/FLOPs benchmark or auto upload.
'''
    sources=[setup_cell(),textwrap.dedent('''\
        # 2. Fixed batch; K/layers come only from EXPERIMENT_CONFIG.
        BATCH_SIZE = 64
        PROJECTED_CACHE_INPUT = ''  # Auto-detect; set exact directory if multiple are found.
        PREPARED_INPUT = None  # Existing prepared folder, otherwise pinned HF download.
        CHECKPOINT_INPUT = None  # Existing base .pt file, otherwise pinned HF download.
        from smolvlm_combined_topk.config import BATCH_SIZE as REQUIRED_BATCH
        if BATCH_SIZE != REQUIRED_BATCH:
            raise ValueError('Requires fixed batch 64 for every configuration.')
        from smolvlm_combined_topk.runtime import prepare_run, launch_attention, wait_workers
        from smolvlm_combined_topk.runtime import finalize_attention, launch_benchmark
        from smolvlm_combined_topk.benchmark import score_results, bundle_results
        ATTENTION_EXPORT = OUTPUT/'attention_export'
        print(dict(batch=BATCH_SIZE, k=SETTINGS['top_k'], layers=SETTINGS['layer_indices'], mode=BOOT_MODE))
        '''),textwrap.dedent('''\
        # 3. Check Java/scorers BEFORE expensive measurement, then validate artifacts/prompts.
        if BOOT_MODE != 'score':
            from smolvlm_topk_benchmark.runtime import _scorer_command
            _scorer_command(OUTPUT/'metric_setup_preflight.json')
            RUN_CONFIG = prepare_run(OUTPUT, mode=BOOT_MODE,
                projected_input=PROJECTED_CACHE_INPUT, prepared_dir=PREPARED_INPUT,
                checkpoint=CHECKPOINT_INPUT, source_commit=SOURCE_COMMIT,
                source_sha256=SOURCE_SHA256, settings=SETTINGS)
        print(RUN_CONFIG)
        '''),textwrap.dedent('''\
        # 4. One attention worker/GPU; each question once, all requested layers.
        if BOOT_MODE != 'score':
            launch_attention(RUN_CONFIG)
        '''),textwrap.dedent('''\
        # 5. Progress reflects durable committed rows. Interrupt leaves workers running.
        if BOOT_MODE != 'score':
            wait_workers(RUN_CONFIG, phase='attention')
        '''),textwrap.dedent('''\
        # 6. Verify/merge per-sample FP32 attention; prepare stable global Top-K.
        if BOOT_MODE != 'score':
            ATTENTION_EXPORT, BENCHMARK_CONFIG = finalize_attention(RUN_CONFIG)
        print(dict(attention=str(ATTENTION_EXPORT), benchmark=str(BENCHMARK_CONFIG)))
        '''),textwrap.dedent('''\
        # 7. Saved contiguous layer schedule; finish each configuration before the next.
        if BOOT_MODE != 'score':
            launch_benchmark(BENCHMARK_CONFIG)
        '''),textwrap.dedent('''\
        # 8. tqdm per configuration, per GPU and total; rerun to reconnect.
        if BOOT_MODE != 'score':
            wait_workers(BENCHMARK_CONFIG, phase='benchmark')
        '''),textwrap.dedent('''\
        # 9. Full-corpus scoring after all requested configurations complete. CPU-only rerunnable.
        SUMMARY = score_results(BENCHMARK_CONFIG, settings=SETTINGS)
        import pandas as pd
        display(pd.DataFrame(SUMMARY['results']))
        '''),textwrap.dedent('''\
        # 10. ZIP_STORED; contains completed attention + predictions/metrics, no large caches.
        ARCHIVE = bundle_results(BENCHMARK_CONFIG, ATTENTION_EXPORT, settings=SETTINGS)
        from IPython.display import FileLink, display
        display(FileLink(str(ARCHIVE)))
        display(FileLink(str(ATTENTION_EXPORT/'attention.npy')))
        display(FileLink(str(OUTPUT/'benchmark'/'summary.csv')))
        display(FileLink(str(OUTPUT/'benchmark'/'summary.json')))
        ''')]
    cells=[dict(cell_type='markdown',metadata={},source=intro.splitlines(keepends=True))]
    for source in sources:
        ast.parse(source)
        cells.append(dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=source.splitlines(keepends=True)))
    return dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python',version='3.11')),nbformat=4,nbformat_minor=5)


if __name__=='__main__':
    path=ROOT/'notebooks/kaggle_smolvlm_combined_attention_topk_benchmark.ipynb'
    path.write_text(json.dumps(make_notebook(),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
