"""Build the output-free, two-GPU online pruning Kaggle notebook."""
import ast
import importlib.util
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
NAME = 'kaggle_internvl_mvpruner_v2drop_benchmark.ipynb'


def setup():
    spec = importlib.util.spec_from_file_location('analysis_notebook_builder', ROOT/'scripts/build_internvl_analysis_notebooks.py')
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    code = builder.setup().replace('internvl_analysis_outputs', 'internvl_mvpruner_v2drop_outputs')
    code = code.replace("PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')", "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_online_pruning')")
    # The shared helper also guards persisted workers in internvl-analysis-processes.
    code = code.replace('ensure_no_workers([OUTPUT_ROOT])', '''online_runtime = sys.modules.get('internvl_online_pruning.runtime')
if online_runtime is not None and any(p.poll() is None for p in getattr(online_runtime, '_PROCESSES', {}).values()):
    raise RuntimeError('An online pruning worker is running; wait before refreshing source.')
ensure_no_workers([OUTPUT_ROOT])''')
    code = code.replace("str(SOURCE/'internvl_analysis/requirements.txt')], check=True)", "str(SOURCE/'internvl_analysis/requirements.txt'), 'pycocoevalcap==1.2'], check=True)")
    code += '''
# SPICE requires Java; runtime preflight checks scoring before GPU measurement.
if __import__('shutil').which('java') is None:
    subprocess.run(['apt-get', 'update', '-qq'], check=True)
    subprocess.run(['apt-get', 'install', '-y', '-qq', 'default-jre-headless'], check=True)
subprocess.run(['java', '-version'], check=True)
'''
    return code


def make_notebook():
    intro = '''# InternVL: MVPruner versus V2Drop (online pruning)

Enable **Internet + T4 x2** and push `internvl2-5-2b-benchmark` before Cell 1.
Both GPUs use the same trained LoRA merged model and each evaluates all **16,817** test questions.
GPU 0: MVPruner **1536 -> 256 before layer 0 -> 64 before layer 15** (attention from layer 14).
GPU 1: V2Drop **1536 -> 384 before layer 3 -> 128 before layer 13 -> 32 before layer 18**.
Budgets are adaptations for this benchmark. No base-model comparison or attention input file.

Forward/KV FP16; MVPruner stage-1 DRA/CCTS FP16; attention QK FP16, softmax internally
FP32 then FP16, means over heads/queries FP16; V2Drop L2 FP16; final-token head logits FP32.
Greedy natural EOS, maximum 512 new tokens. Online timing includes token selection.
Batch 8 per GPU is editable; OOM stops without automatic reduction. T4 memory/runtime is not guaranteed.

Run Cells 1-8, then **Save Version > Save & Run All**. Fill the adapter repo plus immutable revision,
or provide a merged-model folder. Attach the complete projected cache as an unpacked folder.
`auto` resumes the full saved output state; `report` skips preparation and GPU workers.
Keep the **entire output directory** for interrupted-run resume; the downloadable result ZIP is not a partial-run checkpoint.
'''
    codes = [setup(), '''
        # 2. Inputs and explicit execution mode.
        from pathlib import Path
        ADAPTER_REPO = ''
        ADAPTER_REVISION = ''
        MERGED_MODEL_INPUT = ''
        PROJECTED_CACHE_INPUT = ''
        BASE_INPUT = ''
        PREPARED_INPUT = ''
        BATCH_SIZE = 8  # per GPU; configurable, no automatic OOM reduction
        RUN_MODE = 'auto'  # auto / measure / resume / report
        OUTPUT = Path('/kaggle/working/internvl_mvpruner_v2drop_outputs')
    ''', '''
        # 3. Authenticate privately before resolving adapter/model/cache artifacts.
        MODE = RUN_MODE
        RUN_CONFIG = OUTPUT/'run.json'
        if MODE != 'report':
            import os
            if not os.environ.get('HF_TOKEN'):
                try:
                    from kaggle_secrets import UserSecretsClient
                    token = UserSecretsClient().get_secret('HF_TOKEN')
                    if token:
                        os.environ['HF_TOKEN'] = token
                    del token
                except Exception:
                    pass  # Public repositories need no token; never print secrets.
            from internvl_online_pruning.runtime import prepare_run
            RUN_CONFIG = prepare_run(OUTPUT, adapter_repo=ADAPTER_REPO,
                adapter_revision=ADAPTER_REVISION, merged_model_input=MERGED_MODEL_INPUT,
                projected_cache_input=PROJECTED_CACHE_INPUT, base_input=BASE_INPUT,
                prepared_input=PREPARED_INPUT, batch_size=BATCH_SIZE, mode=RUN_MODE,
                source_identity=SOURCE_IDENTITY)
            print(RUN_CONFIG)
    ''', '''
        # 4. One method per GPU. Completed auto runs are skipped idempotently.
        if MODE != 'report':
            from internvl_online_pruning.runtime import launch_workers
            launch_workers(RUN_CONFIG)
    ''', '''
        # 5. Live tqdm per method and total; interruption leaves workers alive.
        if MODE != 'report':
            from internvl_online_pruning.runtime import wait_workers
            wait_workers(RUN_CONFIG)
    ''', '''
        # 6. Finalize full coverage using saved results, independently of model inputs.
        from internvl_online_pruning.runtime import finalize_results
        summary = finalize_results(RUN_CONFIG)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    ''', '''
        # 7. CPU scoring table; runtime preflight checked scorer dependencies before inference.
        from internvl_online_pruning.runtime import score_results
        from IPython.display import display
        scores = score_results(RUN_CONFIG)
        import pandas as pd
        display(pd.DataFrame(scores['results']))
    ''', '''
        # 8. Download portable completed results; preserve full OUTPUT separately for resume.
        from internvl_online_pruning.runtime import bundle_results
        from IPython.display import display, FileLink
        archive = bundle_results(RUN_CONFIG)
        display(FileLink(str(archive)))
        display(FileLink(str(OUTPUT/'summary.json')))
    ''']
    cells = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(keepends=True))]
    for code in codes:
        code = textwrap.dedent(code).lstrip('\n')
        ast.parse(code)
        cells.append(dict(cell_type='code', metadata={}, source=code.splitlines(keepends=True), execution_count=None, outputs=[]))
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python', version='3.12')), nbformat=4, nbformat_minor=5)


if __name__ == '__main__':
    (ROOT/'notebooks'/NAME).write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
