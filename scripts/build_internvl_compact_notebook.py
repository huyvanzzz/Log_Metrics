"""Build the output-free compact causal/localization notebook."""
import ast
import json
import textwrap
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def make_notebook():
    from scripts.build_internvl_analysis_notebooks import setup
    header=setup().replace("OUTPUT_ROOT = Path('/kaggle/working/internvl_analysis_outputs')","OUTPUT_ROOT = Path('/kaggle/working/internvl_compact_checks_outputs')")
    header=header.replace("PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')","PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_compact_checks')")
    intro='''# InternVL after LoRA: compact causal and per-layer localization

Enable Internet and two T4 GPUs. Set the adapter, unpacked projected cache and paths in Cell 2. No prompt-attention export is needed. Causal uses only 2,581 filtered questions; localization uses 959 questions (749 coordinate targets and 652 targets from 210 non-coordinate questions). No benchmark runs here.

Generation is shared, full-context, greedy and capped at 64 tokens. Causal genuinely removes visual embeddings before decoder0 for all Top/Bottom/Random Keep/Remove conditions, retaining original RoPE positions. Default K64 and batch8/GPU are editable. Random repeats three times and is reused across causal rankings. Localization keeps full context and evaluates decoder block indices 16,17,18 separately.

Run All executes tasks sequentially. Remove names from RUN_TASKS to skip them. Rerun a task/wait cell to reconnect; interrupting wait does not kill workers. Stop workers using the explicit stop cell before figures/ZIP. OOM stops without reducing batch. Changed K/batch/model requires a new OUTPUT. Preserve all OUTPUT for partial resume. Report mode needs only saved completed results; montage may need selected images.
'''
    codes=[header,"""
    # 2. Configuration
    ADAPTER_REPO = ''
    ADAPTER_REVISION = ''
    MERGED_MODEL_INPUT = ''
    PROJECTED_CACHE_INPUT = ''
    BASE_INPUT = ''
    PREPARED_INPUT = ''
    IMAGE_INPUT = ''
    CAUSAL_TOP_K = 64
    BATCH_SIZE = 8
    RUN_TASKS = ['causal_sum24', 'causal_16', 'causal_17',
                 'localization_16', 'localization_17', 'localization_18']
    RUN_MODE = 'auto'  # auto / measure / resume / report
    OUTPUT = Path('/kaggle/working/internvl_compact_checks_outputs')
    from internvl_compact_checks.runtime import resolve_mode
    MODE = resolve_mode(OUTPUT, RUN_MODE, tasks=RUN_TASKS,
                        top_k=CAUSAL_TOP_K, batch_size=BATCH_SIZE)
    RUN_CONFIG = OUTPUT/'run.json'
    print(dict(mode=MODE, tasks=RUN_TASKS, causal_top_k=CAUSAL_TOP_K,
               batch_per_gpu=BATCH_SIZE, output=str(OUTPUT)))
    ""","""
    # 3. Validate inputs and prepare. Report performs no external artifact access.
    if MODE != 'report' and not os.environ.get('HF_TOKEN'):
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret('HF_TOKEN')
            if token: os.environ['HF_TOKEN'] = token
            del token
        except Exception:
            pass
    from internvl_compact_checks.runtime import (prepare_run, start_workers,
        wait_ready, run_task, wait_task, stop_workers)
    from internvl_compact_checks.reporting import (finalize_task, plot_task,
        plot_results, bundle_results)
    RUN_CONFIG = prepare_run(OUTPUT, adapter_repo=ADAPTER_REPO,
        adapter_revision=ADAPTER_REVISION, merged_model_input=MERGED_MODEL_INPUT,
        projected_cache_input=PROJECTED_CACHE_INPUT, base_input=BASE_INPUT,
        prepared_input=PREPARED_INPUT, top_k=CAUSAL_TOP_K,
        batch_size=BATCH_SIZE, tasks=RUN_TASKS, mode=MODE,
        source_identity=SOURCE_IDENTITY)
    print(RUN_CONFIG)
    ""","""
    # 4. Persistent workers: model loaded once per GPU, preflight before work.
    if MODE != 'report':
        start_workers(RUN_CONFIG)
        wait_ready(RUN_CONFIG)
    else:
        print('Report: no workers or model loading')
    ""","""
    # 5. Shared generation/replay/baseline; full context, natural EOS <=64 tokens.
    if MODE != 'report':
        run_task(RUN_CONFIG, 'shared')
        wait_task(RUN_CONFIG, 'shared')
    else:
        print('Report: shared work skipped')
    """]
    for task in ('causal_sum24','causal_16','causal_17','localization_16','localization_17','localization_18'):
        gpu=task.startswith('causal_')
        codes.append(f'''# {task}: separate task; localization evaluates saved full-context phrase maps.
if {task!r} in RUN_TASKS:
'''+(f'''    if MODE != 'report':
        run_task(RUN_CONFIG, {task!r})
        wait_task(RUN_CONFIG, {task!r})
''' if gpu else '')+f'''    print(finalize_task(RUN_CONFIG, {task!r}))
    print(plot_task(RUN_CONFIG, {task!r}))
else:
    print('Skipped {task}')
''')
    codes += ["""
    # 12. Explicit safe shutdown; workers must exit before montage/ZIP.
    if MODE != 'report':
        stop_workers(RUN_CONFIG)
    ""","""
    # 13. Comparison and montage: only selected/completed tasks; selected images only.
    print(plot_results(RUN_CONFIG, montage=True, image_input=IMAGE_INPUT))
    ""","""
    # 14. Complete result ZIP; excludes model/cache/images/work journals.
    from IPython.display import FileLink, display
    archive = bundle_results(RUN_CONFIG)
    display(FileLink(str(archive)))
    for task in RUN_TASKS:
        display(FileLink(str(OUTPUT/'results'/task/'summary.json')))
    """]
    cells=[dict(cell_type='markdown',metadata={},source=intro.splitlines(keepends=True))]
    for code in codes:
        code=textwrap.dedent(code).lstrip('\n');ast.parse(code)
        cells.append(dict(cell_type='code',metadata={},source=code.splitlines(keepends=True),execution_count=None,outputs=[]))
    return dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.12')),nbformat=4,nbformat_minor=5)

if __name__=='__main__':
    (ROOT/'notebooks/kaggle_internvl_compact_causal_localization.ipynb').write_text(json.dumps(make_notebook(),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
