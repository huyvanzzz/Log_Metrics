"""Build the reproducible, output-free Sum24 checks notebook."""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def make_notebook():
    from scripts.build_internvl_analysis_notebooks import setup
    header = setup().replace("OUTPUT_ROOT = Path('/kaggle/working/internvl_analysis_outputs')", "OUTPUT_ROOT = Path('/kaggle/working/internvl_sum24_mean_query_outputs')")
    header = header.replace("PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')", "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_topk_benchmark', 'internvl_sum24', 'internvl_prompt_mean', 'internvl_compact_checks')")
    header = header.replace("SOURCE/'internvl_analysis/requirements.txt'", "SOURCE/'internvl_sum24/requirements.txt'")
    header += '\nimport shutil\nif shutil.which("java") is None:\n    subprocess.run(["apt-get", "update", "-qq"], check=True)\n    subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-17-jre-headless"], check=True)\n'
    intro = """# InternVL after LoRA: mean-prompt-query Sum24 benchmark

Default: benchmark only. Mean attention over every valid non-visual native-prompt
query (camera labels, separators and specials included), mean heads, then SUM all
24 layers. Padding and visual queries are excluded. Every row uses its full
causal softmax context before selecting image keys; no image renormalization.

Enable Internet and two T4 GPUs, attach a compatible projected cache, and supply
a merged post-LoRA model or adapter repo/revision. No old attention export is
needed in mean_nonvisual mode: Cell 3 measures and commits a new prompt vector
for each of all 16,817 questions, using two data shards and tqdm/resume.

Then GPU0 benchmarks Top-K and GPU1 full-token base, each over all questions.
Greedy natural EOS, max512, same batches and original RoPE positions. Benchmark
timing excludes attention preparation and preflight. K64 and batch8 are editable;
OOM stops without reducing batch. Keep the full output for resume.

Set PROMPT_QUERY_MODE='last' to use the original last-prompt-query export/CPU
reduction. Only that compatibility mode permits the existing causal/localization
flags; those measurements and their protocols have not changed.
"""
    codes = [header, """
        # 2. Configuration. Artifact paths must point to unpacked directories.
        PROMPT_QUERY_MODE = 'mean_nonvisual'  # mean_nonvisual / last
        PROMPT_ATTENTION_INPUT = ''  # only required for last mode
        ADAPTER_REPO = ''
        ADAPTER_REVISION = ''  # commit or main; resolved once
        PROJECTED_CACHE_INPUT = ''
        MERGED_MODEL_INPUT = ''
        BASE_INPUT = ''
        PREPARED_INPUT = ''
        IMAGE_INPUT = ''
        RUN_BENCHMARK = True
        RUN_CAUSAL = False
        RUN_LOCALIZATION = False
        TOP_K = 64  # benchmark selection size
        CAUSAL_TOP_K = 64  # independent causal top/bottom/random selection size
        BATCH_SIZE = 8
        RUN_MODE = 'auto'  # auto / measure / resume / report
        OUTPUT = Path('/kaggle/working/internvl_sum24_mean_query_outputs')
        TASKS = tuple(name for name, enabled in (
            ('benchmark', RUN_BENCHMARK), ('causal', RUN_CAUSAL),
            ('localization', RUN_LOCALIZATION)) if enabled)
        PROBING_TASKS = tuple(name for name in TASKS if name != 'benchmark')
        if PROMPT_QUERY_MODE not in ('mean_nonvisual', 'last'):
            raise ValueError('PROMPT_QUERY_MODE must be mean_nonvisual or last')
        if PROMPT_QUERY_MODE == 'mean_nonvisual' and (RUN_CAUSAL or RUN_LOCALIZATION):
            raise ValueError('mean_nonvisual mode runs benchmark only; use last mode for the original causal/localization workflow')
        if not TASKS:
            raise ValueError('Enable at least one task in Cell 2')
        from internvl_sum24.stages import resolve_mode
        MODE = resolve_mode(OUTPUT, RUN_MODE, tasks=TASKS,
                            top_k=TOP_K, causal_top_k=CAUSAL_TOP_K, batch_size=BATCH_SIZE)
        RUN_CONFIG = OUTPUT/'run.json'
        print(dict(mode=MODE, tasks=TASKS, top_k=TOP_K, causal_top_k=CAUSAL_TOP_K,
                   batch_per_gpu=BATCH_SIZE, output=str(OUTPUT)))
    """, """
        # 3. Prepare attention first. Report never opens external artifacts.
        if MODE != 'report':
            if not os.environ.get('HF_TOKEN'):
                try:
                    from kaggle_secrets import UserSecretsClient
                    token = UserSecretsClient().get_secret('HF_TOKEN')
                    if token: os.environ['HF_TOKEN'] = token
                    del token
                except Exception:
                    pass
            if PROMPT_QUERY_MODE == 'mean_nonvisual':
                from internvl_prompt_mean.runtime import (
                    prepare_prompt, launch_workers, wait_workers, finalize_prompt, execution_paths)
                PROMPT_RUN = prepare_prompt(OUTPUT, adapter_repo=ADAPTER_REPO,
                    adapter_revision=ADAPTER_REVISION, merged_model_input=MERGED_MODEL_INPUT,
                    projected_cache_input=PROJECTED_CACHE_INPUT, base_input=BASE_INPUT,
                    prepared_input=PREPARED_INPUT, batch_size=BATCH_SIZE, mode=RUN_MODE,
                    source_identity=SOURCE_IDENTITY)
                print(launch_workers(PROMPT_RUN))
                wait_workers(PROMPT_RUN)  # rerun this cell to reconnect/resume
                print(finalize_prompt(PROMPT_RUN))
                paths = execution_paths(PROMPT_RUN)
                MERGED_MODEL_INPUT = MERGED_MODEL_INPUT or paths['merged_model_input']
                PROJECTED_CACHE_INPUT = PROJECTED_CACHE_INPUT or paths['projected_cache_input']
                PREPARED_INPUT = PREPARED_INPUT or paths['prepared_input']
            else:
                from internvl_sum24.data import prepare_prompt
                print(prepare_prompt(PROMPT_ATTENTION_INPUT, OUTPUT/'prompt', mode=RUN_MODE))
        else:
            print('Report: using existing prompt sum24')
    """, """
        # 4. Artifact authentication before either GPU preparation group.
        if MODE != 'report' and not os.environ.get('HF_TOKEN'):
            try:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret('HF_TOKEN')
                if token: os.environ['HF_TOKEN'] = token
                del token
            except Exception:
                pass
        from internvl_sum24.stages import prepare_stage, launch_stage, wait_stage
        from internvl_sum24.stage_reporting import finalize_stage, report_benchmark, plot_stage, bundle_results
        PREPARE_KWARGS = dict(top_k=TOP_K, causal_top_k=CAUSAL_TOP_K, batch_size=BATCH_SIZE,
            projected_cache_input=PROJECTED_CACHE_INPUT,
            merged_model_input=MERGED_MODEL_INPUT, base_input=BASE_INPUT,
            prepared_input=PREPARED_INPUT, mode=RUN_MODE,
            source_identity=SOURCE_IDENTITY)
    """, """
        # 5. Benchmark prepare only. Does not read filtered probing data.
        if RUN_BENCHMARK and MODE != 'report':
            RUN_CONFIG = prepare_stage('benchmark', OUTPUT, **PREPARE_KWARGS)
            print(RUN_CONFIG)
        else:
            print('Benchmark preparation skipped')
    """, """
        # 6. Benchmark launch: GPU0 Top-K, GPU1 base; each sees all test rows.
        if RUN_BENCHMARK and MODE != 'report':
            print(launch_stage(RUN_CONFIG, 'benchmark'))
        else:
            print('Benchmark launch skipped')
    """, """
        # 7. Benchmark-only wait. Rerun this cell to reconnect.
        if RUN_BENCHMARK and MODE != 'report':
            wait_stage(RUN_CONFIG, 'benchmark')
        else:
            print('Benchmark wait skipped')
    """, """
        # 8. Benchmark coverage, corpus metrics and production timing BEFORE probing.
        if RUN_BENCHMARK:
            print(finalize_stage(RUN_CONFIG, 'benchmark'))
            summary = report_benchmark(RUN_CONFIG)
            import pandas as pd
            display(pd.DataFrame(summary['results']))
        else:
            print('Benchmark reporting skipped')
    """, """
        # 9. Filtered causal/localization preparation; benchmark workers must be stopped.
        if PROBING_TASKS and MODE != 'report':
            RUN_CONFIG = prepare_stage('probing', OUTPUT, tasks=PROBING_TASKS, **PREPARE_KWARGS)
            print(RUN_CONFIG)
        else:
            print('Causal/localization preparation skipped')
    """, """
        # 10. Shared generation/replay plus ONLY the selected causal/localization work.
        if PROBING_TASKS and MODE != 'report':
            print(launch_stage(RUN_CONFIG, 'probing', tasks=PROBING_TASKS))
        else:
            print('Causal/localization launch skipped')
    """, """
        # 11. Probing-only wait. No benchmark ETA or benchmark workload is included.
        if PROBING_TASKS and MODE != 'report':
            wait_stage(RUN_CONFIG, 'probing')
        else:
            print('Causal/localization wait skipped')
    """, """
        # 12. Causal completion/scatter: 2,581 questions and ten conditions using CAUSAL_TOP_K.
        if RUN_CAUSAL:
            print(finalize_stage(RUN_CONFIG, 'probing', tasks=('causal',)))
            print(plot_stage(RUN_CONFIG, 'causal'))
        else:
            print('Causal reporting skipped')
    """, """
        # 13. Localization completion/accuracy: two filtered partitions only.
        if RUN_LOCALIZATION:
            print(finalize_stage(RUN_CONFIG, 'probing', tasks=('localization',)))
            print(plot_stage(RUN_CONFIG, 'localization'))
        else:
            print('Localization reporting skipped')
    """, """
        # 14. Localization montage only; downloads only selected images if needed.
        if RUN_LOCALIZATION:
            print(plot_stage(RUN_CONFIG, 'montage', image_input=IMAGE_INPUT))
        else:
            print('Localization montage skipped')
    """, """
        # 15. Original prompt figures only; the mean-query change is benchmark-only.
        if PROMPT_QUERY_MODE == 'last':
            print(plot_stage(RUN_CONFIG, 'prompt'))
        else:
            print('Mean-query benchmark: prompt figures skipped')
    """, """
        # 16. ZIP contains only the requested completed tasks; excludes model/cache/work.
        from IPython.display import FileLink, display
        archive = bundle_results(RUN_CONFIG, tasks=TASKS)
        display(FileLink(str(archive)))
        for candidate in (OUTPUT/'benchmark_summary.csv', OUTPUT/'benchmark_scores.json',
                          OUTPUT/'causal'/'summary.json', OUTPUT/'localization'/'summary.json',
                          OUTPUT/'probing_timing.json', OUTPUT/'prompt'/'attention.npy'):
            if candidate.is_file():
                display(FileLink(str(candidate)))
    """]
    cells = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(keepends=True))]
    for code in codes:
        code = textwrap.dedent(code).lstrip('\n')
        ast.parse(code)
        cells.append(dict(cell_type='code', metadata={}, source=code.splitlines(keepends=True), execution_count=None, outputs=[]))
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python', version='3.12')), nbformat=4, nbformat_minor=5)


if __name__ == '__main__':
    (ROOT/'notebooks/kaggle_internvl_sum24_checks.ipynb').write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
