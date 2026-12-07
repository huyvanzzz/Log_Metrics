"""Build the reproducible, output-free Sum24 checks notebook."""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def make_notebook():
    from scripts.build_internvl_analysis_notebooks import setup
    header = setup().replace("OUTPUT_ROOT = Path('/kaggle/working/internvl_analysis_outputs')", "OUTPUT_ROOT = Path('/kaggle/working/internvl_sum24_outputs_v2')")
    header = header.replace("PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')", "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_topk_benchmark', 'internvl_sum24')")
    header = header.replace("SOURCE/'internvl_analysis/requirements.txt'", "SOURCE/'internvl_sum24/requirements.txt'")
    header += '\nimport shutil\nif shutil.which("java") is None:\n    subprocess.run(["apt-get", "update", "-qq"], check=True)\n    subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-17-jre-headless"], check=True)\n'
    intro = """# InternVL after LoRA: independent Sum24 checks

One notebook, three independently selectable tasks. Enable Internet and two T4
GPUs, push the source branch, and attach the unpacked prompt-attention export and
compatible projected cache. All tasks are enabled by default.

Run All first reduces prompt layers 0-23 on CPU, then benchmarks GPU0 Top-K and
GPU1 full-token base on all 16,817 test questions. Its timing/metrics table appears
before causal/localization begins. Benchmark generation uses natural EOS, capped
at 512 tokens. Causal/localization has separate generation, capped at 64 tokens;
it never uses benchmark answers or the full test set.

Causal uses 2,581 filtered questions (editable causal K, default64; ten zero-embedding conditions).
Localization uses 959 filtered questions: 749 coordinate questions/targets and
210 non-coordinate questions/652 targets. When both tasks are enabled they share
generation/replay within the 2,581-question causal set. Localization-only uses
only those 959 questions and does not run causal scoring/conditions.

Set task flags in Cell 2 to run only the desired group. Disabled cells print a
skip message. Interrupting a wait does not kill workers; rerun that wait cell to
reconnect. Never run benchmark and probing GPU groups concurrently. Production
timing excludes model load/preflight and is separate for each config/attempt.
Defaults: benchmark K64, causal K64 (independently editable), batch8/GPU; OOM stops without reducing batch. Use the new v2
output; old workflow outputs are not imported. Preserve all output for resume.
"""
    codes = [header, """
        # 2. Configuration. Artifact paths must point to unpacked directories.
        PROMPT_ATTENTION_INPUT = ''
        PROJECTED_CACHE_INPUT = ''
        MERGED_MODEL_INPUT = ''
        BASE_INPUT = ''
        PREPARED_INPUT = ''
        IMAGE_INPUT = ''
        RUN_BENCHMARK = True
        RUN_CAUSAL = True
        RUN_LOCALIZATION = True
        TOP_K = 64  # benchmark selection size
        CAUSAL_TOP_K = 64  # independent causal top/bottom/random selection size
        BATCH_SIZE = 8
        RUN_MODE = 'auto'  # auto / measure / resume / report
        OUTPUT = Path('/kaggle/working/internvl_sum24_outputs_v2')
        TASKS = tuple(name for name, enabled in (
            ('benchmark', RUN_BENCHMARK), ('causal', RUN_CAUSAL),
            ('localization', RUN_LOCALIZATION)) if enabled)
        PROBING_TASKS = tuple(name for name in TASKS if name != 'benchmark')
        if not TASKS:
            raise ValueError('Enable at least one task in Cell 2')
        from internvl_sum24.stages import resolve_mode
        MODE = resolve_mode(OUTPUT, RUN_MODE, tasks=TASKS,
                            top_k=TOP_K, causal_top_k=CAUSAL_TOP_K, batch_size=BATCH_SIZE)
        RUN_CONFIG = OUTPUT/'run.json'
        print(dict(mode=MODE, tasks=TASKS, top_k=TOP_K, causal_top_k=CAUSAL_TOP_K,
                   batch_per_gpu=BATCH_SIZE, output=str(OUTPUT)))
    """, """
        # 3. CPU-only prompt sum24. Report never opens external artifacts.
        if MODE != 'report':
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
        # 15. Prompt Sum24 figures are independent of GPU stages.
        print(plot_stage(RUN_CONFIG, 'prompt'))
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
