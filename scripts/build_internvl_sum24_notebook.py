"""Build the reproducible, output-free Sum24 checks notebook."""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def make_notebook():
    from scripts.build_internvl_analysis_notebooks import setup
    header = setup().replace("OUTPUT_ROOT = Path('/kaggle/working/internvl_analysis_outputs')", "OUTPUT_ROOT = Path('/kaggle/working/internvl_sum24_outputs')")
    header = header.replace("PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')", "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_topk_benchmark', 'internvl_sum24')")
    header = header.replace("SOURCE/'internvl_analysis/requirements.txt'", "SOURCE/'internvl_sum24/requirements.txt'")
    header += '\nimport shutil\nif shutil.which("java") is None:\n    subprocess.run(["apt-get", "update", "-qq"], check=True)\n    subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-17-jre-headless"], check=True)\n'
    intro = '''# InternVL after LoRA: Sum24 checks

Push `internvl2-5-2b-benchmark`, enable Internet and two GPUs, and attach the
complete prompt-attention measurement folder. This notebook reduces its 24
layers on CPU without remeasuring prompt attention. Adapter and artifact identities
come from that measurement. Attach compatible projected cache/model inputs for
measurement. No GPU, projected payload or Hugging Face access is used by the
prompt reduction itself.

GPU0/GPU1 keep their models through probing shards of 1291/1290 samples,
then meet at a barrier. GPU0 measures Sum24 Top-K and GPU1 measures base,
each on all 16817 test examples with the same LoRA and greedy natural EOS,
up to 512 tokens. Probing uses greedy 64 tokens, causal K32 top/bottom and
three random controls (10 conditions), and Sum24 exact-bbox localization.

Defaults are K64 and batch8/GPU. K may be 1–1536. OOM stops; batch never
shrinks automatically. Preserve the entire OUTPUT to resume. Completed numeric
results let auto/report mode skip external model/cache/attention inputs.
For reports rerun Cells 1–2 and 7–12; images are optional for the montage.
'''
    codes = [header, '''
        # 2. Paths refer to unpacked artifact folders. Use a fresh OUTPUT for changed K/batch.
        PROMPT_ATTENTION_INPUT = ''
        PROJECTED_CACHE_INPUT = ''
        MERGED_MODEL_INPUT = ''
        BASE_INPUT = ''
        PREPARED_INPUT = ''
        IMAGE_INPUT = ''
        TOP_K = 64
        BATCH_SIZE = 8
        RUN_MODE = 'auto'  # auto / measure / resume / report
        OUTPUT = Path('/kaggle/working/internvl_sum24_outputs')
        from internvl_sum24.runtime import resolve_mode
        MODE = resolve_mode(OUTPUT, RUN_MODE)
        RUN_CONFIG = OUTPUT/'run.json'
        print(dict(mode=MODE, top_k=TOP_K, batch_per_gpu=BATCH_SIZE, output=str(OUTPUT)))
    ''', '''
        # 3. CPU-only reduction of the existing prompt export; no generated-attention pass.
        if MODE != 'report':
            from internvl_sum24.data import prepare_prompt, SumReader
            PROMPT = prepare_prompt(PROMPT_ATTENTION_INPUT, OUTPUT/'prompt', mode=RUN_MODE)
            print(PROMPT)
    ''', '''
        # 4. Verify provenance, prepare artifact inputs and scorer before workers start.
        if MODE != 'report':
            if not os.environ.get('HF_TOKEN'):
                try:
                    from kaggle_secrets import UserSecretsClient
                    token = UserSecretsClient().get_secret('HF_TOKEN')
                    if token: os.environ['HF_TOKEN'] = token
                    del token
                except Exception:
                    pass
            from internvl_sum24.runtime import prepare_run
            RUN_CONFIG = prepare_run(OUTPUT, top_k=TOP_K, batch_size=BATCH_SIZE,
                projected_cache_input=PROJECTED_CACHE_INPUT, merged_model_input=MERGED_MODEL_INPUT,
                base_input=BASE_INPUT, prepared_input=PREPARED_INPUT,
                mode=RUN_MODE, source_identity=SOURCE_IDENTITY)
            print(RUN_CONFIG)
    ''', '''
        # 5. Persistent two-GPU probing, barrier, then full-test Top-K/base benchmark.
        if MODE != 'report':
            from internvl_sum24.runtime import launch_workers
            print(launch_workers(RUN_CONFIG))
    ''', '''
        # 6. Interrupting the wait leaves workers alive; rerun to reconnect.
        if MODE != 'report':
            from internvl_sum24.runtime import wait_workers
            wait_workers(RUN_CONFIG)
    ''', '''
        # 7. Validate full numeric coverage and finalize completed results.
        from internvl_sum24.reporting import finalize_results
        print(finalize_results(RUN_CONFIG))
    ''', '''
        # 8. Corpus scores for both full-test benchmark configurations.
        from internvl_sum24.reporting import score_results
        summary = score_results(RUN_CONFIG)
        import pandas as pd
        display(pd.DataFrame(summary['results']))
    ''', '''
        # 9. Existing prompt Sum24 figures.
        from internvl_sum24.reporting import plot_results
        print(plot_results(RUN_CONFIG, part='prompt', image_input=IMAGE_INPUT))
    ''', '''
        # 10. Causal controls and exact-bbox localization figures.
        print(plot_results(RUN_CONFIG, part='probing', image_input=IMAGE_INPUT))
    ''', '''
        # 11. Optional original-image localization montage.
        print(plot_results(RUN_CONFIG, part='montage', image_input=IMAGE_INPUT))
    ''', '''
        # 12. Portable completed-result ZIP, score summary and reduced attention.
        from internvl_sum24.reporting import bundle_results
        from IPython.display import FileLink, display
        archive = bundle_results(RUN_CONFIG)
        display(FileLink(str(archive)))
        display(FileLink(str(OUTPUT/'summary.csv')))
        display(FileLink(str(OUTPUT/'scores.json')))
        display(FileLink(str(OUTPUT/'summary.json')))
        display(FileLink(str(OUTPUT/'prompt'/'attention.npy')))
    ''']
    cells = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(keepends=True))]
    for code in codes:
        code = textwrap.dedent(code).lstrip('\n')
        ast.parse(code)
        cells.append(dict(cell_type='code', metadata={}, source=code.splitlines(keepends=True), execution_count=None, outputs=[]))
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python', version='3.12')), nbformat=4, nbformat_minor=5)


if __name__ == '__main__':
    (ROOT/'notebooks/kaggle_internvl_sum24_checks.ipynb').write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1)+'\n', encoding='utf-8')
