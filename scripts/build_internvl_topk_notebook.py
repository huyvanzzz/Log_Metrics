"""Build the output-free configurable offline-attention Top-K Kaggle notebook."""
import ast
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]


def make_notebook():
    # Reuse the standard guarded pull cell, not any measurement implementation.
    from scripts.build_internvl_analysis_notebooks import setup
    header=setup().replace("OUTPUT_ROOT = Path('/kaggle/working/internvl_analysis_outputs')", "OUTPUT_ROOT = Path('/kaggle/working/internvl_attention_topk_outputs')")
    header=header.replace("PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')", "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_topk_benchmark')")
    header=header.replace("SOURCE/'internvl_analysis/requirements.txt'", "SOURCE/'internvl_topk_benchmark/requirements.txt'")
    header+='\nimport shutil\nif shutil.which("java") is None:\n    subprocess.run(["apt-get", "update", "-qq"], check=True)\n    subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-17-jre-headless"], check=True)\n'
    intro='''# InternVL after LoRA: configurable attention Top-K benchmark

Read the complete **prompt** attention export, choose global Top-K per sample/layer,
and prune before decoder block0. No base config, new attention pass or figures.
One GPU finishes each full-test config before its next; both GPUs use the same FP16
model policy, configurable batch and greedy natural-EOS generation up to512 tokens.

Push branch `internvl2-5-2b-benchmark`, enable Internet + T4x2, attach the unpacked
prompt export and compatible projected cache. Fill LAYER_IDS in Cell2; defaults:
K64, batch8/GPU. OOM stops. Changing K/batch requires a new OUTPUT.

Report from completed results: Cells1,2 (`RUN_MODE='report'`),6,7,8. No GPU/model/cache
payload needed. Interrupting Cell5 leaves workers running; rerun it to reconnect.
Keep the whole OUTPUT for partial resume. Final ZIP contains completed results,
not attention/cache/model or partial batch journals. Attention creation cost is
excluded: this is an offline-selection benchmark, not online-pruning latency.
'''
    codes=[header,'''
        # 2. Edit layers/K/batch and paths. Layer indices are 0–23, not layer numbers1–24.
        ATTENTION_INPUT = ''  # folder with attention.npy, samples.jsonl, metadata.json, manifest.json, README.md
        PROJECTED_CACHE_INPUT = ''  # compatible test-only or all-split projected cache folder
        MERGED_MODEL_INPUT = ''  # optional existing complete merged FP16 artifact
        BASE_INPUT = ''
        PREPARED_INPUT = ''
        LAYER_IDS = []  # REQUIRED, e.g. [3, 7, 15, 21]
        TOP_K = 64
        BATCH_SIZE = 8
        RUN_MODE = 'auto'  # auto / measure / resume / report
        OUTPUT = OUTPUT_ROOT
        # Private adapter/base access if a merge must be recreated. Never print token.
        if not os.environ.get('HF_TOKEN'):
            try:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret('HF_TOKEN')
                if token: os.environ['HF_TOKEN'] = token
                del token
            except Exception:
                pass
        from internvl_topk_benchmark.runtime import resolve_mode
        MODE = resolve_mode(OUTPUT, RUN_MODE, LAYER_IDS, TOP_K, BATCH_SIZE)
        RUN_CONFIG = OUTPUT/'run.json'
        print(dict(mode=MODE, layers=LAYER_IDS, top_k=TOP_K, batch_per_gpu=BATCH_SIZE, output=str(OUTPUT)))
    ''','''
        # 3. Verify old export by content/provenance, not producer's current source hashes.
        if MODE != 'report':
            from internvl_topk_benchmark.runtime import prepare_run
            RUN_CONFIG = prepare_run(OUTPUT, layer_ids=LAYER_IDS, top_k=TOP_K, batch_size=BATCH_SIZE,
                attention_input=ATTENTION_INPUT, projected_cache_input=PROJECTED_CACHE_INPUT,
                merged_model_input=MERGED_MODEL_INPUT, base_input=BASE_INPUT, prepared_input=PREPARED_INPUT,
                mode=RUN_MODE, source_identity=SOURCE_IDENTITY)
            print(RUN_CONFIG)
    ''','''
        # 4. One model/GPU, sequential configs; both preflights gate full generation.
        if MODE != 'report':
            from internvl_topk_benchmark.runtime import launch_workers
            print(launch_workers(RUN_CONFIG))
    ''','''
        # 5. Interrupting this wait does not terminate workers. Rerun to reconnect.
        if MODE != 'report':
            from internvl_topk_benchmark.runtime import wait_workers
            wait_workers(RUN_CONFIG)
    ''','''
        # 6. Verify exact full-test coverage, hashes and config completion.
        from internvl_topk_benchmark.reporting import finalize_results
        print(finalize_results(RUN_CONFIG, layers=LAYER_IDS or None))
    ''','''
        # 7. Score corpus metrics only after all requested configs finish.
        from internvl_topk_benchmark.reporting import score_results
        summary = score_results(RUN_CONFIG, layers=LAYER_IDS or None)
        try:
            import pandas as pd
            display(pd.DataFrame(summary['results']))
        except ImportError:
            print(summary)
    ''','''
        # 8. Completed-result ZIP (no model/cache/attention tensor/work journals).
        from internvl_topk_benchmark.reporting import bundle_results
        from internvl_benchmark.store import read_json
        from IPython.display import FileLink, display
        archive = bundle_results(RUN_CONFIG)
        report = OUTPUT/read_json(OUTPUT/'latest_report.json')['directory']
        display(FileLink(str(archive)))
        display(FileLink(str(report/'summary.csv')))
        display(FileLink(str(report/'summary.json')))
    ''']
    cells=[dict(cell_type='markdown',metadata={},source=intro.splitlines(keepends=True))]
    for code in codes:
        code=textwrap.dedent(code).lstrip('\n');ast.parse(code)
        cells.append(dict(cell_type='code',metadata={},source=code.splitlines(keepends=True),execution_count=None,outputs=[]))
    return dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.12')),nbformat=4,nbformat_minor=5)


if __name__=='__main__':
    # Support direct invocation as well as python -m scripts.build_internvl_topk_notebook.
    path=ROOT/'notebooks/kaggle_internvl_attention_topk_benchmark.ipynb'
    path.write_text(json.dumps(make_notebook(),ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
