"""Build the output-free CDPruner Top-K Kaggle benchmark notebook."""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def make_notebook():
    from scripts.build_internvl_analysis_notebooks import setup

    header = setup().replace(
        "OUTPUT_ROOT = Path('/kaggle/working/internvl_analysis_outputs')",
        "OUTPUT_ROOT = Path('/kaggle/working/internvl_cdpruner_outputs')",
    )
    header = header.replace(
        "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')",
        "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_cdpruner')",
    )
    header = header.replace(
        "SOURCE/'internvl_analysis/requirements.txt'",
        "SOURCE/'internvl_cdpruner/requirements.txt'",
    )
    header += (
        '\nimport shutil\nif shutil.which("java") is None:\n'
        '    subprocess.run(["apt-get", "update", "-qq"], check=True)\n'
        '    subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-17-jre-headless"], check=True)\n'
    )
    intro = '''# InternVL after LoRA: CDPruner Conditional Diversity Top-K benchmark

Apply **CDPruner** (arXiv:2506.10967) before LLM (`'pre_llm'`) and at decoder layers
`8, 15, 16, 17` (each layer is a separate experiment). For each layer, select Top-K
visual tokens via conditional DPP (instruction relevance + feature diversity), prune
before decoder block 0 with original RoPE positions, generate with greedy natural-EOS
up to 512 tokens, and score corpus metrics (BLEU1-4, METEOR, ROUGE-L, CIDEr).

Push branch `internvl2-5-2b-benchmark`, enable Internet + T4x2, attach the compatible
projected cache (and optionally an existing merged FP16 model or set `ADAPTER_REPO`).
Defaults: `LAYER_IDS = ['pre_llm', 8, 15, 16, 17]`, `TOP_K = 64`, `BATCH_SIZE = 8`.
Changing K/batch requires a new `OUTPUT`.

Report from completed results: Cells 1, 2 (`RUN_MODE='report'`), 6, 7, 8.
'''
    codes = [
        header,
        '''
        # 2. Configure layers, K, batch, and input paths.
        PROJECTED_CACHE_INPUT = ''  # compatible test-only or all-split projected cache folder
        MERGED_MODEL_INPUT = ''  # optional existing complete merged FP16 artifact
        ADAPTER_REPO = ''  # required only if MERGED_MODEL_INPUT is not provided/found
        ADAPTER_REVISION = 'main'
        BASE_INPUT = ''
        PREPARED_INPUT = ''
        LAYER_IDS = ['pre_llm', 8, 15, 16, 17]  # 'pre_llm' (or -1) and/or 0-23
        TOP_K = 64
        RELEVANCE_SIGN = -1  # -1 for -cos(h_v, h_q), 1 for +cos(h_v, h_q)
        BATCH_SIZE = 8
        RUN_MODE = 'auto'  # auto / measure / resume / report
        OUTPUT = OUTPUT_ROOT
        # Private adapter/base access if a merge must be recreated. Never print token.
        if not os.environ.get('HF_TOKEN'):
            try:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret('HF_TOKEN')
                if token:
                    os.environ['HF_TOKEN'] = token
                del token
            except Exception:
                pass
        from internvl_cdpruner.runtime import resolve_mode
        MODE = resolve_mode(OUTPUT, RUN_MODE, LAYER_IDS, TOP_K, BATCH_SIZE, RELEVANCE_SIGN)
        RUN_CONFIG = OUTPUT / 'run.json'
        print(dict(mode=MODE, layers=LAYER_IDS, top_k=TOP_K, relevance_sign=RELEVANCE_SIGN, batch_per_gpu=BATCH_SIZE, output=str(OUTPUT)))
        ''',
        '''
        # 3. Validate cache, resolve merged model, prepare native prompts.
        if MODE != 'report':
            from internvl_cdpruner.runtime import prepare_run
            RUN_CONFIG = prepare_run(
                OUTPUT,
                layer_ids=LAYER_IDS,
                top_k=TOP_K,
                batch_size=BATCH_SIZE,
                relevance_sign=RELEVANCE_SIGN,
                projected_cache_input=PROJECTED_CACHE_INPUT,
                merged_model_input=MERGED_MODEL_INPUT,
                adapter_repo=ADAPTER_REPO,
                adapter_revision=ADAPTER_REVISION,
                base_input=BASE_INPUT,
                prepared_input=PREPARED_INPUT,
                mode=RUN_MODE,
                source_identity=SOURCE_IDENTITY,
            )
            print(RUN_CONFIG)
        ''',
        '''
        # 4. One model/GPU, sequential configs; both preflights gate full selection & generation.
        if MODE != 'report':
            from internvl_cdpruner.runtime import launch_workers
            print(launch_workers(RUN_CONFIG))
        ''',
        '''
        # 5. Interrupting this wait does not terminate workers. Rerun to reconnect.
        if MODE != 'report':
            from internvl_cdpruner.runtime import wait_workers
            wait_workers(RUN_CONFIG)
        ''',
        '''
        # 6. Verify exact full-test coverage, hashes and config completion.
        from internvl_cdpruner.reporting import finalize_results
        print(finalize_results(RUN_CONFIG, layers=LAYER_IDS or None))
        ''',
        '''
        # 7. Score corpus metrics only after all requested configs finish.
        from internvl_cdpruner.reporting import score_results
        summary = score_results(RUN_CONFIG, layers=LAYER_IDS or None)
        try:
            import pandas as pd
            display(pd.DataFrame(summary['results']))
        except ImportError:
            print(summary)
        ''',
        '''
        # 8. Completed-result ZIP (no model/cache/work journals).
        from internvl_cdpruner.reporting import bundle_results
        from internvl_benchmark.store import read_json
        from IPython.display import FileLink, display
        archive = bundle_results(RUN_CONFIG)
        report = OUTPUT / read_json(OUTPUT / 'latest_report.json')['directory']
        display(FileLink(str(archive)))
        display(FileLink(str(report / 'summary.csv')))
        display(FileLink(str(report / 'summary.json')))
        ''',
    ]
    cells = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(keepends=True))]
    for code in codes:
        code = textwrap.dedent(code).lstrip('\n')
        ast.parse(code)
        cells.append(
            dict(
                cell_type='code',
                metadata={},
                source=code.splitlines(keepends=True),
                execution_count=None,
                outputs=[],
            )
        )
    return dict(
        cells=cells,
        metadata=dict(
            kernelspec=dict(display_name='Python 3', language='python', name='python3'),
            language_info=dict(name='python', version='3.12'),
        ),
        nbformat=4,
        nbformat_minor=5,
    )


if __name__ == '__main__':
    path = ROOT / 'notebooks/kaggle_internvl_cdpruner_benchmark.ipynb'
    path.write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
