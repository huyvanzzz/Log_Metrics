"""Build the output-free, two-GPU base / MVPruner / FastV quality-benchmark Kaggle notebook."""
import ast
import importlib.util
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
NAME = 'kaggle_internvl_baseline_bench.ipynb'
OLD_PACKAGES = "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')"
NEW_PACKAGES = ("PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_online_pruning', "
                "'drivevqa_eval', 'internvl_baseline_bench')")
OLD_INSTALL = "str(SOURCE/'internvl_analysis/requirements.txt')], check=True)"
NEW_INSTALL = "str(SOURCE/'internvl_analysis/requirements.txt'), 'pycocoevalcap==1.2'], check=True)"


def _replace(code, old, new):
    if code.count(old) != 1:
        raise RuntimeError(f'Shared setup cell changed; cannot patch {old[:40]!r}')
    return code.replace(old, new)


def setup():
    spec = importlib.util.spec_from_file_location('analysis_notebook_builder', ROOT / 'scripts/build_internvl_analysis_notebooks.py')
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    code = builder.setup().replace('internvl_analysis_outputs', 'internvl_baseline_bench_outputs')
    code = _replace(code, OLD_PACKAGES, NEW_PACKAGES)
    code = _replace(code, OLD_INSTALL, NEW_INSTALL)
    code += '''
# The scorer (drivevqa_eval: PTB tokenizer + METEOR) needs Java.
if __import__('shutil').which('java') is None:
    subprocess.run(['apt-get', 'update', '-qq'], check=True)
    subprocess.run(['apt-get', 'install', '-y', '-qq', 'default-jre-headless'], check=True)
subprocess.run(['java', '-version'], check=True)
'''
    return code


def make_notebook():
    intro = '''# InternVL2.5-2B: base vs MVPruner vs FastV (generation quality)

Enable **Internet + T4 x2** and push `internvl2-5-2b-benchmark` (with `drivevqa_eval/`) before Cell 1.
Every configuration generates all **16,817** DriveLM test questions (greedy, natural EOS, at most 512 new tokens)
and is scored by `drivevqa_eval` (PTB tokenizer, BLEU/METEOR/ROUGE-L/CIDEr, ACC). No latency, FLOPs, KV or VRAM is measured here.

| Config | Selection | Visual tokens per layer | 24-layer average |
|---|---|---|---|
| `base` | none | 1536 on all layers | 1536 |
| `mvpruner_153` | layer 0 -> 262, layer 12 -> 45 (attention from layer 11) | 262 then 45 | 153.5 |
| `mvpruner_76` | layer 0 -> 141, layer 12 -> 13 (attention from layer 11) | 141 then 13 | 77.0 |
| `fastv_153` | layer 2 -> 153 (last-token attention from layer 1) | 1536 on layers 0-1, then 153 | 268.25 |
| `fastv_76` | layer 2 -> 76 (last-token attention from layer 1) | 1536 on layers 0-1, then 76 | 197.67 |

Five configs run on the two GPUs: GPU 0 = `base`, `fastv_76`; GPU 1 = `mvpruner_153`, `mvpruner_76`, `fastv_153`.
A single remaining config is sharded by batch across both GPUs. Each config passes a numerical
preflight first. `Rel. Avg (%)` is the mean of ACC, BLEU-4, ROUGE-L, CIDEr and METEOR relative to `base`.
Run Cells 1-8, then **Save Version > Save & Run All**. Fill the adapter repo plus immutable revision, or provide a
merged-model folder, and attach the complete projected cache as an unpacked folder. `auto` resumes saved batches;
keep the **entire output directory** for resume (the result ZIP is not a checkpoint). OOM stops; batch size is never reduced silently.
'''
    codes = [setup(), '''
        # 2. Inputs, configurations and explicit execution mode.
        from pathlib import Path
        ADAPTER_REPO = ''
        ADAPTER_REVISION = ''
        MERGED_MODEL_INPUT = ''
        PROJECTED_CACHE_INPUT = ''
        PREPARED_INPUT = ''
        CONFIGS = ['base', 'mvpruner_153', 'mvpruner_76', 'fastv_153', 'fastv_76']
        BATCH_SIZE = 8  # per GPU; configurable, no automatic OOM reduction
        MODE = 'auto'  # auto / measure / resume / report
        OUTPUT = Path('/kaggle/working/internvl_baseline_bench_outputs')
    ''', '''
        # 3. Authenticate privately, then verify artifacts and prepare the immutable run.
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
            from internvl_baseline_bench.runtime import prepare_run
            RUN_CONFIG = prepare_run(OUTPUT, CONFIGS, adapter_repo=ADAPTER_REPO,
                adapter_revision=ADAPTER_REVISION, merged_model_input=MERGED_MODEL_INPUT,
                projected_cache_input=PROJECTED_CACHE_INPUT, prepared_input=PREPARED_INPUT,
                batch_size=BATCH_SIZE, mode=MODE, source_identity=SOURCE_IDENTITY)
            print(RUN_CONFIG)
    ''', '''
        # 4. Launch one worker per GPU. Completed configs are skipped idempotently.
        if MODE != 'report':
            from internvl_baseline_bench.runtime import launch_workers
            launch_workers(RUN_CONFIG)
    ''', '''
        # 5. Live progress per GPU; interrupting this cell leaves the workers alive.
        if MODE != 'report':
            from internvl_baseline_bench.runtime import wait_workers
            wait_workers(RUN_CONFIG)
    ''', '''
        # 6. Verify full 16,817-question coverage and write each config's final files (CPU only).
        from internvl_baseline_bench.runtime import finalize_results
        summary = finalize_results(RUN_CONFIG)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    ''', '''
        # 7. Score with drivevqa_eval and show the comparison table with Rel. Avg (%).
        from internvl_baseline_bench.runtime import score_results
        from IPython.display import display
        scores = score_results(RUN_CONFIG)
        import pandas as pd
        display(pd.DataFrame(scores['results']))
    ''', '''
        # 8. Download the portable completed results; preserve the full OUTPUT separately for resume.
        from internvl_baseline_bench.runtime import bundle_results
        from IPython.display import display, FileLink
        archive = bundle_results(RUN_CONFIG)
        display(FileLink(str(archive)))
    ''']
    cells = [dict(cell_type='markdown', metadata={}, source=intro.splitlines(keepends=True))]
    for code in codes:
        code = textwrap.dedent(code).lstrip('\n')
        ast.parse(code)
        cells.append(dict(cell_type='code', metadata={}, source=code.splitlines(keepends=True), execution_count=None, outputs=[]))
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                           language_info=dict(name='python', version='3.12')), nbformat=4, nbformat_minor=5)


if __name__ == '__main__':
    (ROOT / 'notebooks' / NAME).write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
