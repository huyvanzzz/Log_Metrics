"""Build the reproducible, output-free single Kaggle notebook for the dynamic token-budget router."""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("'internvl_benchmark', 'internvl_lora', 'internvl_analysis', 'internvl_topk_benchmark', 'internvl_sum24', "
            "'internvl_compact_checks', 'internvl_online_pruning', 'internvl_router'")


def _replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'Setup template changed; cannot patch: {old[:60]}')
    return text.replace(old, new)


def setup():
    """Reuse the analysis notebook setup text verbatim; only names/paths are patched in memory."""
    from scripts.build_internvl_analysis_notebooks import setup as analysis_setup
    header = analysis_setup()
    header = _replace(header, "OUTPUT_ROOT = Path('/kaggle/working/internvl_analysis_outputs')",
                      "OUTPUT_ROOT = Path('/kaggle/working/internvl_router_outputs')")
    header = _replace(header, "PACKAGES = ('internvl_benchmark', 'internvl_lora', 'internvl_analysis')", f'PACKAGES = ({PACKAGES})')
    header = _replace(header, "SOURCE/'internvl_analysis/requirements.txt'", "SOURCE/'internvl_router/requirements.txt'")
    # The shared process registry already covers the router workers; naming the stage module keeps in-kernel checks exact.
    header = _replace(header, "'internvl_topk_benchmark.runtime', 'internvl_sum24.runtime')",
                      "'internvl_topk_benchmark.runtime', 'internvl_sum24.runtime', 'internvl_router.stage')")
    header += ('\nimport shutil\nif shutil.which("java") is None:\n    subprocess.run(["apt-get", "update", "-qq"], check=True)\n'
               '    subprocess.run(["apt-get", "install", "-y", "-qq", "openjdk-17-jre-headless"], check=True)\n')
    return header


INTRO = """# InternVL after LoRA: dynamic token-budget router (CORN vs ordinal BCE)

One notebook: prepare -> train both losses (GPU0 CORN, GPU1 ordinal BCE, in parallel) -> offline evaluation
-> one K per official test question from the router -> Top-K by the Sum24 ranking -> benchmark of all 16,817
questions (GPU0 CORN config, GPU1 BCE config) -> report -> one ZIP with results and checkpoints.

Enable **Internet + T4 x2** and push `internvl2-5-2b-benchmark` **with the `router/` folder committed** before Cell 1.
Attach: the **all-splits projected cache** (it also holds the 189 test frames, so no second cache is needed) and the
last-prompt-query attention export used by Sum24. The export must have been measured on that same cache; if not, Cell 3 stops.

Labels: first-pass K* at TAU (default 0.95). Router: [CLS] + mean-pooled visual tokens + all question tokens, 2-layer
Transformer. Recipe: FP32, AdamW 1e-4, wd 0.05, x0.9 per epoch, clip 1, batch 64, 5 epochs, seed 42; best epoch by
validation MAE. FLOPs are prefill only, from the router onwards, 2 FLOPs per multiply-add.
Rerun a wait cell to reconnect; Cell 9 can be run at any time to ZIP what exists.
"""


def make_notebook():
    codes = [setup(), """
        # 2. Configuration. Artifact paths must point to unpacked directories.
        ROUTER_NLL = SOURCE/'router'/'router_nll.json'   # from the pulled branch
        PROMPT_ATTENTION_INPUT = ''   # last-prompt-query attention export (Sum24 input)
        PROJECTED_CACHE_INPUT = ''    # all-splits projected cache. Set explicitly when TEST_CACHE_INPUT is also mounted
        TEST_CACHE_INPUT = ''         # test-only cache the Sum24 export was measured on (its 189 frames are compared with the all-splits cache)
        MERGED_MODEL_INPUT = ''       # merged post-LoRA model (empty = reuse/create under OUTPUT)
        BASE_INPUT = ''
        PREPARED_INPUT = ''           # folder with train/val/test.jsonl (empty = pinned HF download)
        BASELINE_RESULTS_INPUT = ''   # optional: scores.json of earlier base/fixed-K benchmarks
        TAU = 0.95
        POOL = 2                      # 16x16 -> 8x8 tokens per camera
        DECODE_THRESHOLD = 0.5
        EPOCHS, TRAIN_BATCH, LR, WEIGHT_DECAY, GAMMA, SEED = 5, 64, 1e-4, 0.05, 0.9, 42
        CHUNK_FRAMES = 8              # contiguous time chunk used by the frame-group split
        BENCH_BATCH = 8
        # The export was measured on the test-only cache. Its 189 test frames were already compared hash by hash with the
        # all-splits cache and are byte-identical, so the comparison is skipped here (True; mount only the all-splits cache).
        # Base model, geometry, preprocessing, per-frame hashes and native parity are still validated. For a different cache
        # set False and fill TEST_CACHE_INPUT to repeat the comparison.
        ACCEPT_CACHE_DIFFERENCE = True
        RUN_MODE = 'auto'             # auto / measure / resume / report
        OUTPUT = OUTPUT_ROOT
        if not os.environ.get('HF_TOKEN'):
            try:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret('HF_TOKEN')
                if token: os.environ['HF_TOKEN'] = token
                del token
            except Exception:
                pass
        import torch
        if torch.cuda.device_count() < 2:
            raise RuntimeError('Two GPUs are required (GPU0 CORN, GPU1 ordinal BCE); nothing was reduced.')
        print(dict(output=str(OUTPUT), tau=TAU, pool=POOL, epochs=EPOCHS, batch=TRAIN_BATCH, bench_batch=BENCH_BATCH, mode=RUN_MODE))
    """, """
        # 3. Prepare. The cache/export identity check runs first and stops with a clear message on mismatch.
        from internvl_router.runtime import prepare
        RUN_CONFIG = prepare(OUTPUT, router_nll=ROUTER_NLL, prompt_attention_input=PROMPT_ATTENTION_INPUT,
            projected_cache_input=PROJECTED_CACHE_INPUT, merged_model_input=MERGED_MODEL_INPUT, base_input=BASE_INPUT,
            prepared_input=PREPARED_INPUT, tau=TAU, pool=POOL, decode_threshold=DECODE_THRESHOLD,
            recipe=dict(epochs=EPOCHS, batch_size=TRAIN_BATCH, lr=LR, weight_decay=WEIGHT_DECAY, gamma=GAMMA, seed=SEED),
            split=dict(chunk_frames=CHUNK_FRAMES), bench_batch=BENCH_BATCH, mode=RUN_MODE, source_identity=SOURCE_IDENTITY,
            accept_cache_difference=ACCEPT_CACHE_DIFFERENCE, test_cache_input=TEST_CACHE_INPUT)
        import json
        print(json.dumps(json.loads((OUTPUT/'prepare_report.json').read_text()), indent=1)[:6000])
    """, """
        # 4. Train launch: GPU0 CORN, GPU1 ordinal BCE (same recipe, 1 seed each).
        from internvl_router.runtime import launch_train, wait_train, finalize_train, offline_report
        print(launch_train(RUN_CONFIG))
    """, """
        # 5. Train wait (rerun to reconnect), build the ragged Sum24 selection, offline report.
        wait_train(RUN_CONFIG)
        print(finalize_train(RUN_CONFIG))
        import pandas as pd
        from IPython.display import Image, display
        display(pd.DataFrame(offline_report(RUN_CONFIG)))
        for name in ('curves', 'pareto', 'confusion'):
            display(Image(str(OUTPUT/'report'/(name+'.png'))))
    """, """
        # 6. Benchmark launch: GPU0 CORN config, GPU1 BCE config; each runs all 16,817 official test questions.
        from internvl_router.runtime import launch_benchmark, wait_benchmark, benchmark_report
        print(launch_benchmark(RUN_CONFIG))
    """, """
        # 7. Benchmark wait. Rerun this cell to reconnect.
        wait_benchmark(RUN_CONFIG)
    """, """
        # 8. Metrics (overall and per K), mean prefill FLOPs from the router onwards, K histogram.
        import pandas as pd
        from IPython.display import Image, display
        from internvl_router.runtime import benchmark_report
        scores = benchmark_report(RUN_CONFIG, baseline_input=BASELINE_RESULTS_INPUT)
        display(pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in scores]))
        display(Image(str(OUTPUT/'report'/'k_histogram.png')))
    """, """
        # 9. ZIP results and checkpoints (best/latest of both losses). Safe to run at any time.
        from internvl_router.bundle import make_bundle
        from IPython.display import FileLink, display
        archive = make_bundle(OUTPUT)
        print(archive, archive.stat().st_size)
        display(FileLink(str(archive)))
    """]
    cells = [dict(cell_type='markdown', metadata={}, source=INTRO.splitlines(keepends=True))]
    for code in codes:
        code = textwrap.dedent(code).lstrip('\n')
        ast.parse(code)
        cells.append(dict(cell_type='code', metadata={}, source=code.splitlines(keepends=True), execution_count=None, outputs=[]))
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                                           language_info=dict(name='python', version='3.12')), nbformat=4, nbformat_minor=5)


if __name__ == '__main__':
    (ROOT / 'notebooks/kaggle_internvl_router.ipynb').write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
