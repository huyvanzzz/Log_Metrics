"""Build the reproducible, output-free single Kaggle notebook for the regression token-budget router."""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def _replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'Setup template changed; cannot patch: {old[:60]}')
    return text.replace(old, new)


def setup():
    """Reuse the router notebook setup text; only names/paths are patched in memory (the router builder is not edited)."""
    from scripts.build_internvl_router_notebook import PACKAGES, setup as router_setup
    header = router_setup()
    header = _replace(header, "OUTPUT_ROOT = Path('/kaggle/working/internvl_router_outputs')",
                      "OUTPUT_ROOT = Path('/kaggle/working/internvl_router_reg_outputs')")
    header = _replace(header, f'PACKAGES = ({PACKAGES})', f"PACKAGES = ({PACKAGES}, 'internvl_router_reg')")
    header = _replace(header, "SOURCE/'internvl_router/requirements.txt'", "SOURCE/'internvl_router_reg/requirements.txt'")
    return header


INTRO = """# InternVL after LoRA: weighted regression token-budget router (soft-BCE vs MSE, POOL=2 vs POOL=1), mean K = 64

One notebook: prepare -> train 4 regressors (POOL=2: GPU0 soft-BCE and GPU1 MSE in parallel; then POOL=1: soft-BCE, then MSE,
each on both GPUs together)
-> offline evaluation -> per loss, the pool with the lowest weighted validation MSE wins -> one K per official test question
from each winner -> Top-K by the layer-17 last-query ranking -> benchmark of all 16,817 questions (GPU0 soft-BCE winner,
GPU1 MSE winner) -> report with FLOPs -> one ZIP with results and checkpoints.

Enable **Internet + T4 x2** and push `internvl2-5-2b-benchmark` **with the `router/` and `internvl_router_reg/` folders committed** before Cell 1.
Attach the **all-splits projected cache** and the complete 24-layer last-prompt-query attention export. The export must have
been measured on that cache; if not, Cell 3 stops. The labels in `router/router_nll.json` were measured with the visual tokens
ranked by the **layer-17 last-query attention** (index 17 of 0..23), so the benchmark keeps exactly those tokens: Cell 3 stores
that slice of the export (no 24-layer sum anywhere) and stops if the label manifest is not a layer-17 label set.

The router predicts the 7-point degradation curve d_k = 1 - min(exp(-dNLL_k), 1) for K = 8..512 (sigmoid output). The K of each
question is argmax_k [(1 - d_k) - lambda * TFLOPs_i(K)], with the real prefill FLOPs of that question. lambda is calibrated by
bisection on the 16,817 official-test **predictions only (no labels)** so that the mean K reaches `TARGET_MEAN_K` (64), the same
token budget as the fixed Top-K 64 benchmark. K is discrete, so the mean K reached is reported (it may differ slightly).
Losses are weighted toward heavy degradation: w = 1 + alpha*d per (question, K), alpha = `WEIGHT_ALPHA` (5; 0 = unweighted).
Recipe: FP32, AdamW 1e-4, wd 0.05, x0.9 per epoch, clip 1, batch 64, 5 epochs, seed 42; best epoch by weighted validation MSE.
POOL=1 (256 tokens per camera) comes from the mounted projected cache (no extra copy in /kaggle/working): the train frames are
split between the two GPUs and kept in GPU memory (~9.6 GB each), each GPU computes the rows of its frames (passes of at most 32)
and the gradients of both are summed into one batch-64 update. Evaluation reads the cache. Memory and epoch times are in the worker logs.
FLOPs are prefill only, from the router onwards, 2 FLOPs per multiply-add. Rerun a wait cell to reconnect; Cell 9 can be run at any time.
"""


def make_notebook():
    codes = [setup(), """
        # 2. Configuration. Artifact paths must point to unpacked directories.
        ROUTER_NLL = SOURCE/'router'/'router_nll.json'   # from the pulled branch
        PROMPT_ATTENTION_INPUT = ''   # complete 24-layer last-prompt-query attention export (layer 17 is used)
        PROJECTED_CACHE_INPUT = ''    # all-splits projected cache. Set explicitly when TEST_CACHE_INPUT is also mounted
        TEST_CACHE_INPUT = ''         # test-only cache the attention export was measured on (compared with the all-splits cache when set)
        MERGED_MODEL_INPUT = ''       # merged post-LoRA model (empty = reuse/create under OUTPUT)
        BASE_INPUT = ''
        PREPARED_INPUT = ''           # folder with train/val/test.jsonl (empty = pinned HF download)
        BASELINE_RESULTS_INPUT = ''   # optional: scores.json of earlier base/fixed-K benchmarks
        TARGET_MEAN_K = 64            # lambda is calibrated on the official-test predictions so the mean K reaches this
        TAU = 0.95
        POOL = 2                      # 16x16 -> 8x8 tokens per camera (prepared pooled features)
        ROUTER_POOLS = (2, 1)         # router inputs trained per loss: POOL first, then 1 = full 16x16 grid read from the cache
        WEIGHT_ALPHA = 5              # loss weight w = 1 + alpha * d (0 = unweighted)
        DECODE_THRESHOLD = 0.5
        EPOCHS, TRAIN_BATCH, LR, WEIGHT_DECAY, GAMMA, SEED = 5, 64, 1e-4, 0.05, 0.9, 42
        CHUNK_FRAMES = 8              # contiguous time chunk used by the frame-group split
        BENCH_BATCH = 8
        # Same cache decision as the classification router: the export was measured on the test-only cache, whose 189 test
        # frames were compared hash by hash with the all-splits cache. True skips that comparison; every other check still runs.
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
            raise RuntimeError('Two GPUs are required (GPU0 soft-BCE, GPU1 MSE); nothing was reduced.')
        print(dict(output=str(OUTPUT), target_mean_k=TARGET_MEAN_K, tau=TAU, pool=POOL, router_pools=ROUTER_POOLS,
                   weight_alpha=WEIGHT_ALPHA, epochs=EPOCHS, batch=TRAIN_BATCH,
                   bench_batch=BENCH_BATCH, mode=RUN_MODE))
    """, """
        # 3. Prepare. The cache/export identity check runs first and stops with a clear message on mismatch.
        # It also stores the layer-17 ranking (OUTPUT/prompt) and checks that router/manifest.json is a layer-17 label set.
        from internvl_router_reg.runtime import prepare
        RUN_CONFIG = prepare(OUTPUT, target_mean_k=TARGET_MEAN_K, weight_alpha=WEIGHT_ALPHA, router_pools=ROUTER_POOLS, router_nll=ROUTER_NLL, prompt_attention_input=PROMPT_ATTENTION_INPUT,
            projected_cache_input=PROJECTED_CACHE_INPUT, merged_model_input=MERGED_MODEL_INPUT, base_input=BASE_INPUT,
            prepared_input=PREPARED_INPUT, tau=TAU, pool=POOL, decode_threshold=DECODE_THRESHOLD,
            recipe=dict(epochs=EPOCHS, batch_size=TRAIN_BATCH, lr=LR, weight_decay=WEIGHT_DECAY, gamma=GAMMA, seed=SEED),
            split=dict(chunk_frames=CHUNK_FRAMES), bench_batch=BENCH_BATCH, mode=RUN_MODE, source_identity=SOURCE_IDENTITY,
            accept_cache_difference=ACCEPT_CACHE_DIFFERENCE, test_cache_input=TEST_CACHE_INPUT)
        import json
        print(json.dumps(json.loads((OUTPUT/'prepare_report.json').read_text()), indent=1)[:6000])
    """, """
        # 4. Train launch: POOL=2 with GPU0 soft-BCE and GPU1 MSE in parallel, then POOL=1 soft-BCE and MSE in turn on both GPUs.
        from internvl_router_reg.runtime import launch_train, wait_train, finalize_train, offline_report
        print(launch_train(RUN_CONFIG))
    """, """
        # 5. Train wait (rerun to reconnect), pick each loss's pool winner (lowest weighted val MSE), build the ragged layer-17
        # selection from the winners, offline report of all variants.
        wait_train(RUN_CONFIG)
        print(finalize_train(RUN_CONFIG))
        import json
        import pandas as pd
        from IPython.display import Image, display
        winners = json.loads((OUTPUT/'selection'/'winners.json').read_text())['winners']
        display(pd.DataFrame([dict(loss=l, **c, winner=c['pool'] == w['pool']) for l, w in winners.items() for c in w['candidates']]))
        display(pd.DataFrame(offline_report(RUN_CONFIG)))
        for name in ('curves', 'pareto'):
            display(Image(str(OUTPUT/'report'/(name+'.png'))))
    """, """
        # 6. Benchmark launch: GPU0 soft-BCE winner, GPU1 MSE winner; each runs all 16,817 official test questions.
        from internvl_router_reg.runtime import launch_benchmark, wait_benchmark, benchmark_report
        print(launch_benchmark(RUN_CONFIG))
    """, """
        # 7. Benchmark wait. Rerun this cell to reconnect.
        wait_benchmark(RUN_CONFIG)
    """, """
        # 8. Metrics (overall and per K), mean prefill FLOPs from the router onwards (total_tflops, ratio_to_base), K histogram.
        import pandas as pd
        from IPython.display import Image, display
        from internvl_router_reg.runtime import benchmark_report
        scores = benchmark_report(RUN_CONFIG, baseline_input=BASELINE_RESULTS_INPUT)
        display(pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in scores]))
        display(Image(str(OUTPUT/'report'/'k_histogram.png')))
    """, """
        # 9. ZIP results and checkpoints (best/latest of every variant). Safe to run at any time.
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
    (ROOT / 'notebooks/kaggle_internvl_router_reg.ipynb').write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
