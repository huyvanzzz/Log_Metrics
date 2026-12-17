"""Build the reproducible, output-free Kaggle notebook that diagnoses the trained regression routers (does the router use the image?)."""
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
    """The regression-router notebook setup text; only names/paths are patched in memory (the other builders are not edited)."""
    from scripts.build_internvl_router_reg_notebook import setup as reg_setup
    header = reg_setup()
    header = _replace(header, "OUTPUT_ROOT = Path('/kaggle/working/internvl_router_reg_outputs')",
                      "OUTPUT_ROOT = Path('/kaggle/working/internvl_router_diag_outputs')")
    header = _replace(header, "'internvl_router', 'internvl_router_reg')", "'internvl_router', 'internvl_router_reg', 'internvl_router_diag')")
    header = _replace(header, "SOURCE/'internvl_router_reg/requirements.txt'", "SOURCE/'internvl_router_diag/requirements.txt'")
    # The diagnostics never score generated text, so the Java runtime of the benchmark scorers is not installed.
    marker = '\nimport shutil\nif shutil.which("java") is None:'
    return header[:header.index(marker)] + '\n'


INTRO = """# InternVL router diagnostics: does the trained regression router use the image?

Read-only. Nothing is trained or benchmarked. For the two run2 routers (soft-BCE and MSE, POOL=2, epoch 5) it measures

1. **perceptual score** - replace the image (another row's, or the train-mean image) or the question (another row's) and see what the prediction loses;
2. **EMAP** - every one of 1,000 diverse test questions paired with every one of the 318 test frames; the additive "question + image" model is compared with the router;
3. **Integrated Gradients** per modality (image tokens vs question tokens) on 500 questions;
4. **[CLS] attention** per layer/head and its rollout (descriptive only);
5. **same question, different image** - how much of the true degradation varies with the image and how much of it the router reproduces (analysis only).

Enable **Internet + one GPU** and push `internvl2-5-2b-benchmark` **with `checkpoint/soft_bce` and `checkpoint/mse` committed** (`best.pt` and
`offline_test.npz` in each; `*.pt` is git-ignored, so use `git add -f`) before Cell 1. Attach as inputs: the all-splits projected cache and the
complete 24-layer last-query attention export. `CHECKPOINT_INPUT` defaults to the pulled `checkpoint/` folder (run2 checkpoints and the logits run2
saved on the test split); point it elsewhere to use a mounted dataset instead.

Cell 3 prepares the data with the run2 options (or, when the run2 prepared folder is mounted as a dataset, reads that instead; `PREPARED_DATA_INPUT`) and stops unless its content identity is the run2 one. Cell 4 loads each checkpoint and
**stops unless the logits it recomputes equal the saved run2 logits**; nothing is measured on a router that does not reproduce run2.
Every step is saved as `diag/<loss>/<step>.json` and is reused when the cell is rerun.
"""


def make_notebook():
    codes = [setup(), """
        # 2. Configuration. Artifact paths must point to unpacked directories.
        ROUTER_NLL = SOURCE/'router'/'router_nll.json'   # from the pulled branch
        PROMPT_ATTENTION_INPUT = '/kaggle/input/datasets/huynguyn12123/attention-internvl'   # as in run2
        PROJECTED_CACHE_INPUT = '/kaggle/input/datasets/huynguyn12123/internvl-cache-connector'   # as in run2
        TEST_CACHE_INPUT = ''
        MERGED_MODEL_INPUT = ''       # merged post-LoRA model (empty = reuse/create under OUTPUT)
        BASE_INPUT = ''
        PREPARED_INPUT = ''           # folder with train/val/test.jsonl (empty = pinned HF download)
        PREPARED_DATA_INPUT = 'auto'  # the run2 prepared folder (manifest.json, dataset.npz, embedding.npy, vocab.npy, pooled.npy, pooled.json) in a mounted
                                      # dataset: 'auto' = use the one mounted under /kaggle/input if there is one, else prepare; a path = that dataset;
                                      # '' = always prepare. With a prepared folder Cell 3 only checks it (the cache/attention/model inputs are unused).
        CHECKPOINT_INPUT = SOURCE/'checkpoint'   # <loss>/best.pt and <loss>/offline_test.npz of run2, from the pulled branch
        ACCEPT_CACHE_DIFFERENCE = True   # as in run2
        EMAP_QUESTIONS, IG_ROWS, ATTENTION_ROWS, PERCEPTUAL_SEEDS, IG_STEPS = 1000, 500, 1000, 5, 32
        OUTPUT = OUTPUT_ROOT
        missing = [str(Path(CHECKPOINT_INPUT)/l/n) for l in ('soft_bce', 'mse') for n in ('best.pt', 'offline_test.npz') if not (Path(CHECKPOINT_INPUT)/l/n).is_file()]
        if missing:
            raise FileNotFoundError('Missing (best.pt is git-ignored: commit it with `git add -f`): ' + ', '.join(missing))
        if not os.environ.get('HF_TOKEN'):
            try:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret('HF_TOKEN')
                if token: os.environ['HF_TOKEN'] = token
                del token
            except Exception:
                pass
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('A GPU is required.')
        print(dict(output=str(OUTPUT), emap_questions=EMAP_QUESTIONS, ig_rows=IG_ROWS, attention_rows=ATTENTION_ROWS, seeds=PERCEPTUAL_SEEDS,
                   ig_steps=IG_STEPS))
    """, """
        # 3. The run2 data (pooled features included), checked to be the run2 data: prepared here, or read from PREPARED_DATA_INPUT.
        import json
        from internvl_router_diag.runtime import find_prepared
        from internvl_router_diag.data import check_prepared
        PREPARED = find_prepared('/kaggle/input' if PREPARED_DATA_INPUT == 'auto' else PREPARED_DATA_INPUT, required=PREPARED_DATA_INPUT != 'auto') if PREPARED_DATA_INPUT else None
        if PREPARED is not None:
            print('using the mounted prepared data:', PREPARED)
            print(json.dumps(check_prepared(PREPARED), indent=1))
        else:
            from internvl_router_diag.runtime import prepare
            ROOT = prepare(OUTPUT, router_nll=ROUTER_NLL, prompt_attention_input=PROMPT_ATTENTION_INPUT, projected_cache_input=PROJECTED_CACHE_INPUT,
                           merged_model_input=MERGED_MODEL_INPUT, base_input=BASE_INPUT, prepared_input=PREPARED_INPUT, test_cache_input=TEST_CACHE_INPUT,
                           accept_cache_difference=ACCEPT_CACHE_DIFFERENCE, source_identity=SOURCE_IDENTITY)
            PREPARED = ROOT/'prepared'
            print(json.dumps(json.loads((ROOT/'diag_prepared.json').read_text()), indent=1))
    """, """
        # 4. Diagnostics for both checkpoints. Each loss starts with the logits gate (must reproduce run2), then runs the five measurements.
        from tqdm.auto import tqdm
        from internvl_router_diag.runtime import run_diagnostics
        bars = {}
        def progress(loss, step, done, total):
            if (loss, step) not in bars:
                bars[(loss, step)] = tqdm(total=total, desc=f'{loss} {step}', unit='row')
            bar = bars[(loss, step)]
            bar.update(done - bar.n)
            if done == total:
                bar.close()
        DIAG = run_diagnostics(OUTPUT, CHECKPOINT_INPUT, prepared=PREPARED, device='cuda', emap_questions=EMAP_QUESTIONS, ig_rows=IG_ROWS, attention_rows=ATTENTION_ROWS,
                               ig_steps=IG_STEPS, perceptual_seeds=PERCEPTUAL_SEEDS, progress=progress)
        print(DIAG)
    """, """
        # 5. Headline numbers, one row per checkpoint.
        import pandas as pd
        from internvl_router_diag.runtime import summary_table
        display(pd.DataFrame(summary_table(OUTPUT)).set_index('loss').T)
    """, """
        # 6. Every table: baselines, perceptual score, EMAP (+ variance split), Integrated Gradients, [CLS] attention, same-question pairs.
        import pandas as pd
        from internvl_router_diag.runtime import detail_tables
        for name, rows in detail_tables(OUTPUT).items():
            print(name)
            display(pd.DataFrame(rows))
    """, """
        # 7. ZIP the diagnostics (JSONs and the EMAP grids). Safe to run at any time.
        from internvl_router_diag.runtime import make_bundle
        from IPython.display import FileLink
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
    (ROOT / 'notebooks/kaggle_internvl_router_diag.ipynb').write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
