"""Build the reproducible, output-free Kaggle notebook that exports the layer-17 attention of the 34,138 labelled router rows."""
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
                      "OUTPUT_ROOT = Path('/kaggle/working/internvl_router_attn_outputs')")
    header = _replace(header, "'internvl_router', 'internvl_router_reg')", "'internvl_router', 'internvl_router_reg', 'internvl_router_attn')")
    header = _replace(header, "SOURCE/'internvl_router_reg/requirements.txt'", "SOURCE/'internvl_router_attn/requirements.txt'")
    marker = '\nimport shutil\nif shutil.which("java") is None:'
    return header[:header.index(marker)] + '\n'


INTRO = """# InternVL after LoRA: layer-17 attention of the 34,138 labelled router rows

Measures, for every row of `router/router_nll.json`, the attention that the **last prompt query** pays to the 1,536 image tokens at decoder
layer **index 17** (mean over heads, no renormalisation), with the same code path as the official-test export (merged LoRA model in FP16, cached
projected features, native prompt, SDPA forward, post-RoPE attention rebuilt in FP32). Nothing is trained.

Enable **Internet + T4 x2** and push `internvl2-5-2b-benchmark` before Cell 1. Attach the all-splits projected cache and the complete 24-layer
last-query export of the official test (it gives the model identity and the reference for the check below).

1. Cell 3 validates everything once (labels are a layer-17 label set measured on the export's model/adapter) and writes the rows.
2. Cells 4-6: **verification.** 256 official-test rows are measured here and compared with the export (top-64 overlap, relative L1). The same run
   times one GPU. The export only starts when this passed; the thresholds are in `verify.json` and can be given to `verify_report`.
3. Cells 7-8: the export, both GPUs, resumable (rerun the wait cell to reconnect).
4. Cell 9: `attention/` (`attention.npy` [34138, 1536] float32 in table order, `samples.jsonl`, `metadata.json`, `manifest.json`) and a ZIP.
"""


def make_notebook():
    codes = [setup(), """
        # 2. Configuration. Artifact paths must point to unpacked directories.
        ROUTER_NLL = SOURCE/'router'/'router_nll.json'   # from the pulled branch
        PROMPT_ATTENTION_INPUT = '/kaggle/input/datasets/huynguyn12123/attention-internvl'   # complete 24-layer last-query export of the test
        PROJECTED_CACHE_INPUT = '/kaggle/input/datasets/huynguyn12123/internvl-cache-connector'   # all-splits projected cache
        TEST_CACHE_INPUT = ''
        MERGED_MODEL_INPUT = ''       # merged post-LoRA model (empty = reuse/create under OUTPUT)
        BASE_INPUT = ''
        PREPARED_INPUT = ''           # folder with test.jsonl (empty = pinned HF download)
        ACCEPT_CACHE_DIFFERENCE = True   # the export was measured on the test-only cache (as for the router run)
        VERIFY_COUNT, BATCH_SIZE = 256, 16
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
            raise RuntimeError('Two GPUs are required for the export (the verification uses one).')
        print(dict(output=str(OUTPUT), verify_count=VERIFY_COUNT, batch_size=BATCH_SIZE))
    """, """
        # 3. Prepare: validate the inputs once, write the labelled rows, the official-test rows to re-measure and their expected attention.
        from internvl_router_attn.runtime import prepare
        import json
        RUN_CONFIG = prepare(OUTPUT, router_nll=ROUTER_NLL, prompt_attention_input=PROMPT_ATTENTION_INPUT, projected_cache_input=PROJECTED_CACHE_INPUT,
                             merged_model_input=MERGED_MODEL_INPUT, base_input=BASE_INPUT, prepared_input=PREPARED_INPUT, test_cache_input=TEST_CACHE_INPUT,
                             accept_cache_difference=ACCEPT_CACHE_DIFFERENCE, verify_count=VERIFY_COUNT, batch_size=BATCH_SIZE,
                             source_identity=SOURCE_IDENTITY)
        run = json.loads(RUN_CONFIG.read_text())
        print(json.dumps(dict(counts=run['counts'], source={k: v for k, v in run['source'].items() if k != 'model'}), indent=1))
    """, """
        # 4. Verification launch (GPU0): the official-test rows measured with this package's code.
        from internvl_router_attn.runtime import launch_verify, wait_verify, verify_report
        print(launch_verify(RUN_CONFIG))
    """, """
        # 5. Verification wait (rerun to reconnect).
        wait_verify(RUN_CONFIG)
    """, """
        # 6. Verification result and the timing pilot. The export cell refuses to start unless `passed` is true.
        import json
        report = verify_report(RUN_CONFIG)
        print(json.dumps(report, indent=1))
    """, """
        # 7. Export launch: both GPUs, each its half of the 34,138 rows.
        from internvl_router_attn.runtime import launch_export, wait_export, finalize, make_bundle
        print(launch_export(RUN_CONFIG))
    """, """
        # 8. Export wait (rerun to reconnect).
        wait_export(RUN_CONFIG)
    """, """
        # 9. Assemble attention/ , check it and ZIP it. Safe to run again.
        import numpy as np
        from IPython.display import FileLink
        result = finalize(RUN_CONFIG)
        print(result.path, result.array.shape, result.array.dtype)
        mass = np.asarray(result.array[:2048]).sum(1)
        print('attention mass on the image tokens, first 2048 rows: min %.4f mean %.4f max %.4f' % (mass.min(), mass.mean(), mass.max()))
        archive = make_bundle(RUN_CONFIG)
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
    (ROOT / 'notebooks/kaggle_internvl_router_attn.ipynb').write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
