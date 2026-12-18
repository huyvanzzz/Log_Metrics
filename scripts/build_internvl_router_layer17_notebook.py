"""Build the Kaggle layer-17 router notebook from a pinned benchmark pipeline."""

import hashlib
import json
from pathlib import Path
import subprocess
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]
REVISION = "cc60b773698c4d95705acb7632256f105105967a"
NLL_SHA256 = "f42fe1da02971f0d5ddd873c39914ca200c8a8721a35a56b27f0ed869cf14d0a"


def benchmark(path):
    return subprocess.check_output([
        "git", "-c", f"safe.directory={ROOT.as_posix()}", "-C", str(ROOT), "show", f"{REVISION}:{path}",
    ]).decode("utf-8").replace("\r\n", "\n")


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Pinned benchmark source changed: {old[:80]}")
    return source.replace(old, new)


def layer17_prompt():
    source = benchmark("internvl_sum24/data.py")
    start, end = source.index("def sum_layers("), source.index("class SumReader:")
    source = source[:start] + source[end:]
    source = source.replace("SumReader", "Layer17Reader").replace("validate_sum", "validate_layer17")
    for old, new in (
        ("from .config import PROMPT_SCHEMA,TEST_COUNT,VISUAL_TOKENS",
         "from internvl_sum24.config import TEST_COUNT,VISUAL_TOKENS\n\nPROMPT_SCHEMA='internvl-router-last-layer17-test-v1'"),
        ("24+24e-5", "1.0001"),
        ("sum24 scores with mass at most24", "layer-17 probabilities with mass at most 1"),
        ("Not a complete sum24 prompt export", "Not a complete layer-17 prompt export"),
        ("self.metadata.get('layer_reduction')!='sum' or self.metadata.get('layers')!=list(range(24))",
         "self.metadata.get('layer_reduction')!='select' or self.metadata.get('layers')!=[17]"),
        ("desc='Validate sum24'", "desc='Validate layer 17'"),
        ("layer_reduction='sum',layers=list(range(24)),accumulator='float64_then_float32'",
         "layer_reduction='select',layers=[17]"),
        ("            for start in tqdm(range(0,len(out),128),desc='Sum24 CPU reduction',unit='block'):\n"
         "                out[start:start+128]=sum_layers(reader.array[start:start+128])",
         "            axis=reader.metadata['layer_ids'].index(17)\n"
         "            for start in tqdm(range(0,len(out),128),desc='Extract layer 17',unit='block'):\n"
         "                out[start:start+128]=reader.array[start:start+128,axis,:]"),
        ("InternVL sum24: sum of mean-head last-native-prompt-query visual attention at layers0-23.\\n"
         "FP32 [sample,1536], no image/layer renormalization; scores are not probabilities.\\n",
         "InternVL layer 17: mean-head last-native-prompt-query visual attention at layer index 17.\\n"
         "FP32 [sample,1536], no image-only renormalization.\\n"),
    ):
        source = replace(source, old, new)
    return source


def overlay():
    config = benchmark("internvl_router/config.py")
    config = replace(config, "a02febe4026f9e5cc67c2b6af4b3efffdd579c3315e40d8eddc8319073d8ab45", NLL_SHA256)
    config = replace(config, "not 0 < tau < 1", "not 0 < tau <= 1")
    config = replace(config, "TAU must be a number in (0, 1)", "TAU must be a number in (0, 1]")
    prepare = benchmark("internvl_router/prepare.py")
    prepare = replace(prepare, "from internvl_sum24.data import SumReader, prepare_prompt",
                      "from .layer17_prompt import Layer17Reader, prepare_prompt")
    prepare = replace(prepare, "reader = SumReader(root / 'prompt')", "reader = Layer17Reader(root / 'prompt')")
    prepare = replace(prepare, "    policy = manifest['policy']['model']",
                      "    nll_policy = manifest['policy']\n"
                      "    if (nll_policy.get('target_schema') != 'internvl-router-last-single-layer-v1'\n"
                      "            or nll_policy.get('target_layers') != [17]):\n"
                      "        raise ValueError('Attach the layer-17 NLL manifest next to router_nll.json')\n"
                      "    policy = nll_policy['model']")
    prepare = replace(prepare, "    check_label_source(manifest, measurement)\n",
                      "    check_label_source(manifest, measurement)\n"
                      "    cache_fields = ('model_identity', 'shape', 'camera_order', 'index_sha256', 'payload_sha256')\n"
                      "    if identity({name: cache['manifest'][name] for name in cache_fields}) != manifest['policy']['cache_id']:\n"
                      "        raise ValueError('The all-splits cache differs from the one used to measure layer-17 train NLL')\n")
    prepare = prepare.replace("Sum24", "layer-17")
    runtime = benchmark("internvl_router/runtime.py")
    runtime = replace(runtime, "from internvl_sum24.data import SumReader", "from .layer17_prompt import Layer17Reader")
    runtime = replace(runtime, "SumReader(root / 'prompt')", "Layer17Reader(root / 'prompt')")
    selection = benchmark("internvl_router/selection.py").replace("Sum24", "layer-17")
    selection = selection.replace("internvl_sum24.data", ".layer17_prompt").replace("validate_sum", "validate_layer17")
    return {f"internvl_router/{filename}.py": source for filename, source in {
        "config": config, "prepare": prepare, "runtime": runtime, "selection": selection,
        "layer17_prompt": layer17_prompt(),
    }.items()}


def make_notebook(patches=None):
    notebook = json.loads(benchmark("notebooks/kaggle_internvl_router.ipynb"))
    patches = overlay() if patches is None else patches
    overlay_id = hashlib.sha256(json.dumps(patches, sort_keys=True).encode()).hexdigest()[:12]
    for name, source in patches.items():
        compile(source, name, "exec")

    def set_cell(index, source):
        if index:
            compile(source, f"cell {index}", "exec")
        notebook["cells"][index]["source"] = source.splitlines(keepends=True)

    def cell(index):
        return "".join(notebook["cells"][index]["source"])

    set_cell(0, dedent("""\
        # InternVL Router · Last-prompt layer 17

        Enable **Internet + GPU T4 ×2**. Attach these unpacked inputs:

        - The layer-17 train `router_nll.json` and its sibling `manifest.json` from the NLL notebook.
        - The same **all-splits projected cache** used to measure train NLL.
        - The **full official-test native prompt attention export**, with `attention.npy`, `samples.jsonl`, `metadata.json`, `manifest.json` and `README.md`. The notebook extracts layer index 17 for all 16,817 test QA.

        The default follows the benchmark's legacy test-only export setup. A different cache fingerprint is accepted and recorded when the remaining compatibility checks pass. Set `TEST_CACHE_INPUT` to the export's original cache to require a frame-by-frame comparison, or set `ACCEPT_CACHE_DIFFERENCE = False` to require a matching cache fingerprint when no test-only cache is provided.

        Set `TAU` in Cell 2 and run all cells. The default is 0.95. Each τ has its own output directory. The notebook trains CORN and ordinal BCE in parallel, predicts one K per test QA, uses the layer-17 ranking to select the visual tokens, then scores generated answers and bundles reports and checkpoints. Test NLL is unnecessary.
        """))
    setup = cell(1).replace("# 1. Push source first. Keep Kaggle's CUDA Torch/torchvision.",
                            "# 1. Prepare isolated pinned benchmark code. Keep Kaggle's CUDA Torch/torchvision.")
    setup = replace(setup, "SOURCE = Path('/kaggle/working/visualize-internvl-source')",
                    f"SOURCE = Path('/kaggle/tmp/router-layer17-{overlay_id}')")
    setup = replace(setup, "OUTPUT_ROOT = Path('/kaggle/working/internvl_router_outputs')",
                    "OUTPUT_ROOT = Path('/kaggle/working/internvl_router_layer17')")
    setup = replace(setup, "SOURCE_IDENTITY = sync_source(SOURCE_REPOSITORY, SOURCE_BRANCH, SOURCE, packages=PACKAGES)",
                    dedent(f"""\
                    SOURCE_REVISION = {REVISION!r}
                    if not (SOURCE / '.git').is_dir():
                        SOURCE.parent.mkdir(parents=True, exist_ok=True)
                        subprocess.run(['git', 'clone', '--no-checkout', '--filter=blob:none', '--single-branch',
                                        '--branch', SOURCE_BRANCH, SOURCE_REPOSITORY, str(SOURCE)], check=True)
                        subprocess.run(['git', '-C', str(SOURCE), 'checkout', '--detach', SOURCE_REVISION], check=True)
                    head = subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True).strip()
                    if head != SOURCE_REVISION:
                        raise RuntimeError('Pinned benchmark checkout differs')
                    for filename, contents in {patches!r}.items():
                        path = SOURCE / filename
                        if not path.exists() or path.read_text(encoding='utf-8') != contents:
                            path.write_text(contents, encoding='utf-8')
                    SOURCE_IDENTITY = dict(commit=SOURCE_REVISION, layer17_overlay={overlay_id!r})"""))
    set_cell(1, setup)
    config = cell(2)
    config = replace(config, "ROUTER_NLL = SOURCE/'router'/'router_nll.json'   # from the pulled branch",
                     "ROUTER_NLL = ''              # auto-detect the attached router_nll.json or set its full path")
    config = replace(config, "last-prompt-query attention export (Sum24 input)", "complete official-test native prompt attention export")
    config = config.replace("test-only cache the Sum24 export", "test-only cache the official-test export")
    start = config.index("# The export was measured")
    end = config.index("RUN_MODE", start)
    config = config[:start] + (
        "ACCEPT_CACHE_DIFFERENCE = True  # benchmark default for the legacy test-only prompt export\n"
        "# Setting TEST_CACHE_INPUT always requires a successful test-frame comparison.\n"
    ) + config[end:]
    config = replace(config, "OUTPUT = OUTPUT_ROOT", "OUTPUT = OUTPUT_ROOT / f'tau_{float(TAU)}'")
    set_cell(2, config)
    prepare = cell(3)
    prepare = replace(prepare, "from internvl_router.runtime import prepare\n",
                      "from internvl_router.runtime import prepare\n"
                      "if ROUTER_NLL:\n"
                      "    nll_input = Path(ROUTER_NLL)\n"
                      "else:\n"
                      "    matches = [p for p in Path('/kaggle/input').rglob('router_nll.json')\n"
                      "               if (p.parent / 'manifest.json').is_file()]\n"
                      "    if len(matches) != 1:\n"
                      "        raise ValueError('Set ROUTER_NLL to the layer-17 JSON with a sibling manifest.json')\n"
                      "    nll_input = matches[0]\n")
    prepare = replace(prepare, "router_nll=ROUTER_NLL", "router_nll=nll_input")
    prepare = replace(prepare, "accept_cache_difference=ACCEPT_CACHE_DIFFERENCE, test_cache_input=TEST_CACHE_INPUT)",
                      "accept_cache_difference=ACCEPT_CACHE_DIFFERENCE and not TEST_CACHE_INPUT,\n"
                      "    test_cache_input=TEST_CACHE_INPUT)")
    set_cell(3, prepare)
    set_cell(5, cell(5).replace("Sum24 selection", "layer-17 selection"))
    return notebook


if __name__ == "__main__":
    path = ROOT / "notebooks/kaggle_internvl_router_layer17.ipynb"
    path.write_text(json.dumps(make_notebook(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
