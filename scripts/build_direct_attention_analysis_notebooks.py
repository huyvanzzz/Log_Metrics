"""Generate independent direct-attention visualization and localization notebooks."""
import ast
import json
from pathlib import Path
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def _setup(localization=False):
    package = 'smolvlm_localization_layers' if localization else 'smolvlm_direct_attention_analysis'
    output = 'smolvlm_localization_indices17_22_outputs' if localization else 'smolvlm_direct_attention_index17_outputs'
    header = f"""# 1. Push the implementation first; sync before importing project packages.
import os
from pathlib import Path
SOURCE_REPOSITORY = 'https://github.com/huyvanzzz/Log_Metrics.git'
SOURCE_BRANCH = 'smolvlm-attention'
SOURCE = Path('/kaggle/working/visualize-github-source')
OUTPUT = Path('/kaggle/working/{output}')
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
"""
    helper = (ROOT/'scripts/kaggle_source_setup.py').read_text(encoding='utf-8').strip()
    tail = f"""
ensure_no_workers([OUTPUT])
PACKAGES = ('{package}', 'smolvlm_probing', 'smolvlm_attention', 'smolvlm_inference')
IDENTITY = sync_source(SOURCE_REPOSITORY, SOURCE_BRANCH, SOURCE, packages=PACKAGES)
SOURCE_COMMIT, SOURCE_SHA256 = IDENTITY['commit'], IDENTITY['sha256']
activate_source(SOURCE, packages=PACKAGES)
"""
    if localization:
        tail += """RUN_MODE = 'auto'  # auto, measure, resume, plot
from smolvlm_localization_layers.runtime import resolve_run_mode
BOOT_MODE = resolve_run_mode(OUTPUT, RUN_MODE)
if BOOT_MODE != 'plot':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--only-binary=tokenizers',
                    '-r', str(SOURCE/'smolvlm_probing/requirements.txt')], check=True)
    import transformers, tokenizers
    if transformers.__version__ != '4.46.3' or tokenizers.__version__ != '0.20.4':
        raise RuntimeError('Restart the kernel after installing dependencies, then rerun cell 1.')
else:
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'numpy', 'matplotlib', 'tqdm', 'filelock'], check=True)
RUN_CONFIG = OUTPUT/'localization_run.json'
print(dict(source_commit=SOURCE_COMMIT, mode=BOOT_MODE, output=str(OUTPUT), layer_indices=[17,22]))
"""
    else:
        tail += """subprocess.run([sys.executable, '-m', 'pip', 'install', 'numpy', 'matplotlib', 'tqdm', 'filelock'], check=True)
print(dict(source_commit=SOURCE_COMMIT, output=str(OUTPUT), layer_index=17, device='CPU'))
"""
    return header+'\n'+helper+'\n'+tail


def _notebook(title, sources):
    cells = [dict(cell_type='markdown', id='analysis-intro', metadata={}, source=title.splitlines(keepends=True))]
    for i, source in enumerate(sources, 1):
        source = textwrap.dedent(source)
        ast.parse(source)
        cells.append(dict(cell_type='code', id=f'analysis-{i}', metadata={}, execution_count=None,
                          outputs=[], source=source.splitlines(keepends=True)))
    return dict(cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                language_info=dict(name='python', version='3.11')), nbformat=4, nbformat_minor=5)


def make_notebooks():
    visualization = _notebook('''# Direct prompt attention: index 17 (layer 18)

CPU-only. Attach the complete extracted **direct** prompt-attention export
`[16817,30,384]`. No model, features, images or GPU inference are loaded.
Each test question has equal weight. The query is the last valid native prompt
token, not the generated object phrase used by localization.
Run all three code cells. Outputs: 384-token curve, six 8x8 heatmaps and histogram
of the 384 dataset-mean values; PNG/PDF, numeric mean, provenance and a small ZIP.
''', [_setup(), """# 2. Point to the directory containing attention.npy, samples.jsonl and metadata.json.
ATTENTION_INPUT = '/kaggle/input/your-direct-attention-export'
print(dict(attention_input=ATTENTION_INPUT, expected_shape=[16817,30,384], layer_index=17))
""", """# 3. Validate, aggregate in chunks, render and package. Source export remains read-only.
from smolvlm_direct_attention_analysis.visualization import visualize_export
RESULT = visualize_export(ATTENTION_INPUT, OUTPUT)
print(RESULT)
from IPython.display import FileLink, display
for path in sorted(OUTPUT.glob('*.zip')):
    display(FileLink(str(path)))
"""])
    localization = _notebook('''# Direct object localization: indices 17 and 22 (layers 18 and 23)

Enable Internet and two GPUs; attach the existing raw feature cache.
Keep the original 2,581-question baseline, greedy max 64 new tokens, FP32,
Front-to-Back cameras, initial batch 16/GPU and the original OOM-halving policy.
Localization replays actual generated IDs and averages object-phrase query tokens
and heads separately at each index. It does not use last-prompt-query attention.
Both fixed partitions (749/652 targets) retain the original eligibility audit.
No causal perturbation, pruning, QA benchmark or best-layer example selection.
For new/resumed measurements run all cells. To redraw complete results use cell 1
and the last cell only (plot mode); no model/cache download is needed for redraw.
Keep the entire output directory for interrupted measurement resume.
''', [_setup(True), """# 2. Existing mounted inputs; otherwise the original pinned resolution policy applies.
CACHE_INPUT = ''
PREPARED_INPUT = None
from smolvlm_localization_layers.runtime import prepare_run, launch_stage, wait_stage
if BOOT_MODE != 'plot':
    RUN_CONFIG = prepare_run(OUTPUT, mode=BOOT_MODE, cache_input_dir=CACHE_INPUT,
                             prepared_dir=PREPARED_INPUT, source_commit=SOURCE_COMMIT,
                             source_sha256=SOURCE_SHA256)
print(RUN_CONFIG)
""", """# 3. Native scoring/generation checks, with singleton localization layers; no causal ablation.
if BOOT_MODE != 'plot':
    launch_stage(RUN_CONFIG, 'preflight')
    wait_stage(RUN_CONFIG, 'preflight')
""", """# 4. Generate original baseline responses and collect singleton phrase-attention maps.
if BOOT_MODE != 'plot':
    launch_stage(RUN_CONFIG, 'baseline')
    wait_stage(RUN_CONFIG, 'baseline')
""", """# 5. Localization accuracy; exact same eligible targets for both layers.
if BOOT_MODE != 'plot':
    launch_stage(RUN_CONFIG, 'localization')
    wait_stage(RUN_CONFIG, 'localization')
""", """# 6. CPU-only redraw and small ZIP; no model, raw images or feature-cache scan.
from smolvlm_localization_layers.runtime import load_results
from smolvlm_localization_layers.report import render_results
RESULTS = load_results(RUN_CONFIG, plot_source_commit=SOURCE_COMMIT, plot_source_sha256=SOURCE_SHA256)
REPORT = render_results(RESULTS, OUTPUT)
print(RESULTS['summary'])
print(REPORT)
from IPython.display import FileLink, display
for path in sorted(OUTPUT.glob('*.zip')):
    display(FileLink(str(path)))
"""])
    return {'kaggle_smolvlm_direct_attention_index17_visualization.ipynb': visualization,
            'kaggle_smolvlm_localization_indices17_22.ipynb': localization}


def build():
    for name, notebook in make_notebooks().items():
        (ROOT/'notebooks'/name).write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n', encoding='utf-8')


if __name__ == '__main__':
    build()
