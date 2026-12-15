"""Build with python scripts/build_router_global_notebook.py from a clone containing REV."""
import ast
import inspect
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REV = '442588ee93878b7b036638783e7fd37b5f547aa0'
OUTPUT = ROOT / 'notebooks/kaggle_router_global_budget64.ipynb'


def adapt_prepare(source):
    """Adapt the pinned preparation module, preserving the upstream data and split checks."""
    source = source.replace('validate_tau, validate_threshold)',
                            'validate_threshold)\nfrom .global_allocation import allocate, validate_budget')
    source = source.replace("tau=DEFAULTS['tau']", 'budget=64')
    source = source.replace('tau, pool, decode_threshold = validate_tau(tau)',
                            'budget, pool, decode_threshold = validate_budget(budget)')
    source = source.replace('tau=tau', "label_method='global_allocation', budget=budget")
    source = source.replace('classes = label_io.first_pass_labels(delta, tau)',
                            'classes, allocation = allocate(delta, budget, K_VALUES)')
    source = source.replace('failures=float(label_io.failure_mask(delta, tau).mean()),', '**allocation,')
    if 'tau' in source or source.count("label_method='global_allocation'") != 3:
        raise RuntimeError('Unexpected InternVL preparation source')
    compile(source, 'prepare.py', 'exec')
    return source


def upstream(path):
    return subprocess.check_output(['git', '-c', f'safe.directory={ROOT.as_posix()}',
                                    'show', f'{REV}:{path}'], cwd=ROOT).decode('utf-8')


SYNC = """
    # Read the pinned revision into a dedicated temporary checkout on Kaggle.
    if not (directory / '.git').is_dir():
        directory.mkdir(parents=True, exist_ok=True)
        git('init')
        git('remote', 'add', 'origin', repository)
    if git('remote', 'get-url', 'origin') != repository:
        raise RuntimeError('Unexpected InternVL repository')
    if not (directory / 'internvl_router/prepare.py').exists():
        git('fetch', '--depth=1', 'origin', REVISION)
        git('checkout', '--detach', REVISION)
    if git('rev-parse', 'HEAD') != REVISION:
        raise RuntimeError('Unexpected InternVL checkout')
    router = directory / 'internvl_router'
    original = git('show', 'HEAD:internvl_router/prepare.py') + '\\n'
    (router / 'prepare.py').write_text(adapt_prepare(original), encoding='utf-8')
    (router / 'global_allocation.py').write_text(ALLOCATION_SOURCE, encoding='utf-8')
"""

INTRO = """# InternVL · Global Allocation · 64 visual tokens/QA

Enable **Internet + T4 ×2**. Attach the **all-splits projected cache** and **Sum24 last-prompt-query
attention export**. The pinned InternVL checkout includes the measured NLL table and manifest.
Set input paths in Cell 2 if auto-discovery is ambiguous.

Cell 3 allocates up to **64 × 34,138** tokens across the measured train subset before the original
80/10/10 frame split. For each QA, maximize capped confidence `exp(-max(ΔNLL, 0))` minus a shared
token price times K. Binary search finds a feasible price, then profitable upgrades use spare tokens.
Check `oracle_mean_k`, `histogram` (K = 8, 16, 32, 64, 128, 256, 512) and `mean_degradation`.

Train CORN and ordinal BCE for 5 epochs, selecting by validation MAE. Both routers predict K from
images and questions on all 16,817 official test examples. **Test Mean K can differ from 64.**
Cell 8 reports actual usage and generation metrics. Cell 9 bundles results and checkpoints.
"""


def build():
    nb = json.loads(upstream('notebooks/kaggle_internvl_router.ipynb'))
    adapt_prepare(upstream('internvl_router/prepare.py'))
    allocation = (ROOT / 'scripts/router_global_allocation.py').read_text(encoding='utf-8')
    cells = [''.join(c['source']) for c in nb['cells']]
    cells[0] = INTRO
    setup = cells[1].replace('# 1. Push source first.', '# 1. Load pinned InternVL and global allocation.')
    setup = setup.replace("SOURCE_BRANCH = 'internvl2-5-2b-benchmark'", f"REVISION = '{REV}'")
    setup = setup.replace('/kaggle/working/visualize-internvl-source', f'/tmp/router-global-{REV}')
    setup = setup.replace('internvl_router_outputs', 'internvl_router_global_outputs')
    start = setup.index('def sync_source(')
    embedded = f"{inspect.getsource(adapt_prepare)}\nALLOCATION_SOURCE = r'''\n{allocation}'''\n\n"
    setup = (setup[:start] + embedded + setup[start:setup.index('    if directory.exists():', start)] +
             SYNC + setup[setup.index('    # Keep the historical'):])
    cells[1] = setup.replace('repository, branch, directory', 'repository, directory').replace('SOURCE_BRANCH, ', '')
    cells[2] = cells[2].replace('TAU = 0.95', 'BUDGET = 64  # mean visual tokens per QA for label generation')
    for i in (2, 3):
        cells[i] = cells[i].replace('tau=TAU', 'budget=BUDGET')
    cells[2] = cells[2].replace('OUTPUT = OUTPUT_ROOT', "OUTPUT = OUTPUT_ROOT / f'budget_{BUDGET}'")
    for i, (cell, source) in enumerate(zip(nb['cells'], cells)):
        if i:
            ast.parse(source)
        cell['id'] = f'router-global-{i}'
        cell['source'] = source.splitlines(keepends=True)
    return nb


if __name__ == '__main__':
    OUTPUT.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
