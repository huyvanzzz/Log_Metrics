"""Build the short layer-17 run from the original experiment's pinned code."""
import json
from textwrap import dedent

from build_internvl_router_layer17_notebook import ROOT, make_notebook, replace
from build_router_reference_experiment_notebook import experiment_overlay

OUTPUT = ROOT / 'notebooks/kaggle_router_layer17_train_four.ipynb'

INTRO = """
# Layer 17 · Train four routers from saved NLL

Enable **Internet + T4 ×2**. Attach four unpacked Kaggle inputs.

1. Original **layer-17 GT** folder with `router_nll.json` and `manifest.json`.
2. **Generation** folder with `router_nll.json`, `manifest.json` and `export.json` together.
3. [All-splits projected cache](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector).
4. [Official prompt attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl) for layer-17 selection.

Run All trains **GT and Generation × Soft BCE and MSE**. Both GPUs train in parallel per source.
Each router learns seven degradation values. All four use the same GT-stratified frame split (τ = 0.95),
5 epochs, batch 64, seed 42 and best validation MSE. Calibration targets mean K = 64.
The training run includes offline metrics and predicted K on the official test. It skips answer generation,
NLL measurement and the training oracle benchmark. Official downstream scoring is optional in the final cell.

To split sessions, set `SOURCES` to `('gt',)` or `('generation',)`. Keep both NLL datasets mounted.
Save the Kaggle output after each run. To resume, attach your own saved output and set `RESUME_ROOT`
to its unpacked `routers_layer17` directory containing `gt/` or `generation/`. Matching checkpoints
resume at epoch boundaries. A terminated session with no saved output cannot be recovered.
"""

CONFIG = """
# Blank inputs are auto-discovered. Use full paths if multiple datasets match.
GT_NLL = ''                # layer-17 GT router_nll.json
GENERATION_NLL = ''        # generation router_nll.json
PROJECTED_CACHE_INPUT = ''
PROMPT_ATTENTION_INPUT = ''
BASE_INPUT = ''
PREPARED_INPUT = ''
RESUME_ROOT = ''           # trusted previous output only
SOURCES = ('gt', 'generation')
TARGET_MEAN_K = 64
RUN_DOWNSTREAM = False     # optional, after all selected training has finished
BENCH_BATCH = 8
if not os.environ.get('HF_TOKEN'):
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret('HF_TOKEN')
        if token:
            os.environ['HF_TOKEN'] = token
    except Exception:
        pass
"""

INPUTS = """
import numpy as np
from internvl_benchmark.store import read_json, atomic_json
from internvl_router.labels import canonical_sha256
from internvl_router.config import ROUTER_NLL_SHA256, ROUTER_NLL_COUNT
from internvl_topk_benchmark.data import find_export

def resolve_nll(kind, explicit, root=Path('/kaggle/input')):
    paths = [Path(explicit)] if explicit else root.rglob('router_nll.json')
    matches = []
    for path in paths:
        manifest = path.with_name('manifest.json')
        if not path.is_file() or not manifest.is_file():
            continue
        info = read_json(manifest)
        policy = info.get('policy', {})
        if policy.get('target_layers') != [17] or policy.get('target_schema') != 'internvl-router-last-single-layer-v1':
            continue
        generated = policy.get('reference_source') == 'full_generation'
        if generated != (kind == 'generation'):
            continue
        if info['count'] != ROUTER_NLL_COUNT:
            raise ValueError(f'Unexpected row count in {manifest}')
        expected = ROUTER_NLL_SHA256
        if generated:
            export = path.with_name('export.json')
            if not export.is_file():
                raise FileNotFoundError(f'Missing generation checksum file {export}')
            expected = read_json(export)['sha256']
        if canonical_sha256(path) != expected:
            raise ValueError(f'NLL checksum mismatch for {path}')
        matches.append((path, policy))
    if len(matches) != 1:
        raise ValueError(f'Found {len(matches)} {kind} tables. Set {kind.upper()}_NLL to the correct router_nll.json')
    return matches[0]

gt, gt_policy = resolve_nll('gt', GT_NLL)
gen, gen_policy = resolve_nll('generation', GENERATION_NLL)
for key in ('subset_id', 'cache_id', 'model', 'targets_sha256', 'columns', 'position_policy'):
    if gen_policy[key] != gt_policy[key]:
        raise ValueError(f'GT and Generation differ in {key}')
tables = {'gt': gt, 'generation': gen}
if not SOURCES or len(set(SOURCES)) != len(SOURCES) or not set(SOURCES) <= tables.keys():
    raise ValueError('Choose gt and/or generation exactly once each')
print(tables)
PROMPT_ATTENTION_INPUT = str(find_export(PROMPT_ATTENTION_INPUT))
import torch
if torch.cuda.device_count() < 2:
    raise RuntimeError('Select T4 ×2 in Kaggle settings')
"""

HELPERS = """
import shutil
import pandas as pd
from IPython.display import display, FileLink
from internvl_router_reg import runtime as regression
from internvl_router_reg.config import LOSSES
from internvl_router.data import load_dataset
from internvl_router.stage import ensure_idle

# Preserve the original split and metadata. These thresholds come from the saved
# oracle summary at mean K=64. Regression targets use the entire NLL curve.
TAUS = __TAUS__
WORK = Path('/kaggle/tmp/layer17_train_four')
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
if RESUME_ROOT and not any((Path(RESUME_ROOT) / name / 'train').is_dir() for name in tables):
    raise ValueError('RESUME_ROOT must contain gt/train or generation/train')

def prepare_source(name, previous):
    root, saved = WORK / name, OUTPUT_ROOT / name
    root.mkdir(parents=True, exist_ok=True)
    saved.mkdir(parents=True, exist_ok=True)
    ensure_idle(root)
    # Only compact results and live epoch checkpoints go to Kaggle Output.
    train = saved / 'train'
    train.mkdir(exist_ok=True)
    if not (root / 'train').exists():
        (root / 'train').symlink_to(train, target_is_directory=True)
    if (root / 'train').resolve() != train.resolve():
        raise RuntimeError('Unexpected checkpoint destination')
    merged = ''
    if previous is not None:
        # Reuse the verified cache receipt, merged model and completed pooled file.
        # Upstream checks the cache signatures, frame order and pooled hashes again.
        merged = read_json(previous / 'execution.json')['model_dir']
        if not (root / 'cache_check.json').exists():
            shutil.copyfile(previous / 'cache_check.json', root / 'cache_check.json')
        dest = root / 'prepared'
        dest.mkdir(exist_ok=True)
        src = previous / 'prepared'
        if not (dest / 'pooled.npy').exists():
            os.link(src / 'pooled.npy', dest / 'pooled.npy')
        if os.path.samefile(src / 'pooled.npy', dest / 'pooled.npy'):
            shutil.copyfile(src / 'pooled.json', dest / 'pooled.json')
    run = regression.prepare(root, target_mean_k=TARGET_MEAN_K, router_nll=tables[name],
        split_reference=gt, tau=TAUS[name], prompt_attention_input=PROMPT_ATTENTION_INPUT,
        projected_cache_input=PROJECTED_CACHE_INPUT, accept_cache_difference=True,
        merged_model_input=merged, base_input=BASE_INPUT, prepared_input=PREPARED_INPUT,
        bench_batch=BENCH_BATCH, source_identity=SOURCE_IDENTITY)
    split = load_dataset(root / 'prepared', verify=True)['arrays']['split']
    split_file = OUTPUT_ROOT / 'split.json'
    if split_file.exists() and read_json(split_file) != split.tolist():
        raise ValueError('The QA split changed across sources')
    atomic_json(split_file, split.tolist())
    print(name, 'train / val / internal test', np.bincount(split))
    fingerprints = read_json(run)['identities']['train']
    if (saved / 'reg_run.json').exists() and read_json(saved / 'reg_run.json')['identities']['train'] != fingerprints:
        raise ValueError('Existing checkpoints have different inputs or training settings')
    if RESUME_ROOT:
        old = Path(RESUME_ROOT) / name / 'train'
        if old.is_dir() and read_json(old.parent / 'reg_run.json')['identities']['train'] != fingerprints:
            raise ValueError(f'Incompatible training settings, library versions or data under {old}')
        for loss in LOSSES:
            origin, dest = old / loss, train / loss
            if (origin / 'checkpoints/latest.pt').is_file() and not (dest / 'checkpoints/latest.pt').exists():
                if not (origin / 'checkpoints/best.pt').is_file():
                    raise ValueError(f'Missing best checkpoint under {origin}')
                # The training loop validates the full training fingerprint before resuming.
                shutil.copytree(origin, dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns('*.tmp'))
    for filename in ('reg_run.json', 'run.json', 'prepare_report.json'):
        shutil.copyfile(root / filename, saved / filename)
    return run

def train_source(name, previous):
    run = prepare_source(name, previous)
    root = run.parent
    print(regression.launch_train(run))
    regression.wait_train(run)
    saved = OUTPUT_ROOT / name
    for loss in LOSSES:
        folder = saved / 'train' / loss
        for file in ('checkpoints/best.pt', 'checkpoints/latest.pt', 'offline.json', 'official_logits.npy'):
            if not (folder / file).is_file():
                raise FileNotFoundError(folder / file)
    rows = regression.offline_report(run)
    shutil.copytree(root / 'report', saved / 'report', dirs_exist_ok=True)
    regression.finalize_train(run)
    for loss in LOSSES:
        shutil.copyfile(root / 'selection' / f'k_{loss}.npy', saved / f'k_{loss}.npy')
    display(pd.DataFrame(rows))
    print('Saved checkpoints and offline results:', saved)
    display(FileLink(shutil.make_archive(str(OUTPUT_ROOT.parent / name), 'zip', OUTPUT_ROOT, name)))
    return run
"""

TRAIN = """
runs = {}
for name in SOURCES:
    previous = next(iter(runs.values())).parent if runs else None
    runs[name] = train_source(name, previous)
"""

SUMMARY = """
comparison = []
for name in SOURCES:
    for loss in LOSSES:
        folder = OUTPUT_ROOT / name / 'train' / loss
        stats = read_json(folder / 'offline.json')
        test = stats['test']
        official = read_json(folder / 'lambda.json')
        comparison.append(dict(source=name, loss=loss, epoch=stats['best']['epoch'],
            val_mse=stats['val']['mse'], internal_test_mse=test['mse'],
            internal_deg_pct=test['router']['deg_pct'], internal_cvar95_pct=test['router']['cvar95_pct'],
            official_mean_k=official['mean_k'], reached=official['reached'], official_rows=official['rows']))
frame = pd.DataFrame(comparison)
frame.to_csv(OUTPUT_ROOT / 'training_comparison.csv', index=False)
display(frame)
archive = shutil.make_archive(str(OUTPUT_ROOT), 'zip', OUTPUT_ROOT.parent, OUTPUT_ROOT.name)
display(FileLink(archive))
"""

DOWNSTREAM = """
# Optional. Keep disabled for a short training-only session.
if RUN_DOWNSTREAM:
    if shutil.which('java') is None:
        subprocess.run(['apt-get', 'update', '-qq'], check=True)
        subprocess.run(['apt-get', 'install', '-y', '-qq', 'openjdk-17-jre-headless'], check=True)
    results = []
    for name, run in runs.items():
        regression.launch_benchmark(run)
        regression.wait_benchmark(run)
        rows = regression.benchmark_report(run, per_k=False)
        atomic_json(OUTPUT_ROOT / name / 'official_summary.json', rows)
        results.extend(dict(source=name, **row) for row in rows)
        pd.DataFrame(results).to_csv(OUTPUT_ROOT / 'official_comparison.csv', index=False)
    display(pd.DataFrame(results))
    display(FileLink(shutil.make_archive(str(OUTPUT_ROOT), 'zip', OUTPUT_ROOT.parent, OUTPUT_ROOT.name)))
"""


def build():
    patches = {k: v for k, v in experiment_overlay().items() if k.startswith('internvl_')}
    nb = make_notebook(patches)
    setup = ''.join(nb['cells'][1]['source'])
    setup = setup.split('if shutil.which("java") is None:')[0]
    setup = replace(setup, '/kaggle/working/internvl_router_layer17', '/kaggle/working/routers_layer17')
    setup = replace(setup, "'internvl_online_pruning', 'internvl_router')",
                    "'internvl_online_pruning', 'internvl_router', 'internvl_router_reg')")
    setup = replace(setup, "SOURCE/'internvl_router/requirements.txt'", "SOURCE/'internvl_router_reg/requirements.txt'")
    stats = json.loads((ROOT / 'docs/data-router-generation/oracle_summary.txt').read_text(encoding='utf-8'))
    helpers = HELPERS.replace('__TAUS__', repr({name: stats[name]['tau'] for name in ('gt', 'generation')}))
    nb['cells'] = []
    for i, code in enumerate((INTRO, setup, CONFIG, INPUTS, helpers, TRAIN, SUMMARY, DOWNSTREAM)):
        code = dedent(code).strip() + '\n'
        cell = dict(cell_type='markdown' if not i else 'code', id=f'train-four-{i}', metadata={},
                    source=code.splitlines(keepends=True))
        if i:
            compile(code, cell['id'], 'exec')
            cell.update(execution_count=None, outputs=[])
        nb['cells'].append(cell)
    return nb


if __name__ == '__main__':
    OUTPUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')

