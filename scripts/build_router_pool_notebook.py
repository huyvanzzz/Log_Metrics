"""Build one layer-17 router notebook that differs from the four-router run only in how the router's visual input is pooled.

POOL and POOL_REDUCE are set at the top of the notebook. Each camera's 16x16 projected tokens are reduced to
(16/POOL)^2 cells by the mean or max over each POOL x POOL block. Output and scratch folders are named after that
setting. POOL=2 mean is the Generation run of kaggle_router_layer17_train_four.ipynb. The pinned code, Generation
targets, recipe, mean K = 64 calibration and the layer-17 token ranking are the same as that run.

The GT NLL table is not needed. The four-router run used it only to stratify the frame split. That split is embedded
(from the attention ablation's reference.py) and the pinned prepare step rebuilds the same frames, time chunks and
split identity from it.

Max pooling is patched into the pinned internvl_router/pooled.py. Mean pooling keeps the original pooled identity, and a
max-pooled run records its reduction in the pooled receipt and run policy, so mean and max files or checkpoints are
never mixed on resume.
"""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import zlib

import numpy as np

from build_internvl_router_layer17_notebook import benchmark, make_notebook, replace
from build_router_reference_experiment_notebook import experiment_overlay

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'notebooks/kaggle_router_layer17_train_four.ipynb'
OUTPUT = ROOT / 'notebooks/kaggle_router_layer17_pool.ipynb'
# POOL=1 would put about 24 GB of pooled frames on one 16 GB T4, so it is not offered.
POOLS = (2, 4, 8, 16)
REDUCTIONS = ('mean', 'max')
DEFAULT = (4, 'max')
# Commit that saved the four-router split in internvl_router_attention_ablation/reference.py.
SPLIT_REVISION = 'fdca222f50cefe6b3ce2ecca211300b20f8bf079'
SPLIT_COUNTS = [27313, 3412, 3413]

INTRO = """
# Layer 17 · Router with mean or max pooled visual input

Enable **Internet + T4 ×2**. Attach three unpacked Kaggle inputs.

1. **Generation** folder with `router_nll.json`, `manifest.json` and `export.json` together.
2. [All-splits projected cache](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector).
3. [Official prompt attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl) for layer-17 selection.

**Set `POOL` and `POOL_REDUCE` at the top of Cell 1, then Run All.** One session trains one setting.

| POOL | Cells per camera | Router visual tokens |
|---:|---:|---:|
| 2 | 8×8 | 384 |
| 4 | 4×4 | 96 |
| 8 | 2×2 | 24 |
| 16 | 1×1 | 6 |

`POOL_REDUCE` takes the `'mean'` or `'max'` of every POOL×POOL block. POOL=2 mean is the Generation run of the
four-router notebook, so it serves as the baseline. Output goes to `routers_layer17_pool{POOL}_{POOL_REDUCE}`, so
settings never overwrite each other.

The GT NLL table is not needed. The notebook embeds the frame split of the four-router run and checks
that every frame and time chunk falls in one split.

Only the router's visual input differs from that run. The pinned code, split, Generation targets, 5 epochs, batch 64,
seed 42, best validation MSE, mean K = 64 calibration and the layer-17 token ranking stay the same.
Soft BCE trains on GPU 0 and MSE on GPU 1.

Compare `training_comparison.csv` across settings. Set `RUN_DOWNSTREAM = True` to also generate and score answers
on the official test.

To resume, keep the same POOL and POOL_REDUCE, attach your own saved output and set `RESUME_ROOT` to its unpacked
`routers_layer17_pool{POOL}_{POOL_REDUCE}` directory containing `generation/`. Checkpoints of another pooling are rejected.
"""


def settings_code(pool, reduce):
    """Lines placed at the top of Cell 1, before the output folder is named."""
    return (
        "# Router visual pooling. Change only these two lines between runs.\n"
        f"POOL = {pool}             # 2, 4, 8 or 16: 16x16 -> (16/POOL)x(16/POOL) cells per camera\n"
        f"POOL_REDUCE = {reduce!r}   # 'mean' or 'max' over each POOL x POOL block\n"
        f"if POOL not in {POOLS} or POOL_REDUCE not in {REDUCTIONS}:\n"
        "    raise ValueError('Choose POOL in 2, 4, 8, 16 and POOL_REDUCE in mean, max')\n"
        "RUN_NAME = f'pool{POOL}_{POOL_REDUCE}'\n"
        "if RUN_NAME == 'pool2_mean':\n"
        "    print('POOL=2 mean repeats the Generation run of the four-router notebook (baseline check).')\n"
    )


# ---- pinned code patches -------------------------------------------------------------------------------------------

POOLED_PATCHES = (
    ("def pool_frame(frame, pool):\n",
     "def pool_frame(frame, pool, reduce='mean'):\n"),
    ("    side = GRID // pool\n"
     "    grid = frame.astype(np.float32).reshape(CAMERAS, side, pool, side, pool, 2048)\n"
     "    return grid.mean(axis=(2, 4)).reshape(CAMERAS, side * side, 2048).astype(np.float16)\n",
     "    if reduce not in ('mean', 'max'):\n"
     "        raise ValueError('Pool reduction must be mean or max')\n"
     "    side = GRID // pool\n"
     "    grid = frame.astype(np.float32).reshape(CAMERAS, side, pool, side, pool, 2048)\n"
     "    value = grid.mean(axis=(2, 4)) if reduce == 'mean' else grid.max(axis=(2, 4))\n"
     "    return value.reshape(CAMERAS, side * side, 2048).astype(np.float16)\n"),
    ("def build_pooled(output, reader, feature_indices, frame_keys, pool, *, chunk=64, progress=None):\n",
     "def build_pooled(output, reader, feature_indices, frame_keys, pool, *, chunk=64, progress=None, reduce='mean'):\n"),
    ("                    source_fingerprint=reader.manifest.get('fingerprint') or reader.manifest.get('payload_sha256'))\n",
     "                    source_fingerprint=reader.manifest.get('fingerprint') or reader.manifest.get('payload_sha256'))\n"
     "    if reduce != 'mean':\n"
     "        # Mean keeps the original identity; any other reduction is recorded so receipts never match across them.\n"
     "        identity['reduce'] = reduce\n"),
    ("            value = pool_frame(reader[int(feature_indices[i])], pool)\n",
     "            value = pool_frame(reader[int(feature_indices[i])], pool, reduce)\n"),
    ("def verify_pooled(output, *, expected_pool=None):\n",
     "def verify_pooled(output, *, expected_pool=None, expected_reduce=None):\n"),
    ("        raise ValueError('Pooled factor differs')\n",
     "        raise ValueError('Pooled factor differs')\n"
     "    if expected_reduce is not None and state['identity'].get('reduce', 'mean') != expected_reduce:\n"
     "        raise ValueError('Pooled reduction differs')\n"),
)

PREPARE_PATCHES = (
    ("test_cache_input='', split_reference=None):",
     "test_cache_input='', split_reference=None, pool_reduce='mean'):"),
    ("    tau, pool, decode_threshold = validate_tau(tau), validate_pool(pool), validate_threshold(decode_threshold)\n",
     "    tau, pool, decode_threshold = validate_tau(tau), validate_pool(pool), validate_threshold(decode_threshold)\n"
     "    if pool_reduce not in ('mean', 'max'):\n"
     "        raise ValueError('pool_reduce must be mean or max')\n"),
    ("    policy['split_reference'] = ",
     "    if pool_reduce != 'mean':\n"
     "        policy['pool_reduce'] = pool_reduce\n"
     "    policy['split_reference'] = "),
    ("all_keys, pool, progress=lambda n: bar.update(n - bar.n))\n",
     "all_keys, pool, progress=lambda n: bar.update(n - bar.n), reduce=pool_reduce)\n"),
    ("    verify_pooled(root / 'prepared', expected_pool=pool)\n",
     "    verify_pooled(root / 'prepared', expected_pool=pool, expected_reduce=pool_reduce)\n"),
)

# Replaces the GT-stratified split in the pinned prepare overlay.
GT_SPLIT = """\
    anchor = label_io.read_table(split_reference)['records']
    for row, original in zip(records, anchor, strict=True):
        if any(row[k] != original[k] for k in ('frame_key', 'question', 'answer', 'qtype')):
            raise ValueError('Training target rows differ from the fixed GT split source')
    split_classes = label_io.first_pass_labels(label_io.delta_matrix(anchor), 0.95)
    chosen = split_io.make_split(anchor, split_classes, **{k: split_policy[k] for k in ('fractions', 'chunk_frames', 'embargo', 'seed')})
    del anchor
"""
SAVED_SPLIT = """\
    # Saved four-router split (JSON list, one 0/1/2 per row). Frames and time chunks are rebuilt from the rows
    # exactly as split.make_split does, so the split identity matches the run that produced it.
    saved = np.asarray(read_json(split_reference), dtype=np.int64)
    if saved.shape != (len(records),) or not np.isin(saved, (0, 1, 2)).all():
        raise ValueError('The saved split must give 0, 1 or 2 for every training row')
    split_frames = split_io.frame_table(records)
    chunks = split_io.make_chunks(split_frames, split_policy['chunk_frames'])
    frame_split = np.array([saved[f['rows'][0]] for f in split_frames], dtype=np.int64)
    chunk_split = np.array([frame_split[c[0]] for c in chunks], dtype=np.int64)
    if split_policy['embargo'] != 0:
        raise ValueError('The saved split was made without embargo')
    if any((saved[f['rows']] != s).any() for f, s in zip(split_frames, frame_split)):
        raise ValueError('The saved split puts rows of one frame in different splits')
    if any((frame_split[c] != s).any() for c, s in zip(chunks, chunk_split)):
        raise ValueError('The saved split puts frames of one time chunk in different splits')
    chosen = dict(row_split=saved, frames=split_frames, frame_split=frame_split, chunks=chunks, chunk_split=chunk_split,
                  qtypes=sorted({r['qtype'] for r in records}),
                  policy=dict(fractions=list(split_policy['fractions']), chunk_frames=split_policy['chunk_frames'],
                              embargo=split_policy['embargo'], seed=split_policy['seed'], iterations=150 * len(chunks)))
"""


def apply(source, patches):
    for old, new in patches:
        source = replace(source, old, new)
    return source


def overlays():
    """Pinned code patches of the four-router notebook, and the same patches with the saved split and max pooling."""
    original = {k: v for k, v in experiment_overlay().items() if k.startswith('internvl_')}
    patched = dict(original)
    prepare = replace(original['internvl_router/prepare.py'], GT_SPLIT, SAVED_SPLIT)
    patched['internvl_router/prepare.py'] = apply(prepare, PREPARE_PATCHES)
    patched['internvl_router/pooled.py'] = apply(benchmark('internvl_router/pooled.py'), POOLED_PATCHES)
    return original, patched


def setup_cell(patches):
    """Cell 1 exactly as build_router_train_four_notebook builds it, for the given patches."""
    setup = ''.join(make_notebook(patches)['cells'][1]['source'])
    setup = setup.split('if shutil.which("java") is None:')[0]
    setup = replace(setup, '/kaggle/working/internvl_router_layer17', '/kaggle/working/routers_layer17')
    setup = replace(setup, "'internvl_online_pruning', 'internvl_router')",
                    "'internvl_online_pruning', 'internvl_router', 'internvl_router_reg')")
    return replace(setup, "SOURCE/'internvl_router/requirements.txt'", "SOURCE/'internvl_router_reg/requirements.txt'")


# ---- embedded split ------------------------------------------------------------------------------------------------

def saved_split():
    source = subprocess.check_output(
        ['git', '-c', f'safe.directory={ROOT.as_posix()}', '-C', str(ROOT), 'show',
         f'{SPLIT_REVISION}:internvl_router_attention_ablation/reference.py']).decode('utf-8')
    namespace = {}
    exec(compile(source, 'reference.py', 'exec'), namespace)
    split = namespace['SPLIT'].astype(int).tolist()
    if np.bincount(split).tolist() != SPLIT_COUNTS:
        raise ValueError('Saved split differs from the four-router run')
    return split


def split_code(split):
    text = json.dumps(split, separators=(',', ':'))
    blob = base64.b64encode(zlib.compress(text.encode(), 9)).decode()
    return (
        "# Frame split of the four-router run. It replaces the GT table, which only stratified that split.\n"
        "import base64, hashlib, zlib\n"
        f"SAVED_SPLIT = json.loads(zlib.decompress(base64.b64decode('{blob}')))\n"
        f"if hashlib.sha256(json.dumps(SAVED_SPLIT, separators=(',', ':')).encode()).hexdigest() != "
        f"'{hashlib.sha256(text.encode()).hexdigest()}':\n"
        "    raise ValueError('Embedded split is corrupted')\n"
        "SPLIT_FILE = WORK / 'split_reference.json'\n"
        "SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)\n"
        "if not SPLIT_FILE.exists() or read_json(SPLIT_FILE) != SAVED_SPLIT:\n"
        "    atomic_json(SPLIT_FILE, SAVED_SPLIT)\n"
    )


# ---- notebook ------------------------------------------------------------------------------------------------------

GT_INPUTS = """\
gt, gt_policy = resolve_nll('gt', GT_NLL)
gen, gen_policy = resolve_nll('generation', GENERATION_NLL)
for key in ('subset_id', 'cache_id', 'model', 'targets_sha256', 'columns', 'position_policy'):
    if gen_policy[key] != gt_policy[key]:
        raise ValueError(f'GT and Generation differ in {key}')
tables = {'gt': gt, 'generation': gen}
if not SOURCES or len(set(SOURCES)) != len(SOURCES) or not set(SOURCES) <= tables.keys():
    raise ValueError('Choose gt and/or generation exactly once each')
"""
GEN_INPUTS = """\
gen, gen_policy = resolve_nll('generation', GENERATION_NLL)
tables = {'generation': gen}
if tuple(SOURCES) != ('generation',):
    raise ValueError("This notebook trains on Generation NLL only. Keep SOURCES = ('generation',)")
"""


def build(pool=DEFAULT[0], reduce=DEFAULT[1]):
    """The notebook with POOL and POOL_REDUCE preset to the given values (the defaults are what is saved)."""
    if pool not in POOLS or reduce not in REDUCTIONS:
        raise ValueError(f'Unsupported pooling {(pool, reduce)}')
    nb = json.loads(SOURCE.read_text(encoding='utf-8'))
    cells = [''.join(c['source']) for c in nb['cells']]
    cells[0] = INTRO.strip() + '\n'
    cells[1] = settings_code(pool, reduce) + '\n' + replace(
        setup_cell(overlays()[1]), "OUTPUT_ROOT = Path('/kaggle/working/routers_layer17')",
        "OUTPUT_ROOT = Path(f'/kaggle/working/routers_layer17_{RUN_NAME}')")
    cells[2] = replace(cells[2], "GT_NLL = ''                # layer-17 GT router_nll.json\n", '')
    cells[2] = replace(cells[2], "SOURCES = ('gt', 'generation')\n",
                       "SOURCES = ('generation',)  # Generation NLL only; no GT table is needed\n")
    cells[3] = replace(cells[3], GT_INPUTS, GEN_INPUTS)
    cells[4] = replace(cells[4], "WORK = Path('/kaggle/tmp/layer17_train_four')\n",
                       "WORK = Path(f'/kaggle/tmp/layer17_{RUN_NAME}')\n" + split_code(saved_split()))
    cells[4] = replace(cells[4], "split_reference=gt,", "split_reference=SPLIT_FILE,")
    cells[4] = replace(cells[4], "        bench_batch=BENCH_BATCH, source_identity=SOURCE_IDENTITY)\n",
                       "        bench_batch=BENCH_BATCH, source_identity=SOURCE_IDENTITY, pool=POOL, pool_reduce=POOL_REDUCE)\n"
                       "    cells = load_dataset(root / 'prepared', verify=True)['meta']['cells']\n"
                       "    reduce = read_json(root / 'prepared' / 'pooled.json')['identity'].get('reduce', 'mean')\n"
                       "    if read_json(run)['policy']['cells'] != (16 // POOL) ** 2 or cells != (16 // POOL) ** 2 \\\n"
                       "            or reduce != POOL_REDUCE:\n"
                       "        raise ValueError(f'Prepared router input does not use POOL={POOL} {POOL_REDUCE} pooling')\n")
    cells[4] = replace(cells[4], "    split = load_dataset(root / 'prepared', verify=True)['arrays']['split']\n",
                       "    split = load_dataset(root / 'prepared', verify=True)['arrays']['split']\n"
                       "    if split.tolist() != SAVED_SPLIT:\n"
                       "        raise ValueError('Prepared split differs from the four-router run')\n")
    cells[6] = replace(cells[6], "comparison.append(dict(source=name, loss=loss,",
                       "comparison.append(dict(source=name, loss=loss, pool=POOL, pool_reduce=POOL_REDUCE,")
    for i, code in enumerate(cells):
        nb['cells'][i]['source'] = code.splitlines(keepends=True)
        nb['cells'][i]['id'] = nb['cells'][i]['id'].replace('train-four', 'pool')
        if i:
            compile(code, f'cell {i}', 'exec')
    return nb


if __name__ == '__main__':
    OUTPUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('wrote', OUTPUT.relative_to(ROOT))
