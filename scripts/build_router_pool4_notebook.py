"""Build the POOL=4 router notebook from the generated layer-17 four-router notebook.

Only the router's visual input changes: each camera is mean-pooled from 16x16 to 4x4 cells
(16 cells per camera, 96 visual tokens) instead of 8x8. The pinned code, targets, recipe,
calibration and layer-17 token ranking are the same as the POOL=2 run.

The GT NLL table is not needed. The four-router run used it only to stratify the frame split.
That split is embedded here (from the attention ablation's reference.py) and the pinned
prepare step rebuilds the same frames, time chunks and split identity from it.
"""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import zlib

import numpy as np

from build_internvl_router_layer17_notebook import make_notebook, replace
from build_router_reference_experiment_notebook import experiment_overlay

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'notebooks/kaggle_router_layer17_train_four.ipynb'
OUTPUT = ROOT / 'notebooks/kaggle_router_layer17_pool4.ipynb'
POOL = 4
# Commit that saved the four-router split in internvl_router_attention_ablation/reference.py.
SPLIT_REVISION = 'fdca222f50cefe6b3ce2ecca211300b20f8bf079'
SPLIT_COUNTS = [27313, 3412, 3413]

INTRO = """
# Layer 17 · Router with POOL=4 visual input

Enable **Internet + T4 ×2**. Attach three unpacked Kaggle inputs.

1. **Generation** folder with `router_nll.json`, `manifest.json` and `export.json` together.
2. [All-splits projected cache](https://www.kaggle.com/datasets/huynguyn12123/internvl-cache-connector).
3. [Official prompt attention](https://www.kaggle.com/datasets/huynguyn12123/attention-internvl) for layer-17 selection.

The GT NLL table is not needed. The notebook embeds the frame split of the four-router run and checks
that every frame and time chunk falls in one split.

Only the router input differs from the POOL=2 run. Each camera is mean-pooled from 16×16 to 4×4 cells,
so the router sees 96 visual tokens instead of 384. The pinned code, split, Generation targets, 5 epochs,
batch 64, seed 42, best validation MSE, mean K = 64 calibration and the layer-17 token ranking stay the
same. Soft BCE trains on GPU 0 and MSE on GPU 1.

Compare `training_comparison.csv` with the POOL=2 Generation run. Set `RUN_DOWNSTREAM = True` to also
generate and score answers on the official test.

To resume, attach your own saved output and set `RESUME_ROOT` to its unpacked `routers_layer17_pool4`
directory containing `generation/`. Checkpoints from the POOL=2 run are rejected.
"""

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


def overlays():
    """Pinned code patches of the four-router notebook, and the same patches with the saved split."""
    original = {k: v for k, v in experiment_overlay().items() if k.startswith('internvl_')}
    patched = dict(original)
    patched['internvl_router/prepare.py'] = replace(original['internvl_router/prepare.py'], GT_SPLIT, SAVED_SPLIT)
    return original, patched


def setup_cell(patches):
    """Cell 1 exactly as build_router_train_four_notebook builds it, for the given patches."""
    setup = ''.join(make_notebook(patches)['cells'][1]['source'])
    setup = setup.split('if shutil.which("java") is None:')[0]
    setup = replace(setup, '/kaggle/working/internvl_router_layer17', '/kaggle/working/routers_layer17')
    setup = replace(setup, "'internvl_online_pruning', 'internvl_router')",
                    "'internvl_online_pruning', 'internvl_router', 'internvl_router_reg')")
    return replace(setup, "SOURCE/'internvl_router/requirements.txt'", "SOURCE/'internvl_router_reg/requirements.txt'")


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


def build():
    nb = json.loads(SOURCE.read_text(encoding='utf-8'))
    cells = [''.join(c['source']) for c in nb['cells']]
    cells[0] = INTRO.strip() + '\n'
    cells[1] = replace(setup_cell(overlays()[1]), "OUTPUT_ROOT = Path('/kaggle/working/routers_layer17')",
                       "OUTPUT_ROOT = Path('/kaggle/working/routers_layer17_pool4')")
    cells[2] = replace(cells[2], "GT_NLL = ''                # layer-17 GT router_nll.json\n", '')
    cells[2] = replace(cells[2], "SOURCES = ('gt', 'generation')\n",
                       "SOURCES = ('generation',)  # Generation NLL only; no GT table is needed\n")
    cells[2] = replace(cells[2], "TARGET_MEAN_K = 64\n",
                       f"TARGET_MEAN_K = 64\nPOOL = {POOL}                   # 16x16 -> {16 // POOL}x{16 // POOL} cells per camera\n")
    cells[3] = replace(cells[3], GT_INPUTS, GEN_INPUTS)
    cells[4] = replace(cells[4], "WORK = Path('/kaggle/tmp/layer17_train_four')\n",
                       "WORK = Path('/kaggle/tmp/layer17_pool4')\n" + split_code(saved_split()))
    cells[4] = replace(cells[4], "split_reference=gt,", "split_reference=SPLIT_FILE,")
    cells[4] = replace(cells[4], "        bench_batch=BENCH_BATCH, source_identity=SOURCE_IDENTITY)\n",
                       "        bench_batch=BENCH_BATCH, source_identity=SOURCE_IDENTITY, pool=POOL)\n"
                       "    cells = load_dataset(root / 'prepared', verify=True)['meta']['cells']\n"
                       "    if read_json(run)['policy']['cells'] != (16 // POOL) ** 2 or cells != (16 // POOL) ** 2:\n"
                       "        raise ValueError(f'Prepared router input does not use POOL={POOL}')\n")
    cells[4] = replace(cells[4], "    split = load_dataset(root / 'prepared', verify=True)['arrays']['split']\n",
                       "    split = load_dataset(root / 'prepared', verify=True)['arrays']['split']\n"
                       "    if split.tolist() != SAVED_SPLIT:\n"
                       "        raise ValueError('Prepared split differs from the four-router run')\n")
    cells[6] = replace(cells[6], "comparison.append(dict(source=name, loss=loss,",
                       "comparison.append(dict(source=name, loss=loss, pool=POOL,")
    for i, code in enumerate(cells):
        nb['cells'][i]['source'] = code.splitlines(keepends=True)
        nb['cells'][i]['id'] = nb['cells'][i]['id'].replace('train-four', 'pool4')
        if i:
            compile(code, f'cell {i}', 'exec')
    return nb


if __name__ == '__main__':
    OUTPUT.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
