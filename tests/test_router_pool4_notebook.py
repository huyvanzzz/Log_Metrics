import ast
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_router_pool4_notebook as pool4  # noqa: E402


def cells(name):
    nb = json.loads((ROOT / 'notebooks' / name).read_text(encoding='utf8'))
    return [''.join(c['source']) for c in nb['cells']]


POOL4 = cells('kaggle_router_layer17_pool4.ipynb')
FOUR = cells('kaggle_router_layer17_train_four.ipynb')


def test_notebook_is_current():
    assert [''.join(c['source']) for c in pool4.build()['cells']] == POOL4


def test_setup_matches_four_router_except_split():
    original, patched = pool4.overlays()
    # The rebuilt setup reproduces the POOL=2 notebook byte for byte.
    assert pool4.setup_cell(original) == FOUR[1]
    # Only the split step of the pinned prepare changes.
    assert original.keys() == patched.keys()
    assert [k for k in original if original[k] != patched[k]] == ['internvl_router/prepare.py']
    assert 'fixed GT split source' not in patched['internvl_router/prepare.py']
    assert 'split_io.frame_table(records)' in patched['internvl_router/prepare.py']
    assert "Path('/kaggle/working/routers_layer17_pool4')" in POOL4[1]


def test_generation_only_and_pool4():
    for src in POOL4[1:]:
        compile(src, 'cell', 'exec')
    assert 'GT_NLL' not in ''.join(POOL4[1:])
    assert "resolve_nll('gt'" not in POOL4[3]
    assert 'POOL = 4' in POOL4[2] and "SOURCES = ('generation',)" in POOL4[2]
    assert 'TARGET_MEAN_K = 64' in POOL4[2] and 'RUN_DOWNSTREAM = False' in POOL4[2]
    assert 'pool=POOL)' in POOL4[4] and 'split_reference=SPLIT_FILE' in POOL4[4]
    assert "Path('/kaggle/tmp/layer17_pool4')" in POOL4[4]
    # Same NLL resolver, thresholds and train / downstream cells as the POOL=2 run.
    def resolver(src):
        return ast.unparse(next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)))
    assert resolver(POOL4[3]) == resolver(FOUR[3])
    assert POOL4[5] == FOUR[5] and POOL4[7] == FOUR[7]
    taus = next(line for line in FOUR[4].splitlines() if line.startswith('TAUS ='))
    assert taus in POOL4[4]


def test_embedded_split(tmp_path):
    src = POOL4[4]
    start = src.index('# Frame split of the four-router run')
    end = src.index('OUTPUT_ROOT.mkdir')
    written = {}
    ns = dict(json=json, WORK=tmp_path, read_json=lambda p: json.loads(p.read_text()),
              atomic_json=lambda p, v: (written.setdefault('v', v), p.write_text(json.dumps(v))))
    exec(src[start:end], ns)
    split = ns['SAVED_SPLIT']
    assert len(split) == 34138 and [split.count(i) for i in range(3)] == pool4.SPLIT_COUNTS
    assert json.loads(ns['SPLIT_FILE'].read_text()) == split
