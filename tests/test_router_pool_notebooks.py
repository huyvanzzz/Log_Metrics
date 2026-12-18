import ast
import json
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import build_router_pool_notebook as pools  # noqa: E402
from build_internvl_router_layer17_notebook import benchmark  # noqa: E402


def cells(path):
    return [''.join(c['source']) for c in json.loads(Path(path).read_text(encoding='utf8'))['cells']]


FOUR = cells(ROOT / 'notebooks/kaggle_router_layer17_train_four.ipynb')
POOL = cells(pools.OUTPUT)


def test_notebook_is_current():
    assert [''.join(c['source']) for c in pools.build()['cells']] == POOL


def test_setup_matches_four_router_except_patches():
    original, patched = pools.overlays()
    # The rebuilt setup reproduces the POOL=2 notebook byte for byte.
    assert pools.setup_cell(original) == FOUR[1]
    # Only the pinned prepare changes, and pooled.py is added.
    assert set(patched) == set(original) | {'internvl_router/pooled.py'}
    assert [k for k in original if original[k] != patched[k]] == ['internvl_router/prepare.py']
    prepare = patched['internvl_router/prepare.py']
    assert 'fixed GT split source' not in prepare and 'split_io.frame_table(records)' in prepare
    assert "reduce=pool_reduce)" in prepare and "expected_reduce=pool_reduce)" in prepare
    # Cell 1 is the four-router setup with the pooled overlay, preceded by the two settings.
    assert POOL[1] == pools.settings_code(*pools.DEFAULT) + '\n' + pools.setup_cell(patched).replace(
        "OUTPUT_ROOT = Path('/kaggle/working/routers_layer17')",
        "OUTPUT_ROOT = Path(f'/kaggle/working/routers_layer17_{RUN_NAME}')")


def settings(pool, reduce):
    ns = {}
    exec(pools.settings_code(pool, reduce), ns)
    return ns


def test_settings_at_the_top():
    assert POOL[1].startswith('# Router visual pooling.')
    assert "POOL = 4 " in POOL[1] and "POOL_REDUCE = 'max'" in POOL[1]
    # Folders are derived from the settings, so runs never share outputs.
    assert "routers_layer17_{RUN_NAME}')" in POOL[1] and "layer17_{RUN_NAME}')" in POOL[4]
    names = {settings(p, r)['RUN_NAME'] for p in pools.POOLS for r in pools.REDUCTIONS}
    assert len(names) == len(pools.POOLS) * len(pools.REDUCTIONS)
    for bad in ((1, 'max'), (3, 'mean'), (4, 'sum')):
        with pytest.raises(ValueError):
            settings(*bad)
    # Changing the settings changes only those two lines.
    other = [''.join(c['source']) for c in pools.build(2, 'mean')['cells']]
    diff = [i for i, (a, b) in enumerate(zip(POOL, other)) if a != b]
    assert diff == [1]
    changed = [(a, b) for a, b in zip(POOL[1].splitlines(), other[1].splitlines()) if a != b]
    assert [a.split('=')[0] for a, _ in changed] == ['POOL ', 'POOL_REDUCE ']


def test_cells_follow_four_router_run():
    for src in POOL[1:]:
        compile(src, 'cell', 'exec')
    assert "SOURCES = ('generation',)" in POOL[2] and 'GT_NLL' not in ''.join(POOL[1:])
    assert 'POOL =' not in POOL[2]
    assert 'TARGET_MEAN_K = 64' in POOL[2] and 'RUN_DOWNSTREAM = False' in POOL[2]
    assert 'pool=POOL, pool_reduce=POOL_REDUCE)' in POOL[4] and 'split_reference=SPLIT_FILE' in POOL[4]
    # Same NLL resolver, thresholds and train / downstream cells as the four-router run.
    def resolver(src):
        return ast.unparse(next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)))
    assert resolver(POOL[3]) == resolver(FOUR[3])
    assert POOL[5] == FOUR[5] and POOL[7] == FOUR[7]
    taus = next(line for line in FOUR[4].splitlines() if line.startswith('TAUS ='))
    assert taus in POOL[4]


def test_embedded_split(tmp_path):
    src = POOL[4]
    start, end = src.index('# Frame split of the four-router run'), src.index('OUTPUT_ROOT.mkdir')
    ns = dict(json=json, WORK=tmp_path, read_json=lambda p: json.loads(p.read_text()),
              atomic_json=lambda p, v: p.write_text(json.dumps(v)))
    exec(src[start:end], ns)
    split = ns['SAVED_SPLIT']
    assert len(split) == 34138 and [split.count(i) for i in range(3)] == pools.SPLIT_COUNTS
    assert json.loads(ns['SPLIT_FILE'].read_text()) == split


CHECK = textwrap.dedent("""
    import numpy as np, pytest
    from internvl_router import pooled

    rng = np.random.default_rng(0)
    frames = rng.normal(size=(3, 6, 256, 2048)).astype(np.float16)

    class Reader:
        manifest = dict(fingerprint='cache')
        def __getitem__(self, i):
            return frames[i]

    for pool in (2, 4):
        side = 16 // pool
        grid = frames[0].astype(np.float32).reshape(6, side, pool, side, pool, 2048)
        mean = grid.mean(axis=(2, 4)).reshape(6, side * side, 2048).astype(np.float16)
        top = grid.max(axis=(2, 4)).reshape(6, side * side, 2048).astype(np.float16)
        assert np.array_equal(pooled.pool_frame(frames[0], pool), mean)
        assert np.array_equal(pooled.pool_frame(frames[0], pool, 'mean'), mean)
        assert np.array_equal(pooled.pool_frame(frames[0], pool, 'max'), top)
    with pytest.raises(ValueError):
        pooled.pool_frame(frames[0], 2, 'sum')

    import sys
    from pathlib import Path
    out = Path(sys.argv[1])
    a = pooled.build_pooled(out / 'mean', Reader(), [0, 1, 2], ['a', 'b', 'c'], 4)
    b = pooled.build_pooled(out / 'max', Reader(), [0, 1, 2], ['a', 'b', 'c'], 4, reduce='max')
    assert 'reduce' not in a['identity'] and b['identity']['reduce'] == 'max'
    pooled.verify_pooled(out / 'mean', expected_pool=4, expected_reduce='mean')
    pooled.verify_pooled(out / 'max', expected_pool=4, expected_reduce='max')
    with pytest.raises(ValueError, match='reduction'):
        pooled.verify_pooled(out / 'mean', expected_pool=4, expected_reduce='max')
    with pytest.raises(ValueError, match='another identity'):
        pooled.build_pooled(out / 'mean', Reader(), [0, 1, 2], ['a', 'b', 'c'], 4, reduce='max')
    stored = np.load(out / 'max' / 'pooled.npy')
    assert np.array_equal(stored[1], pooled.pool_frame(frames[1], 4, 'max'))
    print('ok')
""")


def test_patched_pooling(tmp_path):
    pytest.importorskip('numpy')
    _, patched = pools.overlays()
    package = tmp_path / 'src'
    files = {name: benchmark(name) for name in ('internvl_router/__init__.py', 'internvl_router/config.py',
                                                 'internvl_benchmark/__init__.py', 'internvl_benchmark/store.py')}
    files.update({k: v for k, v in patched.items() if k in ('internvl_router/config.py', 'internvl_router/pooled.py')})
    for name, source in files.items():
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding='utf-8')
    script = tmp_path / 'check.py'
    script.write_text(CHECK, encoding='utf-8')
    result = subprocess.run([sys.executable, str(script), str(tmp_path / 'out')], capture_output=True, text=True,
                            cwd=tmp_path, env={**__import__('os').environ, 'PYTHONPATH': str(package)})
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip() == 'ok'
