import ast, hashlib, json
from pathlib import Path
import pytest

NB = Path(__file__).resolve().parents[1] / 'notebooks/kaggle_router_layer17_train_four.ipynb'
CELLS = [''.join(c['source']) for c in json.loads(NB.read_text(encoding='utf8'))['cells']]


def test_short_run():
    for src in CELLS[1:]:
        compile(src, 'cell', 'exec')
    assert "SOURCES = ('gt', 'generation')" in CELLS[2]
    assert 'TARGET_MEAN_K = 64' in CELLS[2] and 'RUN_DOWNSTREAM = False' in CELLS[2]
    assert 'split_reference=gt' in CELLS[4] and 'regression.launch_train' in CELLS[4]
    assert 'regression.launch_benchmark' not in ''.join(CELLS[:-1])
    assert 'run_generation(' not in ''.join(CELLS)
    assert 'generation_nll(' not in ''.join(CELLS)


def test_same_filename_and_generation_export(tmp_path):
    node = next(n for n in ast.parse(CELLS[3]).body if isinstance(n, ast.FunctionDef))
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ('gt','generation'):
        folder = tmp_path / name
        folder.mkdir()
        policy = dict(target_layers=[17], target_schema='internvl-router-last-single-layer-v1')
        if name == 'generation':
            policy['reference_source'] = 'full_generation'
        (folder / 'manifest.json').write_text(json.dumps(dict(count=1, policy=policy)))
        (folder / 'router_nll.json').write_text(name)
    gt, gen = (tmp_path / n / 'router_nll.json' for n in ('gt', 'generation'))
    ns = dict(Path=Path, read_json=lambda p: json.loads(p.read_text()), canonical_sha256=digest,
              ROUTER_NLL_COUNT=1, ROUTER_NLL_SHA256=digest(gt))
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'resolver', 'exec'), ns)
    resolve = ns['resolve_nll']
    assert resolve('gt', '', tmp_path)[0] == gt
    with pytest.raises(FileNotFoundError):
        resolve('generation', '', tmp_path)
    gen.with_name('export.json').write_text(json.dumps(dict(sha256=digest(gen))))
    assert resolve('generation', '', tmp_path)[0] == gen
    gen.write_text('changed')
    with pytest.raises(ValueError, match='checksum'):
        resolve('generation', '', tmp_path)
