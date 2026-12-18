"""CPU checks for the packaged official-test notebook using the pinned benchmark sources."""
import ast
import hashlib
import io
import json
from pathlib import Path
import pickletools
import shutil
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / 'notebooks/kaggle_router_layer17_test_four.ipynb'
INPUT = ROOT / 'docs/router-result/layer17_best_four.zip'


def test_official_report_with_questions(tmp_path):
    cell = nbformat.read(NB, as_version=4).cells[7].source
    losses = ('soft_bce',)
    scores = [dict(configuration=loss, questions=16817, CIDEr=0.5) for loss in losses]
    regression = SimpleNamespace(launch_benchmark=lambda path: None,
                                 wait_benchmark=lambda path: None,
                                 benchmark_report=lambda path, per_k: scores)
    ns = dict(regression=regression, LOSSES=losses, TEST_COUNT=16817,
              read_json=lambda path: {'count': 16817})
    exec(cell.split('results = []')[0], ns)
    for name in ('gt', 'generation'):
        rows = ns['run_test'](name, tmp_path / name / 'reg_run.json')
        assert rows == [dict(source=name, configuration=loss, questions=16817, CIDEr=0.5)
                        for loss in losses]


def test_official_inputs(tmp_path, monkeypatch):
    notebook = nbformat.read(NB, as_version=4)
    nbformat.validate(notebook)
    cells = [cell.source for cell in notebook.cells]
    for cell in cells[1:]:
        compile(cell, 'cell', 'exec')
    ns = dict(Path=Path, hashlib=hashlib, zipfile=zipfile)
    exec(cells[3].split('CKPT = checkpoint_folder')[0], ns)
    package = ns['checkpoint_folder'](INPUT, None, tmp_path / 'ckpt')
    assert ns['checkpoint_folder'](str(package), None, None) == package
    patches = next(ast.literal_eval(n.iter.func.value) for n in ast.walk(ast.parse(cells[1]))
                   if isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
                   and isinstance(n.iter.func, ast.Attribute) and isinstance(n.iter.func.value, ast.Dict))
    revision = ast.literal_eval(next(n.value for n in ast.parse(cells[1]).body if isinstance(n,ast.Assign)
                                     and getattr(n.targets[0],'id',None)=='SOURCE_REVISION'))
    raw = subprocess.check_output(['git','-c',f'safe.directory={ROOT.as_posix()}','archive','--format=zip',revision,
                                   'internvl_router','internvl_router_reg','internvl_benchmark','internvl_analysis',
                                   'internvl_sum24','internvl_topk_benchmark'],cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        z.extractall(tmp_path)
    # Match the Linux checkout used on Kaggle.
    for f in tmp_path.rglob('*.py'):
        f.write_bytes(f.read_bytes().replace(b'\r\n', b'\n'))
    for f, code in patches.items():
        (tmp_path/f).write_bytes(code.encode())
    monkeypatch.syspath_prepend(str(tmp_path))
    from internvl_router_reg.state import execution_identity, read_reg_run
    from internvl_benchmark.store import identity, atomic_json, read_json
    from internvl_router.selection import build_selection, load_selection, plan_batches
    from internvl_router.data import save_dataset
    from internvl_router.config import K_VALUES, TEST_COUNT
    from internvl_router_reg.config import RANK
    regression, reporting = SimpleNamespace(), SimpleNamespace()
    ns.update(regression=regression, reporting=reporting, RANK=RANK)
    exec(cells[3][cells[3].index('LOSSES = ('):cells[3].index('from internvl_router.stage')], ns)
    LOSSES = ns['LOSSES']
    assert regression.LOSSES == reporting.LOSSES == LOSSES == ('soft_bce',)
    assert not any('mse' in key for key in ns['EXPECTED'])
    work = tmp_path / 'work'
    work.mkdir()
    (work/'inputs.jsonl').write_bytes(b'{}\n')
    decisions = {}
    for name in ('gt', 'generation'):
        run = read_json(package/name/'reg_run.json')
        assert run['execution']['benchmark']['sources'] == execution_identity('benchmark')['sources']
        decisions[name] = {}
        for loss in LOSSES:
            with zipfile.ZipFile(package/name/'train'/loss/'checkpoints/best.pt') as chk:
                assert chk.testzip() is None
                strings = [v for op,v,_ in pickletools.genops(chk.read(chk.namelist()[0])) if op.name == 'BINUNICODE']
                assert run['identities']['train'][loss] in strings and loss in strings and 'position.weight' in strings
            logits = np.load(package/name/'train'/loss/'official_logits.npy')
            assert logits.shape == (TEST_COUNT,7) and np.isfinite(logits).all()
            ks = np.load(package/name/f'k_{loss}.npy')
            assert len(ks) == TEST_COUNT and abs(ks.mean()-64)<0.01
            decisions[name][loss] = np.searchsorted(K_VALUES,ks)
        # Simulate the input file with a tiny fixture and update its dependent IDs.
        base = read_json(package/name/'run.json')
        base['files']['inputs.jsonl'] = hashlib.sha256((work/'inputs.jsonl').read_bytes()).hexdigest()
        base.pop('fingerprint')
        base['fingerprint'] = identity(base)
        run['base_fingerprint'] = base['fingerprint']
        run['files'] = base['files']
        atomic_json(package/name/'run.json',base)
        atomic_json(package/name/'reg_run.json',run)
    reader = SimpleNamespace(array=np.broadcast_to(np.zeros(1536,np.float32),(TEST_COUNT,1536)),
                             manifest=dict(fingerprint='fixture'),samples=range(TEST_COUNT))
    ns.update(locals(), CKPT=package, WORK=work, OUTPUT_ROOT=tmp_path/'outputs', BENCH_BATCH=8,
              RESUME_ROOT='', SOURCES=tuple(decisions), ensure_idle=lambda root:None, cache={},
              artifact={'path':'fixture'}, embedding=np.zeros((1,2048)),vocab=[0],arrays={},
              np=np, shutil=shutil)
    for name in decisions:
        (ns['OUTPUT_ROOT']/name).mkdir(parents=True)
    exec(cells[6],ns)
    for name,path in ns['runs'].items():
        assert read_reg_run(path)['policy']['losses'] == ['soft_bce']
        assert not (path.parent/'selection/k_mse.npy').exists()
        for loss in LOSSES:
            order,ks=load_selection(path.parent,loss)
            np.testing.assert_array_equal(ks,np.load(package/name/f'k_{loss}.npy'))
            batches=plan_batches(ks,[1700]*TEST_COUNT,8)
            assert sorted(i for batch in batches for i in batch)==list(range(TEST_COUNT))
            del order
        for loss in ('soft_bce', 'mse'):
            atomic_json(path.parent/'benchmark'/loss/'batch.json', {'loss': loss})
    ns.update(RESUME_ROOT=str(ns['OUTPUT_ROOT']), OUTPUT_ROOT=tmp_path/'resumed')
    for name in decisions:
        (ns['OUTPUT_ROOT']/name).mkdir(parents=True)
    exec(cells[6], ns)
    for path in ns['runs'].values():
        assert read_json(path.parent/'benchmark/soft_bce/batch.json') == {'loss': 'soft_bce'}
        assert not (path.parent/'benchmark/mse').exists()
