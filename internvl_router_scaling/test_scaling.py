"""The notebook is packaged with the same pinned dependencies as CRB."""
import ast
import base64
import json
from pathlib import Path
import zlib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_kaggle_cells():
    nb = json.loads((ROOT/'notebooks/kaggle_router_layer17_e0_e1_samples.ipynb').read_text(encoding='utf8'))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
    assert 'from internvl_benchmark import store' in code[0]
    assert 'from internvl_router_scaling.sampling import' in code[1]
    for cell in code:
        compile(cell, 'sample_scaling', 'exec')
    encoded = max((obj.value for obj in ast.walk(ast.parse(code[0]))
                   if isinstance(obj,ast.Constant) and isinstance(obj.value,str)),key=len)
    files = json.loads(zlib.decompress(base64.b64decode(encoded)))
    for name in ('__init__.py','report.py','sampling.py'):
        label = 'internvl_router_scaling/'+name
        assert files[label] == (ROOT/label).read_text(encoding='utf8')
    assert "np.flatnonzero(a['split'] == i)" in files['internvl_router_crb/training.py']


def test_real_subset_sizes_and_distribution():
    pytest.importorskip('internvl_router_reg')
    from .sampling import nested
    from internvl_router_crb.reference import SPLIT
    from internvl_router_crb.data import train_inputs
    path = next((ROOT/'docs').glob('router-*/data-router-generation/*34000/router_nll.json'))
    records, _ = train_inputs(path, SPLIT)
    subsets, types, detail, coverage = nested(records, SPLIT)
    assert [len(rows) for rows in subsets.values()] == [8194,13657,21850,27313]
    assert [r['templates'] for r in coverage] == [339,397,474,474]
    assert max(abs(t['diff_pp']) for t in types)<.005
    assert max(abs(item['count']-item['expected']) for item in detail)<1.
    assert all(r['joint_tv_pct']<1. for r in coverage)
    alt = [r if SPLIT[i] == 0 else {} for i,r in enumerate(records)]
    repeated = nested(alt, SPLIT)[0]
    previous = np.array([],dtype=np.int64)
    for pct, rows in subsets.items():
        np.testing.assert_array_equal(rows, repeated[pct])
        assert np.all(SPLIT[rows]==0) and np.isin(previous,rows).all()
        previous=rows
    np.testing.assert_array_equal(previous,np.flatnonzero(SPLIT==0))
