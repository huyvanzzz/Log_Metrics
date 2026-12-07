import json
from pathlib import Path
import ast
import pytest

ROOT=Path(__file__).resolve().parents[1]

def test_notebook_reproducible_and_eight_output_free_cells():
    from scripts.build_internvl_topk_sweep_notebook import make_notebook
    nb=make_notebook()
    assert json.loads((ROOT/'notebooks/kaggle_internvl_layer_topk_sweep.ipynb').read_text(encoding='utf-8'))==nb
    codes=[c for c in nb['cells'] if c['cell_type']=='code']
    assert len(codes)==8
    for cell in codes:
        ast.parse(''.join(cell['source']))
        assert cell['outputs']==[] and cell['execution_count'] is None
    source=''.join(codes[1]['source'])
    assert 'LAYER_IDS = [16, 17]' in source and 'TOP_K_VALUES = [32, 128, 256]' in source
    assert 'BATCH_SIZE = 8' in source
    setup=''.join(codes[0]['source'])
    assert 'internvl_topk_sweep.runtime' in setup and 'internvl-topk-sweep-processes' in setup

@pytest.mark.parametrize('mode,expected', [('measure',['resolve','prepare','launch','wait','finalize','score','bundle']),('report',['resolve','finalize','score','bundle'])])
def test_notebook_cells_follow_public_api(tmp_path,monkeypatch,mode,expected):
    from scripts.build_internvl_topk_sweep_notebook import make_notebook
    import internvl_topk_sweep.runtime as runtime
    import internvl_topk_sweep.reporting as reporting
    from internvl_benchmark.store import atomic_json
    import os
    calls=[]
    def resolve(output,requested,layers,ks,batch):
        calls.append('resolve');assert layers==[16,17] and ks==[32,128,256] and batch==8
        return mode
    def prepare(output,**options):
        calls.append('prepare');assert options['top_k_values']==[32,128,256]
        return output/'run.json'
    monkeypatch.setattr(runtime,'resolve_mode',resolve)
    monkeypatch.setattr(runtime,'prepare_run',prepare)
    monkeypatch.setattr(runtime,'launch_workers',lambda path:calls.append('launch'))
    monkeypatch.setattr(runtime,'wait_workers',lambda path:calls.append('wait'))
    monkeypatch.setattr(reporting,'finalize_results',lambda path,**kw:calls.append('finalize'))
    monkeypatch.setattr(reporting,'score_results',lambda path,**kw:(calls.append('score') or dict(results=[])))
    monkeypatch.setattr(reporting,'bundle_results',lambda path:(calls.append('bundle') or tmp_path/'results.zip'))
    atomic_json(tmp_path/'latest_report.json',dict(directory='reports/example'))
    # The notebook frontend provides display. Avoid requiring frontend rendering.
    import sys,types
    fake=types.ModuleType('IPython.display');fake.FileLink=lambda path:path;fake.display=lambda *a:None
    monkeypatch.setitem(sys.modules,'IPython.display',fake)
    monkeypatch.setitem(sys.modules,'pandas',None)
    namespace=dict(OUTPUT_ROOT=tmp_path,Path=Path,os=os,SOURCE_IDENTITY={},display=lambda *a:None)
    codes=[''.join(c['source']) for c in make_notebook()['cells'] if c['cell_type']=='code']
    for code in codes[1:]:exec(code,namespace)
    assert calls==expected
