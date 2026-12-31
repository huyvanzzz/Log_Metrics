"""Layerwise math, exact teacher geometry, sweep selection and notebook packaging."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zlib

import nbformat
import numpy as np
import pytest

from internvl_router_attention_regularization import specifications
from internvl_router_attention_regularization.math import pool_importance,calibrate,thresholds_for,matched_shuffle
from internvl_router_attention_regularization.baseline import matches

ROOT=Path(__file__).resolve().parents[1]
NB=ROOT/'notebooks/kaggle_router_layer17_attention_regularization_sweep.ipynb'


def payload():
    nb=nbformat.read(NB,as_version=4)
    setup=next(c.source for c in nb.cells if c.cell_type=='code' and 'BUILD_ID =' in c.source)
    encoded=next(ast.literal_eval(n.args[0]) for n in ast.walk(ast.parse(setup))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='b64decode')
    return json.loads(zlib.decompress(base64.b64decode(encoded)))


def test_twenty_one_unique_specs_and_independent_weight_axes():
    from collections import Counter
    specs=specifications()
    assert len(specs)==len({s['id'] for s in specs})==21
    assert Counter(s['family'] for s in specs)==dict(E0=1,E1=3,E2=3,E3=9,E4=1,E5=3,TXT=1)
    for spec in specs:
        assert (spec['text_dropout']==.1)==(spec['family'] in ('E4','E5'))
        assert spec['text_only']==(spec['family']=='TXT')
        assert bool(spec['alpha'])==(spec['family'] in ('E1','E3'))
        assert bool(spec['beta'])==(spec['family'] in ('E2','E3','E5'))
    assert len(specifications((.001,.01),(.0001,.001)))==13
    with pytest.raises(ValueError): specifications((0.,),(.001,))


def test_alpha07_sums_match_camera_spatial_cells_and_zero_target_is_flagged():
    scores=np.zeros((3,1536))
    c,r,col=4,7,13
    index=c*256+r*16+col
    scores[0,index]=2;scores[0,0]=1
    scores[1]=1
    teacher,valid=pool_importance(scores)
    cell=c*16+(r//4)*4+col//4
    assert teacher[0,cell]==pytest.approx(2/3)
    assert teacher[0,0]==pytest.approx(1/3)
    np.testing.assert_allclose(teacher.sum(1),1,atol=1e-6)
    np.testing.assert_allclose(teacher[1],np.full(96,1/96))
    np.testing.assert_array_equal(valid,[True,True,False])
    bad=scores.copy();bad[0,0]=-1
    with pytest.raises(ValueError,match='nonnegative'): pool_importance(bad)


def test_layerwise_length_calibration_and_feasibility():
    lengths=np.array([2,4,12,14,24,25,60,61,100,110])
    masses=np.c_[np.linspace(.7,1.4,10),np.linspace(.8,1.5,10)]
    fitted=calibrate(lengths,masses,min_count=2)
    for i in range(5):
        np.testing.assert_allclose(fitted['thresholds'][i],np.percentile(masses[2*i:2*i+2],75,axis=0))
    assert fitted['fit_split']=='train' and fitted['counts']==[2]*5
    large=dict(fitted,thresholds=np.full((5,2),10).tolist())
    effective,clipped=thresholds_for(large,lengths)
    assert clipped.all()
    assert np.all(effective<((97+lengths)/96)[:,None])
    # Sparse bins borrow nearby TRAIN observations; no val/test arrays are accepted by the API.
    sparse=calibrate(lengths[:2],masses[:2],min_count=128)
    assert len(sparse['support_bins'])==5
    np.testing.assert_allclose(sparse['thresholds'][4],np.percentile(masses[:2],75,axis=0))


def test_shuffle_is_within_template_and_marks_only_changed_frames():
    rows=np.arange(6);templates=np.array([0,0,0,1,1,1]);frames=np.array([0,0,1,2,3,4])
    donors,changed=matched_shuffle(rows,templates,frames,42)
    np.testing.assert_array_equal(np.sort(donors),rows)
    np.testing.assert_array_equal(templates[donors],templates)
    np.testing.assert_array_equal(changed,frames[donors]!=frames)
    assert changed.sum()==5
    np.testing.assert_array_equal(donors,matched_shuffle(rows,templates,frames,42)[0])


def test_exact_recipe_baseline_reuse_rejects_wrong_input_loss_and_seed():
    recipe=dict(epochs=10,batch_size=64,lr=1e-4,weight_decay=.05,gamma=.9,budget=64)
    expected=dict(seed=42,config=recipe)
    source=dict(mode='E1',seed=42,spec=dict(method='T0',loss='mse'),config=dict(recipe,compression='E4_pool96'))
    assert matches(source,expected)
    assert not matches(dict(source,seed=43),expected)
    assert not matches(dict(source,config=dict(recipe,compression='E4_pool64')),expected)
    assert not matches(dict(source,spec=dict(method='T0',loss='soft_bce')),expected)


def test_winners_selected_only_by_validation_not_test(tmp_path,monkeypatch):
    from types import ModuleType
    from internvl_router_attention_regularization.report import select
    store=ModuleType('internvl_benchmark.store')
    store.read_json=lambda p:json.loads(Path(p).read_text())
    store.atomic_json=lambda p,v:Path(p).write_text(json.dumps(v))
    monkeypatch.setitem(sys.modules,'internvl_benchmark.store',store)
    jobs=[]
    for spec in specifications():
        job=dict(id='models/'+spec['id'],config=spec)
        jobs.append(job);folder=tmp_path/job['id'];folder.mkdir(parents=True)
        records=[dict(split='val',budget=64,deg_pct=3-spec['alpha']-spec['beta'],mse=.003),
                 dict(split='test',budget=64,deg_pct=1+spec['alpha']+spec['beta'],mse=.003)]
        (folder/'metrics.json').write_text(json.dumps(records))
    selected=select(jobs,tmp_path,64)
    assert len(selected)==7
    e3=next(j for j in selected if j['config']['family']=='E3')
    assert e3['config']['alpha']==.1 and e3['config']['beta']==.01


def test_dynamic_runner_reuses_idle_gpu_without_wave_barrier(tmp_path,monkeypatch):
    import internvl_router_attention_regularization.runner as runner
    launched=[]
    class Process:
        def __init__(self,name): self.sequence=[None,None,0] if name=='slow' else [0];self.code=None
        def poll(self):
            if self.sequence: self.code=self.sequence.pop(0)
            return self.code
        def terminate(self): self.code=0;self.sequence=[]
        def wait(self): return 0
    def popen(cmd,**kwargs):
        name=Path(cmd[-1]).parent.name
        launched.append((kwargs['env']['CUDA_VISIBLE_DEVICES'],name))
        return Process(name)
    monkeypatch.setattr(runner.subprocess,'Popen',popen)
    monkeypatch.setattr(runner.time,'sleep',lambda s:None)
    jobs=[dict(id=name,config={}) for name in ('slow','fast','next')]
    result=runner.launch(jobs,tmp_path,tmp_path,tmp_path,2)
    assert launched==[('0','slow'),('1','fast'),('1','next')]
    assert set(result)=={'slow','fast','next'}


def test_notebook_and_sources_compile_and_keep_gradients_on_auxiliary_path():
    nb=nbformat.read(NB,as_version=4);nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type=='code':
            compile(cell.source,cell.id,'exec')
            assert cell.outputs==[] and cell.execution_count is None
    files=payload()
    for name,code in files.items():
        if name.endswith('.py'): compile(code,name,'exec')
    for path in (ROOT/'internvl_router_attention_regularization').glob('*.py'):
        assert files['internvl_router_attention_regularization/'+path.name]==path.read_text(encoding='utf8')
    tree=ast.parse(files['internvl_router_attention_regularization/model.py'])
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in ('step','regularization'):
            assert not any(isinstance(x,ast.Attribute) and x.attr=='detach' for x in ast.walk(node))
    model=files['internvl_router_attention_regularization/model.py']
    assert 'torch.stack(captured,1)' in model
    assert 'mass_loss=residual.square().mean()' in model
    assert "retained=(~aux['dropped'])&valid_teacher" in model
    assert 'torch.autograd.grad' in model and 'F.scaled_dot_product_attention' in model
    text='\n'.join(c.source for c in nb.cells)
    assert 'assert len(official_jobs)==6' in text
    assert 'selfcheck()' in text and "calibrate_e0(TRAIN,OUTPUT_ROOT,e0,CALIBRATION_MIN_COUNT)" in text
    assert 'RUN_OFFICIAL=True' in text
    assert 'calibration_sha if spec[\'alpha\'] else None' in text
    official=files['internvl_router_attention_regularization/official.py']
    assert 'predict(model,data,' in official and 'regularization(' not in official


def test_builder_reproduces_notebook():
    sys.path.insert(0,str(ROOT/'scripts'))
    try:
        from build_router_attention_regularization_notebook import build
        before=hashlib.sha256(NB.read_bytes()).hexdigest();build()
        assert hashlib.sha256(NB.read_bytes()).hexdigest()==before
    finally: sys.path.remove(str(ROOT/'scripts'))
