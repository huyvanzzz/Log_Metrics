"""Capacity accounting, architecture-safe reload and the standalone Kaggle artifact."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType
import zlib

import nbformat
import numpy as np
import pytest

from internvl_router_supervision import capacity

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT/'notebooks/kaggle_router_layer17_capacity_official.ipynb'


def embedded_files():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    setup = next(c.source for c in notebook.cells if c.cell_type=='code' and 'BUILD_ID =' in c.source)
    encoded = next(ast.literal_eval(n.args[0]) for n in ast.walk(ast.parse(setup))
                   if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                   and n.func.attr=='b64decode')
    return json.loads(zlib.decompress(base64.b64decode(encoded)))


def test_capacity_counts_and_flops_scale_with_actual_architecture():
    small, large = capacity.ARCHITECTURES.values()
    assert capacity.parameter_count(small)==3_220_231
    assert capacity.parameter_count(large)==6_398_855
    baseline = dict(small,layers=2)
    assert capacity.parameter_count(baseline)==2_166_023
    lengths = np.array([1,50,119])
    # Independently sum the projection, QKV/output, attention, FFN and head matmuls.
    for arch in (small,large):
        d, f, n = arch['d_model'], arch['ffn'], lengths+97
        expected = 2*(lengths+96)*2048*d
        expected += 4*(2*n*d*(3*d)+2*n*d*d+4*n*n*d+4*n*d*f)
        expected += 2*(d*64+64*7)
        np.testing.assert_array_equal(capacity.router_cost(arch,lengths),expected)
    assert np.all(capacity.router_cost(large,lengths)>capacity.router_cost(small,lengths))
    with pytest.raises(ValueError,match='architectures'):
        capacity.validate_arch(dict(small,heads=8))


def test_checkpoint_loader_rebuilds_architecture_and_rejects_swapped_metadata(tmp_path,monkeypatch):
    files = embedded_files()
    ns = {}
    exec(compile(files['internvl_router_supervision/official.py'],'capacity_official','exec'),ns)
    arch = dict(capacity.ARCHITECTURES['E1_L4_D384_H6'])
    job = dict(mode='E1',spec=dict(method='T0',loss='soft_bce'),config=dict(router_arch=arch))
    dataset = dict(nll='n',pool=4,split_sha='s',files={n:n for n in ('embedding.npy','vocab.npy','pooled.npy')})
    state = dict(identity=dict(job=job,dataset=dataset),model={'dummy':'weights'},epoch=3)
    fake_torch = ModuleType('torch')
    fake_torch.load = lambda *a,**k: state
    monkeypatch.setitem(sys.modules,'torch',fake_torch)
    fake_data = ModuleType('internvl_router_crb.data')
    fake_data.MAX_Q = 119
    monkeypatch.setitem(sys.modules,'internvl_router_crb.data',fake_data)
    calls = []

    class Model:
        def load_state_dict(self,weights,strict):
            assert weights==state['model'] and strict

        def eval(self):
            return self

        def to(self,device):
            return self

    def factory(mode,max_question,requested):
        calls.append((mode,max_question,requested))
        return Model()

    monkeypatch.setattr(capacity,'make_model',factory)
    metadata = tmp_path/'job.json'
    metadata.write_text(json.dumps(job),encoding='utf8')
    _,epoch = ns['load_router'](tmp_path,dataset,'soft_bce',device='cpu',method='T0',expected_arch=arch)
    assert epoch==3 and calls==[('E1',119,arch)]
    with pytest.raises(ValueError,match='architecture differs'):
        ns['load_router'](tmp_path,dataset,'soft_bce',method='T0',expected_arch=capacity.ARCHITECTURES['E1_L4_D256_H4'])
    metadata.write_text(json.dumps(dict(job,seed=99)),encoding='utf8')
    with pytest.raises(ValueError,match='metadata differ'):
        ns['load_router'](tmp_path,dataset,'soft_bce',method='T0',expected_arch=arch)


def test_standalone_notebook_and_all_embedded_sources_compile():
    notebook = nbformat.read(NOTEBOOK,as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type=='code':
            compile(cell.source,cell.id,'exec')
            assert cell.outputs==[] and cell.execution_count is None
    files = embedded_files()
    for name,code in files.items():
        if name.endswith('.py'):
            compile(code,name,'exec')
    assert files['internvl_router_supervision/capacity.py']==(ROOT/'internvl_router_supervision/capacity.py').read_text(encoding='utf8')
    trainer = ast.parse(files['internvl_router_supervision/experiment.py'])
    evaluate_calls = [n for n in ast.walk(trainer) if isinstance(n,ast.Call)
                      and isinstance(n.func,ast.Name) and n.func.id=='evaluate']
    assert len(evaluate_calls)==4
    assert all(ast.unparse(n.args[-1])=="cfg['router_arch']" for n in evaluate_calls)
    text = '\n'.join(c.source for c in notebook.cells)
    assert "VARIANTS=('E1_L4_D256_H4','E1_L4_D384_H6')" in text
    assert "method='T0'" in text and 'isotonic smoothing**' in text
    assert "spec=dict(stage=1,method='T0',loss='mse')" in text
    assert "spec=dict(stage=1,method='T0',loss='soft_bce')" not in text
    assert 'parallel_generate(TEST,OFFICIAL,SOURCE,max_gpus=2,name=name)' in text
    assert "expected_arch=ARCHITECTURES[name]" in text
    assert 'BCE_CHECKPOINT_INPUT' not in text
    assert "architectures=ARCHITECTURES" in text
    assert 'official_summary.csv' in text
    assert "max_new_tokens=512" in text
    assert 'results=[dict(BASELINE_OFFICIAL)]' in text
    assert 'TRAIN_BASELINE_IF_MISSING=True' in text
    assert "baseline_predictions(TRAIN,OUTPUT_ROOT,expected_dataset)" in text
    assert "epoch_pareto(output,job,z,val,a,epoch+1)" in files['internvl_router_supervision/experiment.py']


def test_official_score_uses_checkpoint_architecture_for_costs(tmp_path,monkeypatch):
    ns = {}
    exec(embedded_files()['internvl_router_supervision/official.py'],ns)
    arch = capacity.ARCHITECTURES['E1_L4_D384_H6']
    count = 16817
    records = [dict(eval_id=i,k=64,stop_reason='eos',generated_length=1,generated_ids=[1]) for i in range(count)]
    captured = {}
    job = dict(config=dict(router_arch=arch))

    def read_json(path):
        if path.name=='job.json':
            return job
        if path.name=='lambda.json':
            return dict(checkpoint_sha256='checkpoint-sha')
        return {}

    def module(name,**attrs):
        value = ModuleType(name)
        value.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules,name,value)

    module('internvl_benchmark.store',read_json=read_json,digest=lambda p:'checkpoint-sha',
           atomic_json=lambda p,v:captured.update(result=v))
    module('internvl_router.bench_worker',configuration_plan=lambda *a:(None,None,np.full(count,64),None))

    class Store:
        def __init__(self,*args):
            self.folder = tmp_path

        def finalized_rows(self):
            return records

    module('internvl_router.state',BenchmarkStore=Store)
    offsets = np.arange(count+1)*3
    module('internvl_router.data',load_dataset=lambda p:dict(arrays=dict(q_offsets=offsets,prompt_length=np.full(count,2000))))
    module('internvl_router_reg.policy',cost_matrix=lambda p:np.full((len(p),7),2.))
    module('drivevqa_eval.score',score_rows=lambda r:dict(acc=dict(overall=dict(count=7525,acc=.5))))
    result = ns['score'](tmp_path,tmp_path,'large',tmp_path/'best.pt')
    expected = 2+float(capacity.router_cost(arch,[3])[0])/1e12
    assert result['total_tflops']==pytest.approx(expected,abs=1e-14)
    assert result['architecture']==arch and result['mean_k']==64
    assert captured['result']==result
    records[-1]['eval_id']=0
    with pytest.raises(ValueError,match='order, count or K'):
        ns['score'](tmp_path,tmp_path,'large',tmp_path/'best.pt')


def test_builder_reproduces_committed_notebook():
    monkey_path = str(ROOT/'scripts')
    sys.path.insert(0,monkey_path)
    try:
        from build_router_capacity_official_notebook import build
        before = hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()
        build()
        assert hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()==before
    finally:
        sys.path.remove(monkey_path)


def test_supplied_baseline_is_preserved_and_import_excludes_larger_models(tmp_path):
    from internvl_router_supervision.capacity_report import BASELINE_OFFICIAL,import_baseline
    assert [BASELINE_OFFICIAL[k] for k in ('mean_k','total_tflops','ACC','BLEU-1','BLEU-2','BLEU-3','BLEU-4','METEOR','ROUGE-L','CIDEr')]==[
        64.,.532747,.843987,.657882,.600323,.550325,.504554,.349720,.367767,.765540]
    larger=tmp_path/'large'
    larger.mkdir()
    large_job=dict(mode='E1',spec=dict(method='T0',loss='mse'),config=dict(router_arch=capacity.ARCHITECTURES['E1_L4_D384_H6']))
    (larger/'job.json').write_text(json.dumps(large_job))
    (larger/'best.pt').write_bytes(b'larger')
    old=tmp_path/'old'
    old.mkdir()
    baseline_job=dict(mode='E1',spec=dict(method='T0',loss='mse'),config={})
    (old/'job.json').write_text(json.dumps(baseline_job))
    (old/'best.pt').write_bytes(b'baseline')
    assert import_baseline('auto',tmp_path/'imported',tmp_path)
    assert (tmp_path/'imported/best.pt').read_bytes()==b'baseline'


def test_pareto_sweep_measures_truth_and_accounts_for_router_overhead(tmp_path):
    from internvl_router_supervision.capacity_report import sweep,point,draw
    truth=np.array([[.8,.7,.6,.5,.4,.3,.2],[.6,.5,.4,.3,.2,.1,0.]])
    costs=np.tile(np.array([.01,.02,.04,.08,.16,.32,.64]),(2,1))
    points=sweep(truth,truth,costs,overhead=.05,lambdas=[0,1000])
    assert points[0]['mean_k']==512 and points[1]['mean_k']==8
    assert points[0]['total_tflops']==pytest.approx(.69)
    assert points[0]['deg_pct']==pytest.approx(10.)
    hard=point(np.full(2,3),truth,costs)
    assert hard['mean_k']==64 and hard['total_tflops']==pytest.approx(.08)
    # Rendering exercises mixed highlight/missing values and both comparison panels.
    records=[]
    for split in ('val','test'):
        for label in ('T0_mse_baseline','E1_L4_D256_H4','E1_L4_D384_H6','Hard top-K','Oracle (label-aware lambda sweep)'):
            records.extend(dict(split=split,variant=label,**p) for p in points)
            records.append(dict(split=split,variant=label,highlight=True,**hard))
    path=draw(records,tmp_path/'pareto','Synthetic check')
    assert path.stat().st_size>1000 and path.with_suffix('.csv').is_file()
