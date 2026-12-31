"""Selection invariants, geometry, count-aware costs and packaged experiment wiring."""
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

from internvl_router_token_inputs import VARIANTS
from internvl_router_token_inputs.selection import (importance_order,random_indices,pool_plan,
                                                    pool_frame,selected_geometry,region_ids)
from internvl_router_token_inputs.report import router_cost

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT/'notebooks/kaggle_router_layer17_token_inputs_e3_e8.ipynb'


def files_in_notebook():
    nb = nbformat.read(NB,as_version=4)
    setup = next(c.source for c in nb.cells if c.cell_type=='code' and 'BUILD_ID =' in c.source)
    encoded = next(ast.literal_eval(n.args[0]) for n in ast.walk(ast.parse(setup))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='b64decode')
    return json.loads(zlib.decompress(base64.b64decode(encoded)))


def test_exact_importance_global_prefixes_and_stable_ties():
    scores = np.zeros((2,1536),np.float32)
    scores[0,1400:1410] = 2
    scores[0,100:120] = 1
    order = importance_order(scores)
    np.testing.assert_array_equal(order[0,:10],np.arange(1400,1410))
    np.testing.assert_array_equal(order[0,10:30],np.arange(100,120))
    np.testing.assert_array_equal(order[1],np.arange(128))
    for count in (9,32,64,128):
        chosen = np.sort(order[:,:count],axis=1)
        assert chosen.shape==(2,count)
        assert np.all(np.diff(chosen,axis=1)>0)
    assert len(set((order[0,:9]//256).tolist()))==1  # global selection may omit five cameras
    bad = scores.copy();bad[0,0]=np.nan
    with pytest.raises(ValueError,match='finite'):
        importance_order(bad)


def test_random_is_batch_order_and_epoch_independent_without_replacement():
    rows = np.array([5,100,13])
    selected = random_indices(rows,64,42,0)
    perm = np.array([2,0,1])
    np.testing.assert_array_equal(selected[perm],random_indices(rows[perm],64,42,0))
    assert np.all(np.diff(selected.astype(int),axis=1)>0)
    assert not np.array_equal(selected,random_indices(rows,64,43,0))
    assert not np.array_equal(selected,random_indices(rows,64,42,1))


def test_adaptive96_is_original_four_by_four_pooling_and64_keeps_cameras_separate():
    frame = np.arange(6*256*3,dtype=np.float32).reshape(6,16,16,3)
    actual = pool_frame(frame,96)
    expected = np.stack([frame[c,y:y+4,x:x+4].mean((0,1))
        for c in range(6) for y in range(0,16,4) for x in range(0,16,4)]).astype(np.float16)
    np.testing.assert_array_equal(actual,expected)
    groups,cameras,weights = pool_plan(96)
    np.testing.assert_array_equal(weights,np.tile(np.eye(16),(6,1)))
    assert all(len(g)==16 for g in groups)
    groups,cameras,weights = pool_plan(64)
    assert len(groups)==64
    np.testing.assert_array_equal(np.bincount(cameras),[11,11,11,11,10,10])
    np.testing.assert_allclose(weights.sum(1),1,atol=1e-6)
    for indices,camera in zip(groups,cameras,strict=True):
        assert np.all(indices//256==camera)
    # Constant-camera features must survive all adaptive pooling bins exactly.
    constant = np.broadcast_to(np.arange(6)[:,None,None],(6,256,2))
    np.testing.assert_array_equal(pool_frame(constant,64)[:,0],cameras)


def test_selected_token_geometry_uses_original_camera_and_mp4_region():
    indices = np.array([[0,15,16,63,64,255,256,1535]])
    cameras,weights = selected_geometry(indices)
    np.testing.assert_array_equal(cameras,[[0,0,0,0,0,0,1,5]])
    np.testing.assert_array_equal(region_ids(indices),[[0,3,0,3,4,15,0,15]])
    np.testing.assert_array_equal(weights.argmax(-1),region_ids(indices))
    np.testing.assert_array_equal(weights.sum(-1),np.ones_like(indices))


def test_all_seven_counts_and_e1_matmul_cost():
    assert len(VARIANTS)==7
    assert sorted(v[1] for v in VARIANTS.values())==[9,32,64,64,64,96,128]
    length = np.array([1,50,119])
    n = length+97
    baseline = 2*(length+96)*2048*256+2*(8*n*256**2+4*n*n*256+4*n*256*512)+2*(256*64+64*7)
    np.testing.assert_array_equal(router_cost('E4_pool96',length),baseline)
    np.testing.assert_array_equal(router_cost('E3_random64',length),router_cost('E5_top64',length))
    assert np.all(router_cost('E8_top9',length)<router_cost('E6_top32',length))
    assert np.all(router_cost('E7_top128',length)>baseline)


def test_attention_resolver_requires_exact_target_sha(tmp_path,monkeypatch):
    # The resolver itself is Torch-free; stub only the unavailable pinned store import.
    store = ModuleType('internvl_benchmark.store')
    store.read_json = lambda p:json.loads(Path(p).read_text())
    store.atomic_json = lambda *a:None
    store.digest = lambda p:None
    monkeypatch.setitem(sys.modules,'internvl_benchmark.store',store)
    import importlib.util
    spec = importlib.util.spec_from_file_location('internvl_router_token_inputs.prepare_test',ROOT/'internvl_router_token_inputs/prepare.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tmp_path/'alpha07-router-cache-layer17'/'target_last_layer17'
    target.mkdir(parents=True)
    (target/'targets.npy').write_bytes(b'placeholder')
    receipt = dict(policy=dict(layers=[17],subset_id='qa-order'),targets_sha256='correct')
    (target/'manifest.json').write_text(json.dumps(receipt))
    policy = dict(subset_id='qa-order',targets_sha256='correct')
    assert module.find_target('',policy,tmp_path)==target
    with pytest.raises(ValueError,match='exact alpha07'):
        module.find_target('',dict(policy,targets_sha256='different'),tmp_path)


def test_notebook_compiles_and_binds_compression_to_train_route_and_cost():
    nb = nbformat.read(NB,as_version=4)
    nbformat.validate(nb)
    text = '\n'.join(c.source for c in nb.cells)
    for cell in nb.cells:
        if cell.cell_type=='code':
            compile(cell.source,cell.id,'exec')
            assert cell.outputs==[] and cell.execution_count is None
    files = files_in_notebook()
    for name,code in files.items():
        if name.endswith('.py'):
            compile(code,name,'exec')
    for path in (ROOT/'internvl_router_token_inputs').glob('*.py'):
        assert files['internvl_router_token_inputs/'+path.name]==path.read_text(encoding='utf8')
    training = files['internvl_router_supervision/experiment.py']
    assert "data = Inputs(Path(work),cfg['compression'],'cuda:0',cfg['selection_seed'])" in training
    calls = [n for n in ast.walk(ast.parse(training)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='evaluate']
    assert len(calls)==4 and all(ast.unparse(n.args[-1])=="cfg['compression']" for n in calls)
    official = files['internvl_router_supervision/official.py']
    assert "router_cost(variant,np.diff(a['q_offsets']))" in official
    assert "expected_variant=expected_variant" in official
    assert "spec=dict(stage=1,method='T0',loss='mse')" in text
    assert 'official_selection(TEST,PROJECTED_CACHE_INPUT,reader,STAGE)' in text
    assert 'parallel_generate(TEST,OFFICIAL,SOURCE,max_gpus=2,name=name)' in text
    assert 'BCE_CHECKPOINT_INPUT' not in text
    assert "FEATURE_INPUT=''" in text


def test_builder_is_reproducible():
    sys.path.insert(0,str(ROOT/'scripts'))
    try:
        from build_router_token_inputs_notebook import build
        before = hashlib.sha256(NB.read_bytes()).hexdigest()
        build()
        assert hashlib.sha256(NB.read_bytes()).hexdigest()==before
    finally:
        sys.path.remove(str(ROOT/'scripts'))


def test_official_reload_rejects_swapped_same_shape_compression(tmp_path,monkeypatch):
    ns = {}
    exec(files_in_notebook()['internvl_router_supervision/official.py'],ns)
    job = dict(mode='E1',spec=dict(method='T0',loss='mse'),config=dict(compression='E3_random64'))
    dataset = dict(nll='n',pool=4,split_sha='s',files={n:n for n in ('embedding.npy','vocab.npy','pooled.npy')})
    state = dict(identity=dict(job=job,dataset=dataset),model={},epoch=4)
    module = ModuleType('torch');module.load=lambda *a,**k:state
    monkeypatch.setitem(sys.modules,'torch',module)
    data = ModuleType('internvl_router_crb.data');data.MAX_Q=119
    monkeypatch.setitem(sys.modules,'internvl_router_crb.data',data)

    class Model:
        def load_state_dict(self,weights,strict):
            assert strict

        def eval(self):
            return self

        def to(self,device):
            return self

    factory = ModuleType('internvl_router_token_inputs.model')
    factory.make_model=lambda mode,max_question:Model()
    monkeypatch.setitem(sys.modules,'internvl_router_token_inputs.model',factory)
    (tmp_path/'job.json').write_text(json.dumps(job),encoding='utf8')
    _,epoch=ns['load_router'](tmp_path,dataset,'mse',device='cpu',method='T0',expected_variant='E3_random64')
    assert epoch==4
    with pytest.raises(ValueError,match='compression variant'):
        ns['load_router'](tmp_path,dataset,'mse',method='T0',expected_variant='E5_top64')


def test_pareto_renders_all_seven_variants_and_two_controls(tmp_path,monkeypatch):
    from internvl_router_token_inputs.report import plot
    from internvl_router_supervision.targets import degradation
    arrays = dict(split=np.array([1,1,2,2]),delta=np.tile(np.linspace(.8,.1,7),(4,1)),
                  prompt_length=np.full(4,2000),q_offsets=np.arange(5)*3)
    data=ModuleType('internvl_router.data');data.load_dataset=lambda p:dict(arrays=arrays)
    policy=ModuleType('internvl_router_reg.policy')
    policy.cost_matrix=lambda p:np.tile(np.linspace(.1,.7,7),(len(p),1))
    policy.calibrate_lambda=lambda p,c,b:dict(classes=np.full(len(p),3),mean_k=64.)
    store=ModuleType('internvl_benchmark.store');store.read_json=lambda p:json.loads(Path(p).read_text())
    for name,module in [('internvl_router.data',data),('internvl_router_reg.policy',policy),('internvl_benchmark.store',store)]:
        monkeypatch.setitem(sys.modules,name,module)
    output=tmp_path/'output';output.mkdir()
    for variant in VARIANTS:
        folder=output/'models'/variant;folder.mkdir(parents=True)
        for split,index in (('val',1),('test',2)):
            rows=np.flatnonzero(arrays['split']==index)
            np.savez(folder/f'{split}_predictions.npz',rows=rows,cost=degradation(arrays['delta'][rows]))
        (folder/'history.json').write_text(json.dumps([dict(epoch=1,loss=.01,deg_pct=2.)]))
    image=plot(tmp_path,output,tuple(VARIANTS),64)
    assert image.stat().st_size>1000
    assert (output/'pareto_mean_k.png').stat().st_size>1000
    import csv
    with (output/'pareto.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    assert set(row['variant'] for row in rows)==set(VARIANTS)|{'Hard top-K','Oracle (label-aware)'}
