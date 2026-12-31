"""No-router allocation correctness and standalone official notebook wiring."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import zlib

import nbformat
import numpy as np
import pytest

from internvl_router_nll_oracle.official import CAMERAS,load_nll,degradation,allocate,find_nll

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT/'notebooks/kaggle_router_layer17_true_nll_official.ipynb'
REVISION = 'cc60b773698c4d95705acb7632256f105105967a'


def fixture(tmp_path):
    cams = {'CAM_'+name.upper().replace('-','_'):f'{name}.jpg' for name in CAMERAS}
    qa = dict(Q='What is here?',A='A car.',nll_ref=.2,
              **{f'nll_{k}':v for k,v in zip([8,16,32,64,128,256,512],[.5,.4,.3,.2,.1,.15,.19])})
    table = [[qa,cams]]
    path = tmp_path/'router_nll.json'
    path.write_text(json.dumps(table),encoding='utf8')
    (tmp_path/'manifest.json').write_text(json.dumps(dict(policy=dict(reference_source='full_generation',target_layers=[17],model={'revision':'r'},targets_sha256='attn'))))
    official = [dict(sample_id='test-0',eval_id=0,split='test',question=qa['Q'],answer=qa['A'],
                     camera_paths={name:cams['CAM_'+name.upper().replace('-','_')] for name in CAMERAS})]
    return path,table,official


def test_labels_align_and_signed_delta_is_clipped_only_for_degradation(tmp_path):
    path,table,official = fixture(tmp_path)
    nll,audit = load_nll(path,official,expected_count=1,model_identity={'revision':'r'},attention_sha='attn')
    assert nll.shape==(1,8) and nll[0,5]<nll[0,0]
    np.testing.assert_allclose(degradation(nll)[0,:3],1-np.exp(-np.array([.3,.2,.1])))
    np.testing.assert_array_equal(degradation(nll)[0,3:],np.zeros(4))
    assert audit['provenance_verified'] and audit['count']==1
    with pytest.raises(ValueError,match='model differs'):
        load_nll(path,official,expected_count=1,model_identity={'revision':'wrong'})
    with pytest.raises(ValueError,match='attention differs'):
        load_nll(path,official,expected_count=1,attention_sha='wrong')
    official[0]['camera_paths']['Front']='wrong.jpg'
    with pytest.raises(ValueError,match='mismatch at row 0'):
        load_nll(path,official,expected_count=1)


def test_rejects_partial_nonfinite_wrong_reference_and_bad_export(tmp_path):
    path,table,official = fixture(tmp_path)
    with pytest.raises(ValueError,match='Expected all 16817'):
        load_nll(path,official)
    (tmp_path/'export.json').write_text(json.dumps(dict(sha256='wrong')))
    with pytest.raises(ValueError,match='checksum'):
        load_nll(path,official,expected_count=1)
    (tmp_path/'export.json').unlink()
    table[0][0]['nll_8']=float('nan')
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError,match='finite'):
        load_nll(path,official,expected_count=1)
    table[0][0]['nll_8']=.5
    path.write_text(json.dumps(table))
    (tmp_path/'manifest.json').write_text(json.dumps(dict(policy=dict(reference_source='ground_truth',target_layers=[17]))))
    with pytest.raises(ValueError,match='generation-reference'):
        load_nll(path,official,expected_count=1)


def test_allocation_uses_true_labels_and_real_pinned_allocator(monkeypatch):
    # Execute the Torch-free pinned policy, with only its numeric dependencies supplied.
    raw = subprocess.check_output(['git','-c',f'safe.directory={ROOT.as_posix()}','show',f'{REVISION}:internvl_router_reg/policy.py'],cwd=ROOT).decode()
    tree = ast.parse(raw)
    functions = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('choose','mean_k','calibrate_lambda')]
    import math
    ns = dict(np=np,math=math,K_ARRAY=np.array([8,16,32,64,128,256,512]),LAMBDA_BOUNDS=(1e-6,1e3),LAMBDA_ITERATIONS=80)
    exec(compile(ast.Module(body=functions,type_ignores=[]),'pinned_policy','exec'),ns)
    module = ModuleType('internvl_router_reg.policy')
    module.calibrate_lambda = ns['calibrate_lambda']
    module.cost_matrix = lambda p:np.tile(np.array([.01,.02,.03,.04,.05,.06,.07]),(len(p),1))
    monkeypatch.setitem(sys.modules,'internvl_router_reg.policy',module)
    nll = np.tile(np.r_[0.,-np.log1p(-np.array([.7,.5,.3,.15,.1,.07,.05]))],(3,1))
    chosen,fit = allocate(nll,np.full(3,2000),64)
    np.testing.assert_array_equal(chosen,np.full(3,3))
    assert fit['mean_k']==64 and fit['router_tflops']==0
    assert fit['measured_deg_pct']==pytest.approx(15.)
    assert fit['total_tflops']==pytest.approx(.04)
    assert fit['histogram']['64']==3
    with pytest.raises(ValueError,match='full-prompt'):
        allocate(nll,[10,10,10],64)


def test_real_official_export_and_pinned_sample_ids_match():
    from internvl_router_nll_oracle.official import KNOWN_LABELS_SHA
    path = ROOT/'docs/router-result/data-router-generation/router-generation-official-test/router_nll.json'
    table = json.loads(path.read_text(encoding='utf8'))
    rows = [dict(sample_id=f'test-{i}',eval_id=i,split='test',question=qa['Q'],answer=qa['A'],
                 camera_paths={name:cams['CAM_'+name.upper().replace('-','_')] for name in CAMERAS})
            for i,(qa,cams) in enumerate(table)]
    nll,audit = load_nll(path,rows)
    assert audit['known_official_export'] and audit['labels_sha256']==KNOWN_LABELS_SHA
    assert nll.shape==(16817,8)


def test_notebook_payload_compiles_and_contains_no_router_training():
    nb = nbformat.read(NB,as_version=4)
    nbformat.validate(nb)
    cells = [c.source for c in nb.cells if c.cell_type=='code']
    for cell in nb.cells:
        if cell.cell_type=='code':
            compile(cell.source,cell.id,'exec')
            assert cell.execution_count is None and cell.outputs==[]
    setup = next(c for c in cells if 'BUILD_ID =' in c)
    encoded = next(ast.literal_eval(n.args[0]) for n in ast.walk(ast.parse(setup))
                   if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='b64decode')
    files = json.loads(zlib.decompress(base64.b64decode(encoded)))
    for name,code in files.items():
        if name.endswith('.py'):
            compile(code,name,'exec')
    assert files['internvl_router_nll_oracle/official.py']==(ROOT/'internvl_router_nll_oracle/official.py').read_text(encoding='utf8')
    config = next(c for c in cells if 'TARGET_MEAN_KS=' in c)
    assert 'TARGET_MEAN_KS=(64,)' in config
    rest = '\n'.join(c for c in cells if c!=setup)
    assert 'parallel_generate(WORK,OFFICIAL,SOURCE,max_gpus=2,name=name)' in rest
    assert "classes,fit=allocate(nll,prompt_lengths,budget)" in rest
    assert 'generation_nll(' not in rest and 'run_generation(' not in rest
    assert 'train_job(' not in rest and 'load_router(' not in rest and 'prepare_train(' not in rest
    assert 'router_tflops=0.' in rest and 'official_summary.csv' in rest
    # Execution identity and allocation labels both participate in resume/selection identity.
    assert "canonical_sha256" in rest and 'budgets=list(TARGET_MEAN_KS)' in rest


def test_builder_reproduces_notebook():
    sys.path.insert(0,str(ROOT/'scripts'))
    try:
        from build_router_true_nll_official_notebook import build
        before = hashlib.sha256(NB.read_bytes()).hexdigest()
        build()
        assert hashlib.sha256(NB.read_bytes()).hexdigest()==before
    finally:
        sys.path.remove(str(ROOT/'scripts'))
