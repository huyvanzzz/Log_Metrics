import json
import numpy as np
import pytest
from internvl_benchmark.cache import frame_key, _build_frames, validate_cache, open_cache

def test_frame_key_order_and_path_safety():
    paths=[f'data/nuscenes/samples/c{i}/a.jpg' for i in range(6)]
    assert frame_key(paths)==frame_key([p.replace('/','\\') for p in paths])
    with pytest.raises(ValueError): frame_key(['../escape']*6)

def test_resume_validate_and_corruption(tmp_path):
    frames=[[f'data/f{i}/{j}.jpg' for j in range(6)] for i in range(2)]
    calls=[]
    def extract(paths):
        calls.append(paths)
        return np.ones((6,2,3),dtype=np.float16)*len(calls)
    _build_frames(tmp_path,frames,{'revision':'pinned'},extract,geometry=(6,2,3))
    receipt=validate_cache(tmp_path,model_identity={'revision':'pinned'},frame_paths=frames)
    assert open_cache(receipt)[1].shape==(6,2,3)
    _build_frames(tmp_path,frames,{'revision':'pinned'},extract,geometry=(6,2,3))
    assert len(calls)==2
    payload=tmp_path/'projected.npy'
    with payload.open('r+b') as f:
        f.seek(-1,2); f.write(b'X')
    with pytest.raises(ValueError): validate_cache(tmp_path,model_identity={'revision':'pinned'})
    with pytest.raises(ValueError): open_cache(receipt)

def test_interrupted_resume_and_nonfinite(tmp_path):
    frames=[[f'data/f{i}/{j}.jpg' for j in range(6)] for i in range(2)]
    def fail(paths):
        if '/f1/' in paths[0]: raise RuntimeError('interrupted')
        return np.ones((6,2,3),np.float16)
    with pytest.raises(RuntimeError): _build_frames(tmp_path,frames,{},fail,geometry=(6,2,3))
    calls=[]
    def resume(paths):
        calls.append(paths); return np.ones((6,2,3),np.float16)
    _build_frames(tmp_path,frames,{},resume,geometry=(6,2,3))
    assert len(calls)==1

def test_artifacts_local_no_images_download(tmp_path,monkeypatch):
    from internvl_benchmark.artifacts import resolve_artifacts
    model=tmp_path/'model';model.mkdir()
    (model/'config.json').write_text('{}')
    (model/'model.safetensors').write_bytes(b'weights')
    (model/'tokenizer.json').write_text('{}')
    prepared=tmp_path/'test.jsonl';prepared.write_text('{}\n')
    from internvl_benchmark.cache import _hash
    monkeypatch.setattr('internvl_benchmark.artifacts.PREPARED_SHA256',_hash(prepared))
    monkeypatch.setattr('internvl_benchmark.artifacts.PINNED_FILES',{'model.safetensors':{'size':7,'sha256':_hash(model/'model.safetensors')}})
    result=resolve_artifacts(tmp_path/'out',checkpoint=str(model),prepared_input=str(prepared),image_input='')
    assert result['prepared_file']==str(prepared.resolve())
    assert result['model_identity']['weight_hashes']['model.safetensors']
    assert result['image_input']==''

def test_nonfinite_projected_features_are_rejected(tmp_path):
    frames=[[f'data/{j}.jpg' for j in range(6)]]
    with pytest.raises(ValueError,match='Invalid projected'):
        _build_frames(tmp_path,frames,{},lambda _:np.full((6,2,3),np.nan,np.float16),geometry=(6,2,3))

def test_complete_cache_skips_image_and_model_loading(tmp_path,monkeypatch):
    import internvl_benchmark.cache as cache
    frames=[[f'data/{j}.jpg' for j in range(6)]]
    cache_dir=tmp_path/'cache'
    _build_frames(cache_dir,frames,{},lambda _:np.ones((6,2,3),np.float16),geometry=(6,2,3))
    prepared=tmp_path/'test.jsonl'
    prepared.write_text(json.dumps({'camera_paths':frames[0]})+'\n')
    cfg=tmp_path/'build.json'
    cfg.write_text(json.dumps({'model_dir':'absent','model_identity':{},'prepared_file':str(prepared),'output_cache':str(cache_dir)}))
    monkeypatch.setattr(cache,'_resolve_images',lambda *args:pytest.fail('Should skip image resolution'))
    assert cache.build_cache(cfg)['manifest']['complete']

def test_mismatched_model_and_frame_order_rejected(tmp_path):
    frames=[[f'data/f{i}/{j}.jpg' for j in range(6)] for i in range(2)]
    _build_frames(tmp_path,frames,{'revision':'one'},lambda _:np.ones((6,2,3),np.float16),geometry=(6,2,3))
    with pytest.raises(ValueError):validate_cache(tmp_path,model_identity={'revision':'two'})
    with pytest.raises(ValueError):validate_cache(tmp_path,model_identity={'revision':'one'},frame_paths=frames[::-1])

def test_manifest_must_cover_every_frame_hash(tmp_path):
    from internvl_benchmark.cache import _json
    frames=[[f'data/{j}.jpg' for j in range(6)]]
    _build_frames(tmp_path,frames,{},lambda _:np.ones((6,2,3),np.float16),geometry=(6,2,3))
    manifest=json.loads((tmp_path/'manifest.json').read_text());manifest['frame_sha256']=[]
    _json(tmp_path/'manifest.json',manifest)
    with pytest.raises(ValueError):validate_cache(tmp_path,model_identity={})

def test_prepared_hash_is_pinned(tmp_path):
    from internvl_benchmark.artifacts import resolve_artifacts
    model=tmp_path/'model';model.mkdir();(model/'config.json').write_text('{}');(model/'model.safetensors').write_bytes(b'x')
    prepared=tmp_path/'test.jsonl';prepared.write_text('{}\n')
    with pytest.raises(ValueError,match='prepared test SHA256'):
        resolve_artifacts(tmp_path/'out',checkpoint=str(model),prepared_input=str(prepared))


def test_native_projection_selects_layer_drops_cls_and_preserves_orientation():
    import torch
    from types import SimpleNamespace
    from internvl_benchmark.cache import _project_native
    class Vision:
        def __call__(self,**kwargs):
            assert kwargs['output_hidden_states']
            grid=torch.arange(17.).reshape(1,17,1)
            return SimpleNamespace(hidden_states=(grid,grid+100))
    cfg={'select_layer':0,'downsample_ratio':.5,'ps_version':'v2'}
    actual=_project_native(Vision(),torch.nn.Identity(),cfg,torch.empty(1))
    expected=torch.tensor([[[1.,2.,5.,6.],[3.,4.,7.,8.],[9.,10.,13.,14.],[11.,12.,15.,16.]]])
    assert torch.equal(actual,expected)

def test_model_identity_rejects_unpinned_local_weights(tmp_path):
    from internvl_benchmark.artifacts import model_identity
    (tmp_path/'model.safetensors').write_bytes(b'not pinned')
    with pytest.raises(ValueError,match='Pinned checkpoint'):
        model_identity(tmp_path)

def test_native_method_oracle_executes_source_without_model_constructor(tmp_path):
    import torch
    from internvl_benchmark.cache import _native_oracle
    (tmp_path/'modeling_internvl_chat.py').write_text('class InternVLChatModel:\n    def __init__(self):\n        raise RuntimeError("must not construct LLM")\n    def pixel_shuffle(self,x,scale_factor=.5):\n        return x+1\n    def extract_feature(self,pixel_values):\n        return self.mlp1(self.pixel_shuffle(pixel_values))\n')
    oracle=_native_oracle(tmp_path,None,lambda x:x*2,{'select_layer':-1,'downsample_ratio':.5,'ps_version':'v2'})
    assert torch.equal(oracle(torch.tensor([2.])),torch.tensor([6.]))

def test_model_identity_rejects_extra_weight_shards(tmp_path):
    from internvl_benchmark.artifacts import model_identity
    import hashlib
    (tmp_path/'model.safetensors').write_bytes(b'x')
    (tmp_path/'extra.safetensors').write_bytes(b'y')
    expected={'model.safetensors':{'size':1,'sha256':hashlib.sha256(b'x').hexdigest()}}
    with pytest.raises(ValueError,match='weight files'):
        model_identity(tmp_path,_expected_manifest=expected)


def test_resume_retains_native_parity_after_last_frame_commit(tmp_path):
    import internvl_benchmark.cache as cache
    frames=[[f'data/{j}.jpg' for j in range(6)]]
    def extract(_):return np.ones((6,2,3),np.float16)
    extract.parity={'native_extract_feature':'bitwise_equal'}
    cache._build_frames(tmp_path,frames,{},extract,geometry=(6,2,3))
    (tmp_path/'manifest.json').unlink()
    def forbidden(_):pytest.fail('Committed frame must not be extracted again')
    receipt=cache._build_frames(tmp_path,frames,{},forbidden,geometry=(6,2,3))
    assert receipt['manifest']['native_parity']==extract.parity


def test_production_cache_must_have_native_geometry_and_source_proof(tmp_path):
    from internvl_benchmark.config import MODEL_ID
    frames=[[f'data/{j}.jpg' for j in range(6)]]
    _build_frames(tmp_path,frames,{'model_id':MODEL_ID},lambda _:np.ones((6,2,3),np.float16),geometry=(6,2,3))
    with pytest.raises(ValueError,match='geometry|provenance'):
        validate_cache(tmp_path,model_identity={'model_id':MODEL_ID})
