import json
import numpy as np
import pytest


def test_legacy_test_cache_is_validated_without_editing_manifest(tmp_path):
    from internvl_benchmark.cache import _build_frames,CacheReader
    from internvl_analysis.cache import validate_analysis_cache,cache_identity
    frames=[[f'data/frame{i}/camera{c}.jpg' for c in range(6)] for i in range(2)]
    _build_frames(tmp_path,frames,{},lambda _:np.ones((6,2,3),dtype='f2'),geometry=(6,2,3))
    before=(tmp_path/'manifest.json').read_bytes()
    receipt=validate_analysis_cache(tmp_path,model_identity={})
    assert 'fingerprint' not in receipt['manifest']
    assert cache_identity(receipt)['format']=='internvl-test-projected-v1'
    assert CacheReader(receipt)[1].shape==(6,2,3)
    assert (tmp_path/'manifest.json').read_bytes()==before
    payload=np.load(tmp_path/'projected.npy',mmap_mode='r+');payload[0]=2;payload.flush();del payload
    with pytest.raises(ValueError,match='checksum'):validate_analysis_cache(tmp_path,model_identity={})


def test_all_split_cache_keeps_strict_manifest_fingerprint(tmp_path):
    from internvl_lora.cache import initialize_cache,commit_batch,finalize_cache
    from internvl_analysis.cache import validate_analysis_cache,cache_identity
    frames=[[f'data/frame{i}/camera{c}.jpg' for c in range(6)] for i in range(2)]
    config=initialize_cache(tmp_path,frames,{},geometry=(6,2,3))
    for i in range(2):commit_batch(config,i,[i],np.ones((1,6,2,3),dtype='f2'))
    expected=finalize_cache(config)
    receipt=validate_analysis_cache(tmp_path,model_identity={})
    assert cache_identity(receipt)==expected['manifest']['fingerprint']
    path=tmp_path/'manifest.json';m=json.loads(path.read_text());m['shape'][0]=3;path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='fingerprint'):validate_analysis_cache(tmp_path,model_identity={})


def test_unknown_schema_is_not_treated_as_legacy(tmp_path):
    from internvl_analysis.cache import validate_analysis_cache
    (tmp_path/'manifest.json').write_text(json.dumps(dict(schema='unknown',complete=True)))
    with pytest.raises(ValueError,match='schema'):validate_analysis_cache(tmp_path,model_identity={})


def test_legacy_production_provenance_is_not_bypassed(tmp_path):
    from internvl_benchmark.cache import _build_frames
    from internvl_benchmark.config import MODEL_ID
    from internvl_analysis.cache import validate_analysis_cache
    frames=[[f'data/camera{c}.jpg' for c in range(6)]]
    _build_frames(tmp_path,frames,{},lambda _:np.ones((6,2,3),dtype='f2'),geometry=(6,2,3))
    model=dict(model_id=MODEL_ID,config_code_tokenizer_hashes={'modeling_internvl_chat.py':'expected-code'})
    path=tmp_path/'manifest.json';m=json.loads(path.read_text());m.update(model_identity=model,shape=[189,6,256,2048])
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='provenance'):validate_analysis_cache(tmp_path,model_identity=model)
