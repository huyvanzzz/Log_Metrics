import numpy as np
import pytest
from internvl_lora.cache import initialize_cache, commit_batch, finalize_cache, validate_cache, open_cache

def test_disjoint_resume_finalize_and_corruption(tmp_path):
    cfg=initialize_cache(tmp_path, [{'Front':'a','Front-Left':'b','Front-Right':'c','Back':'d','Back-Left':'e','Back-Right':str(i)} for i in range(3)], {'fixture':1}, geometry=(6,2,3))
    commit_batch(cfg,0,[0,2],np.ones((2,6,2,3),dtype=np.float16),profile={'batch_size':2})
    with pytest.raises(ValueError,match='shard'): commit_batch(cfg,1,[0],np.ones((1,6,2,3),dtype=np.float16))
    with pytest.raises(ValueError,match='coverage'):finalize_cache(cfg)
    commit_batch(cfg,1,[1],np.ones((1,6,2,3),dtype=np.float16),profile={'batch_size':1})
    receipt=finalize_cache(cfg)
    assert open_cache(receipt)[0].shape==(6,2,3)
    assert validate_cache(tmp_path)['manifest']['complete']
    a=np.load(tmp_path/'projected.npy',mmap_mode='r+');a[0]=0;a.flush()
    with pytest.raises(ValueError,match='checksum'):validate_cache(tmp_path)

def test_publish_allowlist_hardlink_and_receipt_change(tmp_path):
    from internvl_lora.publishing import _stage, PAYLOAD, PublishError
    cfg=initialize_cache(tmp_path/'cache',[{'Front':'a','Front-Left':'b','Front-Right':'c','Back':'d','Back-Left':'e','Back-Right':'f'}],{},geometry=(6,1,1))
    commit_batch(cfg,0,[0],np.ones((1,6,1,1),dtype=np.float16));receipt=finalize_cache(cfg)
    root=tmp_path/'cache';(root/'train.jsonl').write_text('PRIVATE')
    stage=_stage(root,'owner/cache','source')
    assert {p.name for p in stage.iterdir()}==set(PAYLOAD)|{'dataset-metadata.json'}
    import os
    assert os.path.samefile(stage/'projected.npy',root/'projected.npy')
    (stage/'qa.json').write_text('PRIVATE')
    with pytest.raises(PublishError,match='allowlist'):_stage(root,'owner/cache','source')
    (root/'index.json').write_text('{}')
    with pytest.raises(ValueError,match='changed'):open_cache(receipt)

def test_corrupt_committed_batch_refuses_resume(tmp_path):
    cfg=initialize_cache(tmp_path,[{'Front':'a','Front-Left':'b','Front-Right':'c','Back':'d','Back-Left':'e','Back-Right':'f'}],{},geometry=(6,1,1))
    commit_batch(cfg,0,[0],np.ones((1,6,1,1),dtype=np.float16))
    a=np.load(tmp_path/'projected.npy',mmap_mode='r+');a[0]=0;a.flush()
    with pytest.raises(ValueError,match='checksum'):finalize_cache(cfg)

def test_orphan_payload_is_never_overwritten(tmp_path):
    (tmp_path/'projected.npy').write_bytes(b'keep me')
    with pytest.raises(ValueError,match='orphan|unrecognized|Incomplete'):
        initialize_cache(tmp_path,[],{},geometry=(6,1,1))
    assert (tmp_path/'projected.npy').read_bytes()==b'keep me'

def test_validation_reuses_stat_receipt_without_full_hash(tmp_path,monkeypatch):
    import internvl_lora.cache as cache
    cfg=initialize_cache(tmp_path,[{'Front':'a','Front-Left':'b','Front-Right':'c','Back':'d','Back-Left':'e','Back-Right':'f'}],{},geometry=(6,1,1))
    commit_batch(cfg,0,[0],np.ones((1,6,1,1),dtype=np.float16));receipt=finalize_cache(cfg)
    monkeypatch.setattr(cache,'_hash',lambda p:pytest.fail('unchanged validated cache was rehashed'))
    assert validate_cache(tmp_path)==receipt

@pytest.mark.parametrize('mutation', ['missing_hash','row_bound','fingerprint'])
def test_malformed_batch_receipt_rejected(tmp_path,mutation):
    import json
    cfg=initialize_cache(tmp_path,[{'Front':'a','Front-Left':'b','Front-Right':'c','Back':'d','Back-Left':'e','Back-Right':'f'}],{},geometry=(6,1,1))
    commit_batch(cfg,0,[0],np.ones((1,6,1,1),dtype=np.float16))
    p=next((tmp_path/'receipts').glob('*.json'));r=json.loads(p.read_text())
    if mutation=='missing_hash':r['hashes']=[]
    elif mutation=='row_bound':r['rows']=[-2]
    else:r['fingerprint']='invalid'
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='receipt|fingerprint'):finalize_cache(cfg)

def test_validate_readonly_input_returns_receipt(tmp_path,monkeypatch):
    import errno
    import internvl_lora.cache as cache
    cfg=initialize_cache(tmp_path,[{'Front':'a','Front-Left':'b','Front-Right':'c','Back':'d','Back-Left':'e','Back-Right':'f'}],{},geometry=(6,1,1))
    commit_batch(cfg,0,[0],np.ones((1,6,1,1),dtype=np.float16));finalize_cache(cfg)
    (tmp_path/'.validation.json').unlink()
    def readonly(*args):raise OSError(errno.EROFS,'read only')
    monkeypatch.setattr(cache,'_json',readonly)
    assert validate_cache(tmp_path)['manifest']['complete']

def test_worker_full_and_resume_with_fixture_native_extractor(tmp_path,monkeypatch):
    import sys,types,json
    import internvl_lora.cache_worker as worker
    cameras=('Front','Front-Left','Front-Right','Back','Back-Left','Back-Right')
    frames=[{c:f'{i}/{c}.jpg' for c in cameras} for i in range(8)]
    cfg=initialize_cache(tmp_path,frames,{},geometry=(6,1,1))
    config=json.loads(cfg.read_text());config['model_dir']='fixture';cfg.write_text(json.dumps(config))
    (tmp_path/'images.json').write_text(json.dumps({p:p for f in frames for p in f.values()}))
    cuda=types.SimpleNamespace(reset_peak_memory_stats=lambda:None,synchronize=lambda:None,max_memory_allocated=lambda:1,empty_cache=lambda:None)
    fake_torch=types.SimpleNamespace(cuda=cuda);fake_torch.cuda.OutOfMemoryError=type('OutOfMemoryError',(Exception,),{})
    monkeypatch.setitem(sys.modules,'torch',fake_torch)
    def factory(model,images):
        def extract(paths):return np.ones((len(paths),1,1),dtype=np.float16)
        extract.parity={'fixture':'native'};return extract
    monkeypatch.setattr(worker,'_native_extractor',factory)
    worker.run(cfg,0);worker.run(cfg,1)
    receipt=finalize_cache(cfg)
    assert receipt['manifest']['shape']==[8,6,1,1]
    count=len(list((tmp_path/'receipts').glob('*.json')))
    worker.run(cfg,0);worker.run(cfg,1)
    assert len(list((tmp_path/'receipts').glob('*.json')))==count
    assert np.asarray(open_cache(receipt)[0]).sum()==6

def test_partial_index_cannot_be_remapped(tmp_path):
    cfg=initialize_cache(tmp_path,[{'Front':'a','Front-Left':'b','Front-Right':'c','Back':'d','Back-Left':'e','Back-Right':'f'}],{},geometry=(6,1,1))
    commit_batch(cfg,0,[0],np.ones((1,6,1,1),dtype=np.float16))
    (tmp_path/'index.json').write_text('{"other-frame":0}')
    with pytest.raises(ValueError,match='index'):finalize_cache(cfg)
    assert not (tmp_path/'manifest.json').exists()

def test_launch_check_and_spawn_are_under_one_lock(tmp_path,monkeypatch):
    import contextlib,types
    import internvl_lora.cache as cache
    import filelock
    cfg=initialize_cache(tmp_path,[{'Front':'a','Front-Left':'b','Front-Right':'c','Back':'d','Back-Left':'e','Back-Right':'f'}],{},geometry=(6,1,1))
    held=[];spawned=[]
    @contextlib.contextmanager
    def lock(path):
        held.append(str(path));yield;held.pop()
    monkeypatch.setattr(filelock,'FileLock',lock)
    def popen(*args,**kwargs):
        assert held, 'spawn was outside launch FileLock'
        p=types.SimpleNamespace(pid=100000+len(spawned),poll=lambda:None);spawned.append(p);return p
    monkeypatch.setattr(cache.subprocess,'Popen',popen)
    cache.launch_cache(cfg)
    assert len(spawned)==2
    with pytest.raises(ValueError,match='already running'):cache.launch_cache(cfg)
    assert len(spawned)==2
    for p in spawned:cache._PROCESSES.pop(p.pid,None)

def test_worker_failure_preserves_reason_shard_and_log(tmp_path,monkeypatch):
    import sys,types,json
    import internvl_lora.cache_worker as worker
    from internvl_lora.cache import wait_cache
    cfg=initialize_cache(tmp_path,[{'Front':'a','Front-Left':'b','Front-Right':'c','Back':'d','Back-Left':'e','Back-Right':'f'}],{},geometry=(6,1,1))
    c=json.loads(cfg.read_text());c['model_dir']='fixture';cfg.write_text(json.dumps(c))
    (tmp_path/'images.json').write_text('{}')
    monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace())
    def fail(*args):raise ValueError('native projector parity failed')
    monkeypatch.setattr(worker,'_native_extractor',fail)
    with pytest.raises(ValueError,match='native projector'):worker.run(cfg,0)
    status=json.loads((tmp_path/'worker-0.json').read_text())
    assert status['shard']==0 and 'native projector parity failed' in status['error']
    assert status['log']==str(tmp_path/'worker-0.log')
    with pytest.raises(RuntimeError,match='native projector parity failed.*worker-0.log'):wait_cache(cfg)

def test_resolve_images_fails_fast_on_429_without_sleep_and_resumes(tmp_path,monkeypatch):
    import sys,types,hashlib
    import internvl_lora.cache_worker as worker
    from internvl_lora.sources import IMAGE_REVISION
    names=[f'samples/cam{i}.jpg' for i in range(6)]
    content=b'img-bytes';blob=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
    metas=[types.SimpleNamespace(rfilename=n,size=len(content),lfs=None,blob_id=blob) for n in names]
    hub=types.ModuleType('huggingface_hub')
    hub.HfApi=lambda:types.SimpleNamespace(repo_info=lambda *a,**k:types.SimpleNamespace(sha=IMAGE_REVISION,siblings=metas))
    calls=[];should_fail={'active':True}
    class RateLimitError(RuntimeError):
        response=types.SimpleNamespace(status_code=429,headers={'Retry-After':'120'})
    def download(repo,name,**kwargs):
        calls.append(name)
        if should_fail['active'] and name==names[1]:raise RateLimitError('too many requests')
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content);return str(p)
    hub.hf_hub_download=download
    utils=types.ModuleType('huggingface_hub.utils');utils.disable_progress_bars=lambda:None
    monkeypatch.setitem(sys.modules,'huggingface_hub',hub);monkeypatch.setitem(sys.modules,'huggingface_hub.utils',utils)
    monkeypatch.setattr(worker.time,'sleep',lambda *_a,**_k:pytest.fail('resolve_images must not sleep on error'))
    frames=[[f'data/{n}' for n in names]]
    # Pre-seed 1 valid image so progress/remaining counts are exercised deterministically.
    seeded=tmp_path/names[0];seeded.parent.mkdir(parents=True);seeded.write_bytes(content)
    with pytest.raises(RuntimeError,match=r'samples/cam1\.jpg.*HTTP 429.*Retry-After=120.*progress=.*remaining='):
        worker.resolve_images(frames,'',tmp_path,download_workers=1)
    assert calls.count(names[1])==1
    already_downloaded={n for n in names if (tmp_path/n).is_file()}
    assert names[0] in already_downloaded and names[1] not in already_downloaded
    calls.clear();should_fail['active']=False
    mapping=worker.resolve_images(frames,'',tmp_path,download_workers=2)
    assert len(mapping)==6 and not already_downloaded.intersection(calls)

def test_resolve_images_fails_fast_on_non_429_error_without_retry(tmp_path,monkeypatch):
    import sys,types,hashlib
    import internvl_lora.cache_worker as worker
    from internvl_lora.sources import IMAGE_REVISION
    names=[f'samples/net{i}.jpg' for i in range(6)]
    content=b'img-bytes';blob=hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()
    metas=[types.SimpleNamespace(rfilename=n,size=len(content),lfs=None,blob_id=blob) for n in names]
    hub=types.ModuleType('huggingface_hub')
    hub.HfApi=lambda:types.SimpleNamespace(repo_info=lambda *a,**k:types.SimpleNamespace(sha=IMAGE_REVISION,siblings=metas))
    calls=[]
    def download(repo,name,**kwargs):
        calls.append(name);raise ConnectionError('network reset')
    hub.hf_hub_download=download
    utils=types.ModuleType('huggingface_hub.utils');utils.disable_progress_bars=lambda:None
    monkeypatch.setitem(sys.modules,'huggingface_hub',hub);monkeypatch.setitem(sys.modules,'huggingface_hub.utils',utils)
    monkeypatch.setattr(worker.time,'sleep',lambda *_a,**_k:pytest.fail('resolve_images must not sleep on error'))
    with pytest.raises(RuntimeError,match=r'ConnectionError: network reset.*progress=0/6 valid, remaining=6'):
        worker.resolve_images([[f'data/{n}' for n in names]],'',tmp_path,download_workers=1)
    assert len(calls)==1
