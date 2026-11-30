"""Only selected missing files are fetched, concurrently, with quiet file bars."""
import threading
from pathlib import Path

import pytest


def test_selected_downloads_use_eight_workers_and_reuse_existing(tmp_path,monkeypatch):
    import huggingface_hub
    from internvl_benchmark.cache import _resolve_images
    frames=[[f'data/nuscenes/samples/cam{j}/f{i}.jpg' for j in range(6)] for i in range(2)]
    existing=tmp_path/'nuscenes/samples/cam0/f0.jpg'
    existing.parent.mkdir(parents=True);existing.write_bytes(b'existing')
    lock=threading.Lock();gate=threading.Barrier(8);calls=[];active=0;peak=0
    def download(repo_id,filename,**kwargs):
        nonlocal active,peak
        with lock:
            position=len(calls);calls.append(filename);active+=1;peak=max(peak,active)
        if position<8:gate.wait(timeout=5)
        path=Path(kwargs['local_dir'])/filename
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'download')
        with lock:active-=1
        return str(path)
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',download)
    result=_resolve_images(frames,'',tmp_path,download_workers=8)
    assert peak==8 and len(result)==12 and len(calls)==11
    assert 'nuscenes/samples/cam0/f0.jpg' not in calls
    assert existing.read_bytes()==b'existing'
    assert _resolve_images(frames,'',tmp_path,download_workers=8)==result
    assert len(calls)==11


def test_retry_respects_rate_limit_and_restores_hub_progress(tmp_path,monkeypatch):
    import huggingface_hub
    from huggingface_hub.utils import are_progress_bars_disabled
    from requests import HTTPError,Response
    from internvl_benchmark.cache import _resolve_images
    frames=[[f'data/cam{j}/f.jpg' for j in range(6)]]
    seen={};lock=threading.Lock()
    before={n:are_progress_bars_disabled(n) for n in ('huggingface_hub.http_get','huggingface_hub.xet_get')}
    def download(repo_id,filename,**kwargs):
        assert are_progress_bars_disabled('huggingface_hub.http_get')
        with lock:
            seen[filename]=seen.get(filename,0)+1;first=seen[filename]==1
        if first:
            response=Response();response.status_code=429;response.headers['Retry-After']='0'
            raise HTTPError('rate limit',response=response)
        path=Path(kwargs['local_dir'])/filename
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'file')
        return str(path)
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',download)
    result=_resolve_images(frames,'',tmp_path,download_workers=8)
    assert len(result)==6 and all(n==2 for n in seen.values())
    assert before=={n:are_progress_bars_disabled(n) for n in before}


def test_permanent_http_error_not_retried(tmp_path,monkeypatch):
    import huggingface_hub
    from requests import HTTPError,Response
    from internvl_benchmark.cache import _resolve_images
    calls=[]
    def missing(*args,**kwargs):
        calls.append(kwargs.get('filename',args[1] if len(args)>1 else None))
        response=Response();response.status_code=404
        raise HTTPError('missing',response=response)
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',missing)
    with pytest.raises(HTTPError):
        _resolve_images([[f'data/cam{i}/f.jpg' for i in range(6)]],'',tmp_path,download_workers=1)
    assert len(calls)<=6
    assert len(set(calls))==len(calls)


def test_aggregate_progress_does_not_wait_for_first_slow_image(tmp_path,monkeypatch):
    import huggingface_hub,tqdm.auto
    from internvl_benchmark.cache import _resolve_images
    started=threading.Event();progress_seen=threading.Event();updated=[]
    class Progress:
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def set_postfix(self,**kwargs):pass
        def update(self,count):updated.append(count);progress_seen.set()
    def download(repo,filename,**kwargs):
        if 'cam0/' in filename:
            started.set()
            assert progress_seen.wait(3),'Progress incorrectly waits for the first download'
        else:
            assert started.wait(3)
        path=Path(kwargs['local_dir'])/filename
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'file')
        return str(path)
    monkeypatch.setattr(huggingface_hub,'hf_hub_download',download)
    monkeypatch.setattr(tqdm.auto,'tqdm',Progress)
    result=_resolve_images([[f'data/cam{i}/f.jpg' for i in range(6)]],'',tmp_path)
    assert len(result)==sum(updated)==6
