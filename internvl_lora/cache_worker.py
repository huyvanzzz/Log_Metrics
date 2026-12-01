"""Isolated CUDA worker: only native vision/projector are constructed."""
import argparse
import time
from pathlib import Path
import numpy as np
from .cache import _read,_json,_committed,commit_batch,_shard_lock,_config
from internvl_benchmark.cache import _native_extractor,_paths
from .sources import IMAGE_ID,IMAGE_REVISION

def resolve_images(frames,image_input,destination,download_workers=8,*,feature_bytes=0,feature_directory=None):
    from concurrent.futures import ThreadPoolExecutor,as_completed
    from huggingface_hub import HfApi,hf_hub_download
    from huggingface_hub.utils import disable_progress_bars
    import hashlib
    import shutil
    if not 1<=download_workers<=8:raise ValueError('Download concurrency must be 1..8')
    info=HfApi().repo_info(IMAGE_ID,repo_type='dataset',revision=IMAGE_REVISION,files_metadata=True)
    if info.sha!=IMAGE_REVISION:raise ValueError('Image revision mismatch')
    metadata={f.rfilename:f for f in info.siblings};root=Path(image_input or destination);root.mkdir(parents=True,exist_ok=True)
    mapping={}
    for raw in dict.fromkeys(p for f in frames for p in _paths(f)):
        # Explicit known source prefixes; never match by basename.
        candidates={raw,raw.removeprefix('data/'),raw.removeprefix('data/nuscenes/'),'nuscenes/'+raw.removeprefix('data/')}
        matches=sorted(candidates.intersection(metadata))
        if len(matches)!=1:raise ValueError('Ambiguous/missing HF image mapping: '+raw)
        mapping[raw]=matches[0]
    def valid(path,meta):
        if not path.is_file() or path.stat().st_size!=meta.size:return False
        lfs=getattr(meta,'lfs',None)
        expected=(lfs.get('sha256') if isinstance(lfs,dict) else getattr(lfs,'sha256',None)) if lfs else None
        if expected:
            with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
            return actual==expected
        data=path.read_bytes();return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==meta.blob_id
    from tqdm.auto import tqdm
    unique_names=sorted(set(mapping.values()))
    with ThreadPoolExecutor(max_workers=min(16,max(1,len(unique_names)))) as verify_pool:
        checked=list(tqdm(verify_pool.map(lambda n:(n,valid(root/n,metadata[n])),unique_names),total=len(unique_names),desc='Verify images',unit='img'))
    missing=[n for n,ok in checked if not ok]
    if image_input and missing:raise ValueError('Local image metadata mismatch: '+missing[0])
    required=sum(metadata[n].size for n in missing)
    if feature_directory is not None and Path(feature_directory).stat().st_dev==root.stat().st_dev:required+=feature_bytes
    if shutil.disk_usage(root).free<required:raise OSError('Insufficient image/cache filesystem space')
    if not missing:return {raw:root/name for raw,name in mapping.items()}
    disable_progress_bars()
    import threading
    stop=threading.Event()
    total_images=len(unique_names);already_valid=total_images-len(missing);completed=0
    def download(name):
        if stop.is_set():return None
        try:
            hf_hub_download(IMAGE_ID,name,repo_type='dataset',revision=IMAGE_REVISION,local_dir=str(root),force_download=(root/name).exists())
            if not valid(root/name,metadata[name]):raise ValueError('Image metadata checksum mismatch')
            return name
        except Exception as exc:
            stop.set()
            response=getattr(exc,'response',None)
            status=getattr(response,'status_code',None)
            headers=getattr(response,'headers',None) or {}
            retry_after=headers.get('Retry-After') if hasattr(headers,'get') else None
            details=[f'Image download failed: {name}']
            if status is not None:details.append(f'HTTP {status}')
            if retry_after is not None:details.append(f'Retry-After={retry_after}')
            details.append(f'{type(exc).__name__}: {exc}')
            raise RuntimeError('; '.join(details)) from None
    pool=ThreadPoolExecutor(max_workers=download_workers)
    futures=[pool.submit(download,n) for n in missing]
    try:
        for f in tqdm(as_completed(futures),initial=already_valid,total=total_images,desc='HF images',unit='img'):
            if f.result() is not None:completed+=1
    except Exception as exc:
        stop.set()
        for f in futures:f.cancel()
        pool.shutdown(wait=False,cancel_futures=True)
        done=already_valid+completed
        raise RuntimeError(f'{exc} | progress={done}/{total_images} valid, remaining={total_images-done}; rerun Cell 4 to resume') from None
    else:
        pool.shutdown(wait=True)
    return {raw:root/name for raw,name in mapping.items()}

def _run(config_path,shard):
    import torch
    c=_config(config_path);root=Path(c['output']);status=root/f'worker-{shard}.json'
    try:
        # Download cell has resolved images before worker launch; workers read exact mapping.
        paths={k:Path(v) for k,v in _read(root/'images.json').items()}
        extract=_native_extractor(c['model_dir'],paths)
        rows=list(range(shard,len(c['frames']),c['shards']));done=_committed(c)
        profile_path=root/f'profile-{shard}.json'
        if profile_path.exists():
            profile=_read(profile_path)
            extract(_paths(c['frames'][rows[0]]))  # Recheck native parity in each process.
        else:
            sample=rows[:4];oracle=np.stack([extract(_paths(c['frames'][r])) for r in sample]);trials=[]
            for size in (1,2,4):
                if len(sample)<size:continue
                try:
                    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
                    out=extract([p for r in sample[:size] for p in _paths(c['frames'][r])]).reshape(size,*c['shape'][1:]);torch.cuda.synchronize()
                    np.testing.assert_allclose(out,oracle[:size],rtol=.005,atol=.005)
                    trials.append(dict(batch_size=size,groups_per_second=size/(time.perf_counter()-start),peak_bytes=torch.cuda.max_memory_allocated(),parity_max_abs=float(np.max(np.abs(out.astype('f4')-oracle[:size].astype('f4'))))))
                except torch.cuda.OutOfMemoryError:torch.cuda.empty_cache()
            if not trials:raise RuntimeError('No projection profile passed')
            profile=dict(selected=max(trials,key=lambda t:t['groups_per_second']),trials=trials,native_parity=extract.parity);_json(profile_path,profile)
        todo=[r for r in rows if r not in done];size=profile['selected']['batch_size']
        for start in range(0,len(todo),size):
            batch=todo[start:start+size];value=extract([p for r in batch for p in _paths(c['frames'][r])]).reshape(len(batch),*c['shape'][1:])
            commit_batch(c,shard,batch,value,profile=profile);_json(status,dict(completed=start+len(batch),total=len(todo),heartbeat=time.time()))
        _json(status,dict(complete=True))
    except BaseException as exc:
        _json(status,dict(error=repr(exc),shard=shard,log=str(root/f'worker-{shard}.log')));raise

def run(config_path,shard):
    c=_config(config_path)
    with _shard_lock(Path(c['output'])/f'worker-shard-{shard}.lock'):_run(config_path,shard)

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--shard',type=int,required=True);a=p.parse_args();run(a.config,a.shard)
if __name__=='__main__':main()
