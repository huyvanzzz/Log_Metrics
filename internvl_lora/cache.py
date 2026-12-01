"""Shared memmap with disjoint shard writes and durable batch receipts."""
from contextlib import contextmanager
import json
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from internvl_benchmark.cache import _hash,_json,_read,_paths,frame_key,CAMERAS,PREPROCESS,CacheReader

SCHEMA='internvl-lora-all-splits-v1'
_PROCESSES={}
@contextmanager
def _shard_lock(path):
    # OS advisory locks are released on process death; persistent lock filenames
    # do not turn an interrupted batch into a permanently locked shard.
    with Path(path).open('a+b') as f:
        f.seek(0);f.write(b'0');f.flush();f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:
            f.seek(0)
            if os.name == 'nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def _digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def _sample(path):
    # Windows can defer mmap modification timestamps while a mapping is open.
    # Cheap edge samples also invalidate a receipt for those visible changes.
    with Path(path).open('rb') as f:
        first=f.read(4096);f.seek(max(0,Path(path).stat().st_size-4096));last=f.read(4096)
    return hashlib.sha256(first+last).hexdigest()
def _fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def _identity(config):return _fingerprint({k:config[k] for k in ('schema','frames','index','model_identity','shape','shards','sources')})
def _config(path):
    config=_read(path) if not isinstance(path,dict) else path
    if config.get('fingerprint')!=_identity(config):raise ValueError('Cache configuration fingerprint mismatch')
    return config

def initialize_cache(output,frames,model_identity,*,geometry=(6,256,2048),source_identity=None,shards=2):
    root=Path(output).resolve();root.mkdir(parents=True,exist_ok=True)
    index={frame_key(f):i for i,f in enumerate(frames)}
    if len(index)!=len(frames):raise ValueError('Duplicate feature rows')
    config=dict(schema=SCHEMA,output=str(root),frames=frames,index=index,model_identity=model_identity,shape=[len(frames),*geometry],shards=shards,sources=source_identity or {})
    if shards<1 or geometry[0]!=6 or any(type(n) is not int or n<1 for n in geometry):raise ValueError('Invalid cache geometry/shards')
    config['fingerprint']=_identity(config)
    path=root/'runconfig.json'
    if path.exists():
        old=_read(path)
        if any(old.get(k)!=v for k,v in config.items()):raise ValueError('Partial cache identity mismatch')
        return path
    if any(root.iterdir()):raise ValueError('Incomplete orphan/unrecognized cache; refusing overwrite')
    required=int(np.prod(config['shape']))*2
    if shutil.disk_usage(root).free<required+1024*1024:raise OSError('Insufficient cache filesystem space')
    a=np.lib.format.open_memmap(root/'projected.npy',mode='w+',dtype=np.float16,shape=tuple(config['shape']));a.flush();del a
    (root/'receipts').mkdir();_json(root/'index.json',index);_json(path,config)
    return path

def _committed(config):
    config=_config(config);root=Path(config['output']);a=np.load(root/'projected.npy',mmap_mode='r');seen={}
    if _read(root/'index.json')!=config['index']:raise ValueError('Partial cache index mismatch')
    if list(a.shape)!=config['shape'] or a.dtype!=np.float16:raise ValueError('Partial cache geometry mismatch')
    for p in sorted((root/'receipts').glob('*.json')):
        receipt=_read(p)
        if receipt.get('fingerprint')!=config['fingerprint']:raise ValueError('Batch receipt fingerprint mismatch')
        rows=receipt.get('rows',[]);hashes=receipt.get('hashes',[]);shard=receipt.get('shard')
        if not rows or len(rows)!=len(hashes) or type(shard) is not int or not 0<=shard<config['shards']:raise ValueError('Malformed batch receipt')
        if any(type(r) is not int or not 0<=r<config['shape'][0] for r in rows):raise ValueError('Batch receipt row bounds invalid')
        for row,h in zip(receipt['rows'],receipt['hashes']):
            if row in seen or row%config['shards']!=receipt['shard']:raise ValueError('Invalid duplicate/shard receipt')
            if _digest(a[row])!=h:raise ValueError('Committed batch checksum mismatch')
            seen[row]=h
    return seen

def commit_batch(config_path,shard,rows,values,*,profile=None):
    config=_config(config_path);root=Path(config['output']);rows=list(rows)
    if not rows or len(set(rows))!=len(rows) or any(r<0 or r>=config['shape'][0] or r%config['shards']!=shard for r in rows):raise ValueError('Invalid shard rows')
    if values.dtype!=np.float16 or list(values.shape)!=[len(rows),*config['shape'][1:]] or not np.isfinite(values).all():raise ValueError('Invalid feature geometry/dtype/values')
    lock=root/f'shard-{shard}.lock'
    with _shard_lock(lock):
        # Only this shard writes these rows; validation reads durable receipts.
        old={r for p in (root/'receipts').glob(f'{shard}-*.json') for r in _read(p)['rows']}
        if old.intersection(rows):raise ValueError('Rows already committed')
        a=np.load(root/'projected.npy',mmap_mode='r+');a[rows]=values;a.flush();del a
        with (root/'projected.npy').open('r+b') as f:os.fsync(f.fileno())
        _json(root/'receipts'/f'{shard}-{min(rows):06d}.json',dict(fingerprint=config['fingerprint'],shard=shard,rows=rows,hashes=[_digest(v) for v in values],profile=profile or {}))

def finalize_cache(config_path):
    config=_config(config_path);root=Path(config['output']);seen=_committed(config)
    if set(seen)!=set(range(config['shape'][0])):raise ValueError('Incomplete cache coverage')
    profiles=[_read(p).get('profile',{}) for p in sorted((root/'receipts').glob('*.json'))]
    manifest={k:config[k] for k in ('schema','model_identity','shape','sources')}
    manifest.update(complete=True,camera_order=list(CAMERAS),preprocessing=PREPROCESS,frame_sha256=[seen[i] for i in range(len(seen))],payload_sha256=_hash(root/'projected.npy'),index_sha256=_hash(root/'index.json'),profiles=profiles)
    (root/'README.md').write_text('Frozen InternVL2.5 vision/projector FP16 projected features for all prepared splits.\nCamera order: '+', '.join(CAMERAS)+'\nOnly reusable while vision and projector remain frozen. No questions or answers included.\nSource: DriveLM / nuScenes; original source terms continue to apply.\n',encoding='utf8')
    manifest['fingerprint']=_fingerprint(manifest)
    _json(root/'manifest.json',manifest)
    return validate_cache(root)

def validate_cache(directory,*,model_identity=None):
    root=Path(directory).resolve();m=_read(root/'manifest.json');index=_read(root/'index.json')
    if m.get('fingerprint')!=_fingerprint({k:v for k,v in m.items() if k!='fingerprint'}):raise ValueError('Manifest fingerprint mismatch')
    if not m.get('complete') or m.get('schema')!=SCHEMA or (model_identity is not None and m['model_identity']!=model_identity):raise ValueError('Incomplete/incompatible cache')
    from .sources import MODEL_ID,COUNTS,PREPARED_HASHES,PREPARED_ID,PREPARED_REVISION,IMAGE_ID,IMAGE_REVISION
    if m['model_identity'].get('model_id')==MODEL_ID:
        expected=dict(prepared_id=PREPARED_ID,prepared_revision=PREPARED_REVISION,prepared_hashes=PREPARED_HASHES,image_id=IMAGE_ID,image_revision=IMAGE_REVISION)
        if m['shape']!=[4072,6,256,2048] or m['sources']!=expected:raise ValueError('Production cache coverage/provenance mismatch')
        profiles=m.get('profiles',[])
        code=m['model_identity'].get('config_code_tokenizer_hashes',{}).get('modeling_internvl_chat.py')
        if not profiles or any(p.get('native_parity',{}).get('source_sha256')!=code or p.get('native_parity',{}).get('native_extract_feature')!='bitwise_equal' or p.get('native_parity',{}).get('preprocessing')!='official_torchvision_equal' or p.get('native_parity',{}).get('frame_key') not in index for p in profiles):raise ValueError('Missing native projection parity')
    if m['camera_order']!=list(CAMERAS) or m['preprocessing']!=PREPROCESS or sorted(index.values())!=list(range(len(index))):raise ValueError('Invalid cache identity/index')
    header=np.load(root/'projected.npy',mmap_mode='r',allow_pickle=False)
    if list(header.shape)!=m['shape'] or header.dtype!=np.float16 or header.shape[0]!=len(index):raise ValueError('Cache geometry mismatch')
    del header
    signatures={name:[(root/name).stat().st_size,(root/name).stat().st_mtime_ns] for name in ('manifest.json','index.json','projected.npy')}
    local_receipt=root/'.validation.json'
    if local_receipt.exists():
        previous=_read(local_receipt)
        if previous.get('path')==str(root) and previous.get('signatures')==signatures and previous.get('manifest')==m and previous.get('index')==index and previous.get('payload_sample')==_sample(root/'projected.npy'):return previous
    if _hash(root/'index.json')!=m['index_sha256'] or _hash(root/'projected.npy')!=m['payload_sha256']:raise ValueError('Cache checksum mismatch')
    a=np.load(root/'projected.npy',mmap_mode='r',allow_pickle=False)
    if list(a.shape)!=m['shape'] or a.dtype!=np.float16 or a.shape[0]!=len(index) or len(m['frame_sha256'])!=len(index):raise ValueError('Cache geometry mismatch')
    for i,h in enumerate(m['frame_sha256']):
        if not np.isfinite(a[i]).all() or _digest(a[i])!=h:raise ValueError('Frame checksum mismatch')
    receipt=dict(path=str(root),manifest=m,index=index,signatures={name:[(root/name).stat().st_size,(root/name).stat().st_mtime_ns] for name in ('manifest.json','index.json','projected.npy')})
    receipt['payload_sample']=_sample(root/'projected.npy')
    try:_json(local_receipt,receipt)
    except OSError as exc:
        import errno
        if exc.errno not in (errno.EROFS,errno.EACCES,errno.EPERM):raise
    return receipt

def open_cache(receipt):return CacheReader(receipt)

def prepare_cache(output,artifacts,catalog,image_input='',download_workers=8):
    path=initialize_cache(output,catalog['frames'],artifacts['model_identity'],source_identity=catalog['source_identity'])
    config=_read(path);extra=dict(model_dir=artifacts['model_dir'],image_input=str(image_input),download_workers=download_workers)
    # Add execution configuration once; semantic identity is kept separate.
    for k,v in extra.items():
        if k in config and config[k]!=v:raise ValueError('Cache execution config changed')
    config.update(extra);_json(path,config)
    if (Path(output)/'manifest.json').exists():
        validate_cache(output,model_identity=artifacts['model_identity']);return path
    from .cache_worker import resolve_images
    payload=Path(output)/'projected.npy';allocated=getattr(payload.stat(),'st_blocks',0)*512
    remaining=max(0,int(np.prod(config['shape']))*2-allocated)
    images=resolve_images(catalog['frames'],image_input,Path(output).parent/'requested_images',download_workers,feature_bytes=remaining,feature_directory=output)
    _json(Path(output)/'images.json',{k:str(v) for k,v in images.items()})
    return path

def _alive(pid):
    if pid in _PROCESSES:return _PROCESSES[pid].poll() is None
    if os.name=='nt':
        import ctypes
        kernel=ctypes.windll.kernel32
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:return False
        code=ctypes.c_ulong()
        try:return bool(kernel.GetExitCodeProcess(handle,ctypes.byref(code))) and code.value==259
        finally:kernel.CloseHandle(handle)
    try:
        stat=Path(f'/proc/{pid}/stat')
        if stat.exists() and stat.read_text().split(') ',1)[1].startswith('Z'):return False
        os.kill(pid,0);return True
    except ProcessLookupError:return False

def launch_cache(config_path):
    from filelock import FileLock
    config=_config(config_path);root=Path(config['output'])
    with FileLock(str(root/'launch.lock')):
        if (root/'manifest.json').exists():
            validate_cache(root,model_identity=config['model_identity']);return []
        recorded=_read(root/'workers.json')['pids'] if (root/'workers.json').exists() else []
        recorded += [_read(p)['pid'] for p in root.glob('cache_worker[0-9]*.json')]
        if any(_alive(pid) for pid in recorded):raise ValueError('Workers already running; use wait_cache')
        jobs=[]
        for shard in range(config['shards']):
            (root/f'worker-{shard}.json').unlink(missing_ok=True)
            log=(root/f'worker-{shard}.log').open('ab');env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(shard))
            p=subprocess.Popen([sys.executable,'-m','internvl_lora.cache_worker','--config',str(config_path),'--shard',str(shard)],stdout=log,stderr=subprocess.STDOUT,env=env,cwd=str(Path(__file__).resolve().parent.parent));log.close();jobs.append(p.pid)
            _PROCESSES[p.pid]=p
            _json(root/f'cache_worker{shard}.json',dict(pid=p.pid,fingerprint=config['fingerprint'],log=str(root/f'worker-{shard}.log')))
        _json(root/'workers.json',dict(pids=jobs));return jobs

def wait_cache(config_path):
    config=_config(config_path);root=Path(config['output'])
    if (root/'manifest.json').exists():return validate_cache(root,model_identity=config['model_identity'])
    from tqdm.auto import tqdm
    bars=[tqdm(total=len(range(s,config['shape'][0],config['shards'])),desc=f'GPU {s}',unit='group',position=s) for s in range(config['shards'])]
    total=tqdm(total=config['shape'][0],desc='All cache groups',unit='group',position=config['shards'])
    try:
        while True:
            states=[_read(root/f'worker-{s}.json') if (root/f'worker-{s}.json').exists() else {} for s in range(config['shards'])]
            for shard,bar in enumerate(bars):
                committed=sum(len(_read(p)['rows']) for p in (root/'receipts').glob(f'{shard}-*.json'))
                bar.update(committed-bar.n)
            total.update(sum(b.n for b in bars)-total.n)
            failed=next((s for s in states if s.get('error')),None)
            if failed:raise RuntimeError(f"Cache worker {failed.get('shard','?')} failed: {failed['error']}; log: {failed.get('log',str(root))}")
            if all(s.get('complete') for s in states):return finalize_cache(config_path)
            if (root/'workers.json').exists():
                pids=_read(root/'workers.json')['pids']
                if any(not states[i].get('complete') and not _alive(pid) for i,pid in enumerate(pids)):raise RuntimeError('Cache worker exited without completion; relaunch to resume')
            time.sleep(2)
    finally:
        for bar in bars:bar.close()
        total.close()
