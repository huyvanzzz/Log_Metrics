"""Torch-free durable journals and portable per-question attention exports."""
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl


def atomic_npz(path, arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=path.parent,suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as stream:
            np.savez(stream,**arrays);stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:Path(name).unlink(missing_ok=True)


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


class Journal:
    def __init__(self,root,fingerprint):
        self.root=Path(root);self.fingerprint=fingerprint

    def _path(self,stage,key):
        if any(not isinstance(s,str) or not s or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in s) for s in (stage,key)):
            raise ValueError('Unsafe journal path')
        return self.root/stage/(key+'.json')

    def load(self,stage,key):
        path=self._path(stage,key)
        if not path.exists():return None
        receipt=read_json(path)
        if receipt['fingerprint']!=self.fingerprint:raise ValueError('Journal identity mismatch')
        signature=receipt.pop('receipt_sha256')
        if identity(receipt)!=signature:raise ValueError('Journal receipt checksum mismatch')
        payload=path.with_suffix('.npz')
        if digest(payload)!=receipt['payload_sha256']:raise ValueError('Journal payload checksum mismatch')
        with np.load(payload,allow_pickle=False) as data:arrays={k:data[k] for k in data.files}
        return receipt['metadata'],arrays

    def save(self,stage,key,metadata,arrays=None):
        path=self._path(stage,key)
        if path.exists():
            old=self.load(stage,key)
            if old[0]!=metadata or set(old[1])!=set(arrays or {}) or any(not np.array_equal(old[1][k],v) for k,v in (arrays or {}).items()):
                raise ValueError('Attempt to overwrite committed journal')
            return
        atomic_npz(path.with_suffix('.npz'),arrays or {})
        receipt=dict(fingerprint=self.fingerprint,metadata=metadata,payload_sha256=digest(path.with_suffix('.npz')))
        atomic_json(path,dict(receipt,receipt_sha256=identity(receipt)))


def shard_indices(count,rank,shards=2):
    if shards!=2 or rank not in (0,1):raise ValueError('Expected two fixed shards')
    midpoint=(count+1)//2
    return list(range(0,midpoint)) if rank==0 else list(range(midpoint,count))


def validate_values(values,shape):
    if values.dtype!=np.float32 or values.shape!=tuple(shape) or not np.isfinite(values).all() or (values<0).any():
        raise ValueError('Invalid attention shape/dtype/values')
    if (values.sum(-1,dtype=np.float64)>1+1e-5).any():raise ValueError('Visual attention mass exceeds one')


class PromptShard:
    def __init__(self,config,rank):
        self.config=config;self.rank=rank;self.rows=shard_indices(config['count'],rank,config['shards'])
        self.shape=(len(self.rows),len(config['layers']),config['visual_tokens'])
        self.root=Path(config['output'])/'shards';self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/f'prompt-{rank}.npy';self.receipts=self.root/f'prompt-{rank}'
        self.receipts.mkdir(exist_ok=True);self.done=set()
        if not self.path.exists():
            if any(self.receipts.iterdir()):raise ValueError('Missing committed shard payload')
            a=np.lib.format.open_memmap(self.path,mode='w+',dtype=np.float32,shape=self.shape);a.flush();del a
        a=np.load(self.path,mmap_mode='r',allow_pickle=False)
        if a.shape!=self.shape or a.dtype!=np.float32:raise ValueError('Shard geometry mismatch')
        for file in sorted(self.receipts.glob('*.json')):
            r=read_json(file);signature=r.pop('receipt_sha256')
            if identity(r)!=signature:raise ValueError('Shard receipt checksum mismatch')
            if r['fingerprint']!=config['fingerprint']:raise ValueError('Shard identity mismatch')
            begin,end=r['start'],r['end']
            if begin<0 or end>len(self.rows) or end<=begin or self.done.intersection(range(begin,end)):raise ValueError('Invalid/duplicate shard commit')
            block=np.asarray(a[begin:end]);validate_values(block,(end-begin,*self.shape[1:]))
            if array_hash(block)!=r['checksum']:raise ValueError('Shard checksum mismatch')
            self.done.update(range(begin,end))
        del a

    def commit(self,start,values):
        end=start+len(values)
        if start<0 or end>len(self.rows) or not len(values) or self.done.intersection(range(start,end)):
            raise ValueError('Invalid/duplicate shard commit')
        validate_values(values,(len(values),*self.shape[1:]))
        a=np.load(self.path,mmap_mode='r+',allow_pickle=False);a[start:end]=values;a.flush();del a
        with self.path.open('r+b') as stream:os.fsync(stream.fileno())
        receipt=dict(fingerprint=self.config['fingerprint'],start=start,end=end,checksum=array_hash(values))
        atomic_json(self.receipts/f'{start:06d}.json',dict(receipt,receipt_sha256=identity(receipt)))
        self.done.update(range(start,end))


def finalize_prompt(config,rows,metadata):
    root=Path(config['output'])/'export';root.mkdir(exist_ok=True)
    if (root/'manifest.json').exists():
        reader=AttentionReader(root)
        if reader.manifest['fingerprint']!=config['fingerprint']:raise ValueError('Export identity mismatch')
        return root
    if len(rows)!=config['count'] or len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('Sample coverage mismatch')
    shape=(config['count'],len(config['layers']),config['visual_tokens'])
    target=root/'attention.npy'
    a=np.lib.format.open_memmap(target,mode='w+',dtype=np.float32,shape=shape)
    with tqdm(total=config['count'],desc='Finalize attention',unit='question') as bar:
        for rank in range(config['shards']):
            shard=PromptShard(config,rank)
            if shard.done!=set(range(len(shard.rows))):raise ValueError('Incomplete shard coverage')
            source=np.load(shard.path,mmap_mode='r',allow_pickle=False)
            for start in range(0,len(source),64):
                block=source[start:start+64];dest=shard.rows[start:start+len(block)]
                a[dest]=block;bar.update(len(block))
            del source
    a.flush();del a
    with target.open('r+b') as stream:os.fsync(stream.fileno())
    atomic_jsonl(root/'samples.jsonl',rows)
    atomic_json(root/'metadata.json',dict(metadata,layer_ids=config['layers'],shape=list(shape),dtype='float32'))
    (root/'README.md').write_text('FP32 reconstructed last-prompt-query attention, mean heads. No image-only normalization.\n'
        'Rows follow samples.jsonl; layer axis is metadata.layer_ids. Six cameras, row-major 16x16 per camera.\n'
        'Use np.load("attention.npy", mmap_mode="r", allow_pickle=False). Extract ZIP before memory mapping.\n',encoding='utf-8')
    names=('attention.npy','samples.jsonl','metadata.json','README.md')
    atomic_json(root/'manifest.json',dict(complete=True,fingerprint=config['fingerprint'],shape=list(shape),
        files={n:digest(root/n,progress=n=='attention.npy') for n in names}))
    return root


class AttentionReader:
    def __init__(self,path):
        self.path=Path(path);self.manifest=read_json(self.path/'manifest.json')
        if not self.manifest.get('complete'):raise ValueError('Incomplete export')
        for name,checksum in self.manifest['files'].items():
            file=(self.path/name).resolve()
            if not file.is_relative_to(self.path.resolve()) or digest(file)!=checksum:raise ValueError('Export checksum mismatch')
        self.metadata=read_json(self.path/'metadata.json');self.samples=read_jsonl(self.path/'samples.jsonl')
        self.array=np.load(self.path/'attention.npy',mmap_mode='r',allow_pickle=False)
        if list(self.array.shape)!=self.manifest['shape'] or self.array.dtype!=np.float32 or len(self.samples)!=len(self.array):raise ValueError('Export geometry mismatch')
        self.index={r['sample_id']:i for i,r in enumerate(self.samples)}
        if len(self.index)!=len(self.samples):raise ValueError('Duplicate export IDs')

    def lookup(self,sample_id):return self.array[self.index[sample_id]]
