"""One stable sort per layer/block, then all requested nested K prefixes."""
import os
import tempfile
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm
from internvl_benchmark.store import identity,digest,read_json,atomic_json
from internvl_topk_benchmark.data import find_export,open_export,align_rows,read_selection
from .config import VISUAL,config_name,validate_options


def prepare_selections(root,reader,layer_ids,top_k_values,block_size=256):
    layers,ks,_=validate_options(layer_ids,top_k_values,1);root=Path(root)
    if type(block_size) is not int or block_size<1:raise ValueError('Invalid selection block size')
    for layer in layers:
        pending=[]
        for k in ks:
            folder=root/'configs'/config_name(layer,k);folder.mkdir(parents=True,exist_ok=True)
            policy=dict(layer=layer,k=k,export_fingerprint=reader.manifest['fingerprint'],
                        attention_sha256=reader.manifest['files']['attention.npy'],mapping=identity(reader.samples),
                        method='global_stable_descending_score_then_source_order')
            if (folder/'selection.json').exists():
                if read_json(folder/'selection.json')['policy']!=policy:raise ValueError('Selection identity mismatch')
                read_selection(folder,len(reader.samples),k)
            else:pending.append((k,folder,policy))
        if not pending:continue
        opened=[]
        try:
            for k,folder,policy in pending:
                fd,name=tempfile.mkstemp(dir=folder,suffix='.npy');os.close(fd)
                opened.append((k,folder,policy,Path(name),np.lib.format.open_memmap(name,mode='w+',dtype=np.uint16,shape=(len(reader.samples),k))))
            axis=reader.metadata['layer_ids'].index(layer)
            for start in tqdm(range(0,len(reader.samples),block_size),desc=f'Select layer {layer}: K={ks}',unit='block'):
                values=np.asarray(reader.array[start:start+block_size,axis,:])
                if values.dtype!=np.float32 or values.shape[1]!=VISUAL or not np.isfinite(values).all() or (values<0).any() or (values.sum(-1,dtype=np.float64)>1+1e-6).any():raise ValueError('Invalid attention probabilities')
                ordered=np.argsort(-values,axis=1,kind='stable')
                for k,_,_,_,out in opened:out[start:start+len(values)]=np.sort(ordered[:,:k],axis=1)
            for k,folder,policy,path,out in opened:
                out.flush();out._mmap.close()
                with path.open('r+b') as stream:os.fsync(stream.fileno())
                os.replace(path,folder/'selection.npy')
                atomic_json(folder/'selection.json',dict(policy=policy,shape=[len(reader.samples),k],dtype='uint16',sha256=digest(folder/'selection.npy')))
        finally:
            for _,_,_,path,out in opened:
                if not out._mmap.closed:out._mmap.close()
                path.unlink(missing_ok=True)
        # Also verify a partially resumed selection family against its new members.
        members=[read_selection(root/'configs'/config_name(layer,k),len(reader.samples),k) for k in sorted(ks)]
        for start in range(0,len(reader.samples),block_size):
            for small,big in zip(members,members[1:]):
                present=np.zeros((len(big[start:start+block_size]),VISUAL),dtype=bool)
                np.put_along_axis(present,np.asarray(big[start:start+block_size],dtype=np.intp),True,axis=1)
                if not np.take_along_axis(present,np.asarray(small[start:start+block_size],dtype=np.intp),axis=1).all():raise ValueError('Selections are not nested')
