"""Torch-free immutable reduction of the complete last-prompt attention export."""
import os
from pathlib import Path
import tempfile
import numpy as np
from filelock import FileLock
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json,atomic_jsonl,read_json,read_jsonl,digest,identity
from .config import PROMPT_SCHEMA,TEST_COUNT,VISUAL_TOKENS


def validate_sum(values):
    values=np.asarray(values)
    if (values.ndim<1 or values.shape[-1]!=VISUAL_TOKENS or values.dtype!=np.float32
            or not np.isfinite(values).all() or (values<0).any()
            or (values.sum(-1,dtype=np.float64)>24+24e-5).any()):
        raise ValueError('Expected finite nonnegative FP32 sum24 scores with mass at most24')
    return values


def sum_layers(values):
    if hasattr(values,'detach'):values=values.detach().float().cpu().numpy()
    values=np.asarray(values)
    if values.ndim<2 or values.shape[-2:]!=(24,VISUAL_TOKENS) or not np.isfinite(values).all() or (values<0).any() or (values.sum(-1,dtype=np.float64)>1+1e-5).any():
        raise ValueError('Expected all24 per-layer visual probability vectors')
    return validate_sum(values.sum(-2,dtype=np.float64).astype(np.float32))


def topk_indices(values,k,largest=True):
    values=validate_sum(values)
    if values.ndim!=2 or type(k) is not int or not 1<=k<=VISUAL_TOKENS:raise ValueError('Invalid sum24 selection shape/K')
    order=np.argsort(-values if largest else values,axis=-1,kind='stable')[:,:k]
    return np.sort(order,axis=-1).astype(np.uint16)


class SumReader:
    def __init__(self,path):
        self.path=Path(path).resolve();self.manifest=read_json(self.path/'manifest.json')
        required={'attention.npy','samples.jsonl','metadata.json','README.md'}
        if self.manifest.get('schema')!=PROMPT_SCHEMA or not self.manifest.get('complete') or not required.issubset(self.manifest.get('files',{})):
            raise ValueError('Not a complete sum24 prompt export')
        for name,checksum in self.manifest['files'].items():
            file=(self.path/name).resolve()
            if not file.is_relative_to(self.path) or digest(file,progress=name=='attention.npy')!=checksum:raise ValueError('Sum export checksum mismatch')
        self.metadata=read_json(self.path/'metadata.json');self.samples=read_jsonl(self.path/'samples.jsonl')
        if identity(self.metadata)!=self.manifest['fingerprint'] or self.metadata.get('layer_reduction')!='sum' or self.metadata.get('layers')!=list(range(24)):
            raise ValueError('Sum export policy/fingerprint mismatch')
        self.array=np.load(self.path/'attention.npy',mmap_mode='r',allow_pickle=False)
        if self.array.dtype!=np.float32 or self.array.shape!=(len(self.samples),VISUAL_TOKENS) or list(self.array.shape)!=self.manifest['shape']:
            raise ValueError('Sum export geometry mismatch')
        self.index={r['sample_id']:i for i,r in enumerate(self.samples)}
        if len(self.index)!=len(self.samples) or any(r.get('row_index')!=i or r.get('eval_id')!=i for i,r in enumerate(self.samples)):
            raise ValueError('Sum sample IDs/order invalid')
        if identity(self.samples)!=self.metadata['measurement']['mapping']:raise ValueError('Sum mapping differs from source')
        for start in tqdm(range(0,len(self.samples),256),desc='Validate sum24',unit='block'):validate_sum(self.array[start:start+256])

    def lookup(self,sample_id):return self.array[self.index[sample_id]]


def prepare_prompt(source_input,output,*,mode='auto',expected_count=TEST_COUNT):
    root=Path(output).resolve()
    if mode not in ('auto','measure','resume','report'):raise ValueError('Unknown RUN_MODE')
    root.mkdir(parents=True,exist_ok=True)
    with FileLock(str(root/'reduce.lock')):
        if (root/'manifest.json').exists():
            if mode=='measure':raise FileExistsError('Sum prompt already exists; use auto/resume or new OUTPUT')
            reader=SumReader(root)
            if source_input:
                manifest=read_json(Path(source_input)/'manifest.json')
                if manifest!=reader.metadata['source_manifest']:raise ValueError('Source attention differs from completed reduction')
            return root
        if mode=='report':raise ValueError('Report requires a complete sum prompt')
        from internvl_topk_benchmark.data import find_export,open_export
        with tqdm(total=1,desc='Validate source export and hashes',unit='export') as progress:
            reader=open_export(find_export(source_input),expected_count=expected_count)
            progress.update(1)
        policy=dict(source_manifest=reader.manifest,layer_reduction='sum',layers=list(range(24)),accumulator='float64_then_float32')
        pending=root/'reduction_identity.json'
        if pending.exists() and read_json(pending)!=policy:raise ValueError('Partial reduction identity differs; choose new OUTPUT')
        atomic_json(pending,policy)
        fd,name=tempfile.mkstemp(dir=root,suffix='.npy');os.close(fd)
        try:
            out=np.lib.format.open_memmap(name,mode='w+',dtype=np.float32,shape=(len(reader.samples),VISUAL_TOKENS))
            for start in tqdm(range(0,len(out),128),desc='Sum24 CPU reduction',unit='block'):
                out[start:start+128]=sum_layers(reader.array[start:start+128])
            out.flush();del out
            with open(name,'r+b') as stream:os.fsync(stream.fileno())
            os.replace(name,root/'attention.npy')
        finally:Path(name).unlink(missing_ok=True)
        atomic_jsonl(root/'samples.jsonl',reader.samples)
        metadata=dict(schema=PROMPT_SCHEMA,**policy,measurement=reader.metadata['measurement'],source_metadata=reader.metadata,shape=[len(reader.samples),VISUAL_TOKENS],dtype='float32')
        atomic_json(root/'metadata.json',metadata)
        (root/'README.md').write_text('InternVL sum24: sum of mean-head last-native-prompt-query visual attention at layers0-23.\nFP32 [sample,1536], no image/layer renormalization; scores are not probabilities.\nCamera order Front, Front-Left, Front-Right, Back, Back-Left, Back-Right; grid16x16 per camera.\nUse numpy.load("attention.npy",mmap_mode="r",allow_pickle=False).\n',encoding='utf-8')
        files={n:digest(root/n,progress=n=='attention.npy') for n in ('attention.npy','samples.jsonl','metadata.json','README.md')}
        atomic_json(root/'manifest.json',dict(schema=PROMPT_SCHEMA,complete=True,fingerprint=identity(metadata),shape=metadata['shape'],files=files))
        return root
