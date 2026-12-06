"""Strict reading of historical prompt exports and deterministic global selection."""
from pathlib import Path
import os
import tempfile
import numpy as np
from tqdm.auto import tqdm
from internvl_benchmark.store import read_json,identity,digest,atomic_json
from .config import COUNT,VISUAL,LAYERS,config_name

REQUIRED=('attention.npy','samples.jsonl','metadata.json','manifest.json','README.md')


def topk_indices(values,k):
    a=np.asarray(values)
    if (a.ndim!=2 or a.shape[1]!=VISUAL or a.dtype!=np.float32 or type(k) is not int or not 1<=k<=VISUAL
            or not np.isfinite(a).all() or (a<0).any() or (a.sum(-1,dtype=np.float64)>1+1e-6).any()):
        raise ValueError('Expected finite nonnegative FP32 visual probabilities')
    return np.sort(np.argsort(-a,axis=1,kind='stable')[:,:k],axis=1).astype(np.uint16)


def find_export(path=''):
    if path:
        root=Path(path)
        if not all((root/n).is_file() for n in REQUIRED):raise ValueError('ATTENTION_INPUT must be the unpacked complete prompt export directory')
        return root.resolve()
    found=set()
    for root in (Path('/kaggle/input'),Path('/kaggle/working/internvl_analysis_outputs')):
        if root.exists():
            for file in root.rglob('attention.npy'):
                folder=file.parent
                if not all((folder/n).is_file() for n in REQUIRED):continue
                try:
                    meta=read_json(folder/'metadata.json')
                    if meta.get('measurement',{}).get('policy',{}).get('kind')=='prompt':found.add(folder.resolve())
                except (OSError,ValueError):continue
    if len(found)!=1:raise ValueError(f'Found {len(found)} prompt exports; set ATTENTION_INPUT explicitly')
    return found.pop()


def open_export(path,*,expected_count=COUNT):
    from internvl_analysis.storage import AttentionReader
    root=Path(path);manifest=read_json(root/'manifest.json')
    if not manifest.get('complete') or set(REQUIRED)-{'manifest.json'}-set(manifest.get('files',{})):
        raise ValueError('Incomplete prompt export file manifest')
    reader=AttentionReader(root);m=reader.metadata;measure=m.get('measurement',{});policy=measure.get('policy',{})
    from internvl_analysis.checkpoint import MODEL_ID,REVISION
    model=measure.get('model',{});base=model.get('base',{});adapter=model.get('adapter',{})
    if (base.get('model_id')!=MODEL_ID or base.get('revision')!=REVISION or model.get('merge')!='fp32-cpu-to-fp16-v1'
            or not isinstance(adapter.get('revision'),str) or len(adapter['revision'])!=40
            or not adapter.get('repo') or set(adapter.get('hashes',{}))!={'adapter_config.json','adapter_model.safetensors'}):
        raise ValueError('Export is not the pinned fine-tuned InternVL base/adapter')
    if (reader.array.shape!=(expected_count,LAYERS,VISUAL) or m.get('layer_ids')!=list(range(LAYERS))
            or policy.get('kind')!='prompt' or policy.get('image_renormalization') is not False
            or policy.get('mean_order')!='heads_then_queries_then_equal_samples'
            or policy.get('query')!='last_valid_native_prompt_or_generated_content_including_self'
            or policy.get('attention')!='post_rope_qk_fp32_all_valid_causal_keys_softmax'
            or policy.get('forward')!='fp16_sdpa' or identity(measure)!=manifest.get('fingerprint')):
        raise ValueError('Not the complete native last-prompt-query InternVL export')
    for start in tqdm(range(0,expected_count,128),desc='Validate attention',unit='block'):
        values=np.asarray(reader.array[start:start+128])
        if not np.isfinite(values).all() or (values<0).any() or (values.sum(-1,dtype=np.float64)>1+1e-6).any():raise ValueError('Invalid exported attention probabilities')
    for i,row in enumerate(reader.samples):
        if row.get('row_index')!=i or row.get('eval_id')!=i:raise ValueError('Export prepared row order differs')
    if measure.get('mapping')!=identity(reader.samples):raise ValueError('Export input mapping identity mismatch')
    return reader


def align_rows(expected,saved):
    fields=('sample_id','eval_id','question','answer','camera_paths','input_ids','image_positions','feature_key',
            'feature_index','prompt_length','query_position','query_id','query_token','image_token_id','row_index')
    if len(expected)!=len(saved):raise ValueError('Export sample count differs')
    for original,row in zip(expected,saved):
        if any(original.get(k)!=row.get(k) for k in fields):raise ValueError(f'Export/sample mapping differs: {original.get("sample_id")}')


def artifact_matches(artifact,measurement):
    # Merge controller hashes are provenance, not a reason to reject identical bytes.
    expected=measurement['model'];actual=artifact['identity']
    for field in ('base','adapter','merge'):
        if actual.get(field)!=expected.get(field):raise ValueError('Merged artifact base/adapter/policy differs')
    if artifact['files']!=measurement['merged_files']:raise ValueError('Merged artifact file bytes differ from attention producer')
    return artifact


def save_selection(root,reader,layer,k):
    folder=Path(root)/'configs'/config_name(layer,k);folder.mkdir(parents=True,exist_ok=True)
    path=folder/'selection.npy';receipt=folder/'selection.json'
    policy=dict(layer=layer,k=k,export_fingerprint=reader.manifest['fingerprint'],
                attention_sha256=reader.manifest['files']['attention.npy'],mapping=identity(reader.samples),
                method='global_stable_descending_score_then_source_order')
    if receipt.exists():
        old=read_json(receipt)
        if old['policy']!=policy or digest(path)!=old['sha256']:raise ValueError('Selection identity/checksum mismatch')
        return old
    fd,name=tempfile.mkstemp(dir=folder,suffix='.npy');os.close(fd)
    try:
        out=np.lib.format.open_memmap(name,mode='w+',dtype=np.uint16,shape=(len(reader.samples),k))
        axis=reader.metadata['layer_ids'].index(layer)
        for start in tqdm(range(0,len(out),256),desc=f'Top-{k} layer {layer}',unit='block'):
            out[start:start+256]=topk_indices(reader.array[start:start+256,axis,:],k)
        out.flush();del out
        with open(name,'r+b') as stream:os.fsync(stream.fileno())
        os.replace(name,path)
    finally:Path(name).unlink(missing_ok=True)
    value=dict(policy=policy,shape=[len(reader.samples),k],dtype='uint16',sha256=digest(path))
    atomic_json(receipt,value);return value


def read_selection(folder,count,k):
    folder=Path(folder);meta=read_json(folder/'selection.json');path=folder/'selection.npy'
    if digest(path)!=meta['sha256']:raise ValueError('Selection checksum mismatch')
    a=np.load(path,mmap_mode='r',allow_pickle=False)
    if a.shape!=(count,k) or a.dtype!=np.uint16 or (a>=VISUAL).any() or (np.diff(a.astype(np.int32),axis=1)<=0).any():
        raise ValueError('Selection geometry/order differs')
    return a
