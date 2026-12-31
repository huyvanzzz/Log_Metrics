"""Require the exact alpha07 target cache; prepare small index and adaptive caches."""
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json,digest,read_json
from .selection import importance_order,pool_frame


def find_target(explicit, policy, root='/kaggle/input'):
    base = Path(explicit) if explicit else Path(root)
    if base.is_file():
        base = base.parent
    paths = [base/'targets.npy'] if (base/'targets.npy').exists() else sorted(base.rglob('targets.npy'))
    candidates = []
    for path in paths:
        meta = path.with_name('manifest.json')
        if not meta.exists():
            continue
        receipt = read_json(meta)
        spec = receipt.get('policy',{})
        if (spec.get('layers')==[17] and spec.get('subset_id')==policy['subset_id']
                and receipt.get('targets_sha256')==policy['targets_sha256'] and 'shard_id' not in spec):
            candidates.append(path.parent)
    preferred = [p for p in candidates if 'alpha07-router-cache-layer17' in str(p)]
    candidates = preferred or candidates
    if len(candidates)!=1:
        raise ValueError(f'Attach the exact alpha07 Layer-17 targets.npy/manifest/samples or set TARGET_INPUT: {candidates}')
    return candidates[0]


def prepare_selection(work, frames, scores, signature, namespace):
    work = Path(work)
    source = dict(frames=frames,attention_sha256=signature,namespace=namespace,maximum=128,
                  dataset_sha256=digest(work/'manifest.json'))
    receipt = work/'selection_source.json'
    if receipt.exists():
        saved = read_json(receipt)
        if saved['identity']!=source:
            raise ValueError('Selection inputs changed; use fresh scratch')
        for name,sha in saved['files'].items():
            if digest(work/name)!=sha:
                raise ValueError('Selected input cache checksum mismatch: '+name)
        return
    order = np.lib.format.open_memmap(work/'importance.npy',mode='w+',dtype=np.uint16,shape=(len(scores),128))
    for start in tqdm(range(0,len(scores),256),desc='Rank exact Layer-17 attention'):
        order[start:start+256] = importance_order(scores[start:start+256])
    order.flush()
    del order
    raw = np.load(frames['path'],mmap_mode='r',allow_pickle=False)
    if raw.dtype!=np.float16 or raw.shape[1:]!=(6,256,2048):
        raise ValueError('Expected native projected cache [frame,6,256,2048] FP16')
    dest = np.lib.format.open_memmap(work/'adaptive64.npy',mode='w+',dtype=np.float16,
                                    shape=(len(frames['index']),64,2048))
    for i,index in tqdm(enumerate(frames['index']),total=len(frames['index']),desc='Adaptive spatial pool 64'):
        dest[i] = pool_frame(raw[index],64)
    dest.flush()
    del dest
    files = {name:digest(work/name) for name in ('importance.npy','adaptive64.npy')}
    atomic_json(receipt,dict(identity=source,files=files))


def train_selection(work, output, nll, projected, target, base='',stage='auto'):
    import router_kaggle as rk
    from internvl_router_crb.data import train_inputs
    from internvl_router_crb.reference import SPLIT
    from internvl_analysis.cache import validate_analysis_cache
    from internvl_analysis.runtime import find_cache
    from internvl_router_compression.inputs import visual_source
    records,policy = train_inputs(nll,SPLIT)
    rows,_,subset = rk.read_subset(nll,'main')
    if subset!=policy['subset_id']:
        raise ValueError('Training NLL/attention QA order differs')
    directory = find_target(target,policy)
    cache = validate_analysis_cache(find_cache(projected),model_identity=policy['model']['base'])
    if rk.cache_id(cache)!=policy['cache_id']:
        raise ValueError('Projected cache differs from labels')
    provenance = {k:policy[k] for k in ('subset_id','cache_id','model','dependency_revision')}
    scores = rk.open_target(directory,rows,provenance)
    frames = visual_source(Path(work),projected,stage)
    prepare_selection(work,frames,scores,policy['targets_sha256'],0)
    atomic_json(Path(output)/'attention_audit.json',dict(source=str(directory),layer=17,
        exact_file_match=True,sha256=policy['targets_sha256'],counts=list(scores.shape),
        label_subset=policy['subset_id'],upstream_attention_cost_included=False))


def official_selection(work, projected, reader, stage='auto'):
    from internvl_router_compression.inputs import visual_source
    frames = visual_source(Path(work),projected,stage)
    prepare_selection(work,frames,reader.array,reader.manifest['files']['attention.npy'],1)
