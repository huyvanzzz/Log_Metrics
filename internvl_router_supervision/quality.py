"""Measured T5 labels from full/pruned answer generation, with explicit metric choice."""
import hashlib
import json
import re
from pathlib import Path
import numpy as np
from .targets import K


def normalise(text):
    return ' '.join(re.findall(r'\w+',text.casefold()))


def score(pred, ref, metric):
    a,b = normalise(pred).split(),normalise(ref).split()
    if metric == 'exact':
        return float(a==b)
    if metric != 'rouge_l_f1':
        raise ValueError('Choose exact for categorical answers or rouge_l_f1 for an open-ended pilot')
    if not a or not b:
        return float(a==b)
    last = [0]*(len(b)+1)
    for token in a:
        cur = [0]
        for j,other in enumerate(b):
            cur.append(last[j]+1 if token==other else max(last[j+1],cur[-1]))
        last = cur
    return 2*last[-1]/(len(a)+len(b))


def validate_quality(path, nrows, nll_sha):
    with np.load(path,allow_pickle=False) as f:
        ids = f['row_ids']
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or not len(ids):
            raise ValueError('Quality row_ids must be a nonempty integer vector')
        if len(np.unique(ids)) != len(ids) or ids.min()<0 or ids.max()>=nrows:
            raise ValueError('Quality row IDs are duplicate or out of range')
        if str(f['nll_sha'].item()) != nll_sha:
            raise ValueError('Quality data belongs to another NLL table')
        for key,shape in [('full_score',(len(ids),)),('scores',(len(ids),7)),('consistency',(len(ids),7))]:
            x = f[key]
            if x.shape != shape or not np.isfinite(x).all() or (x<0).any() or (x>1).any():
                raise ValueError(f'Invalid {key} shape/range')
        for key,shape in [('full_correct',(len(ids),)),('correct',(len(ids),7))]:
            if key in f and (f[key].dtype != np.bool_ or f[key].shape != shape):
                raise ValueError(f'{key} must be a boolean array of shape {shape}')


def build_quality(output, records, ids, files, metric, nll_sha):
    def read(path):
        values = [json.loads(s) for s in Path(path).read_text(encoding='utf8').splitlines()]
        if len(values) != len(ids):
            raise ValueError('Incomplete answer generation')
        if [v['eval_id'] for v in values] != list(range(len(ids))):
            raise ValueError('Answer generation order differs')
        return values
    full = read(files['full'])
    pruned = [read(files[str(k)]) for k in K]
    for j,i in enumerate(ids):
        if full[j]['reference'] != records[i]['answer']:
            raise ValueError('Generated reference differs from original QA')
        for values in pruned:
            if (values[j]['sample_id'],values[j]['reference']) != (full[j]['sample_id'],full[j]['reference']):
                raise ValueError('Pruned and full answer identities differ')
    full_score = np.array([score(v['prediction'],v['reference'],metric) for v in full],np.float32)
    scores = np.array([[score(p[j]['prediction'],full[j]['reference'],metric) for p in pruned]
                       for j in range(len(ids))],np.float32)
    consistency = np.array([[score(p[j]['prediction'],full[j]['prediction'],metric) for p in pruned]
                            for j in range(len(ids))],np.float32)
    values = dict(row_ids=ids,nll_sha=np.array(nll_sha),metric=np.array(metric),
                  full_score=full_score,scores=scores,consistency=consistency)
    if metric == 'exact':
        values.update(full_correct=full_score.astype(bool),correct=scores.astype(bool))
    np.savez_compressed(output,**values)
    validate_quality(output,len(records),nll_sha)


def alignment(path, delta):
    from scipy.stats import spearmanr
    from .targets import degradation
    with np.load(path,allow_pickle=False) as f:
        quality = np.maximum(f['full_score'][:,None]-f['scores'],0)
        nll = degradation(delta[f['row_ids']])
        per_k = []
        for j,k in enumerate(K):
            rho = spearmanr(nll[:,j],quality[:,j]).statistic
            per_k.append(dict(k=int(k),spearman=float(rho) if np.isfinite(rho) else None,
                              quality_drop=float(quality[:,j].mean()),nll_drop=float(nll[:,j].mean())))
    return per_k


def generate_pilot(root, source, records, policy, split, target_input, projected, base_input,
                   per_split=256, seed=42, metric='rouge_l_f1', batch_size=4, gpus=2,
                   task_filter=()):
    """Reuse the repository's resumable full/top-K generator on two GPU shards.

    Use EXACTLY the Layer-17 token-selection scores that generated the NLL labels.
    The pilot is sampled without NLL or quality labels, independently per fixed split.
    """
    import router_kaggle as rk
    from router_reference_experiment import run_generation
    from internvl_benchmark.store import digest, read_json, atomic_json, atomic_jsonl
    root,source = Path(root),Path(source)
    root.mkdir(parents=True,exist_ok=True)
    target = Path(target_input)
    if not (target/'targets.npy').exists():
        raise FileNotFoundError('TARGET_INPUT must contain original Layer-17 targets.npy')
    if digest(target/'targets.npy') != policy['targets_sha256']:
        raise ValueError('Selection target SHA differs from Generation NLL policy')
    original,frames,_ = rk.read_subset(source/'router/router_nll.json','main')
    for x,y in zip(original,records,strict=True):
        if (x['frame_key'],x['question'],x['answer']) != (y['frame_key'],y['question'],y['answer']):
            raise ValueError('Generation source and training rows differ')
    rng = np.random.default_rng(seed)
    cohort = []
    for part in range(3):
        pool = np.flatnonzero(split==part)
        if task_filter:
            pool = np.array([i for i in pool if original[i]['task'] in task_filter],dtype=int)
        if not len(pool):
            raise ValueError('Empty pilot split after task filter')
        cohort.extend(rng.choice(pool,min(per_split,len(pool)),replace=False).tolist())
    ids = np.array(sorted(cohort),dtype=np.int64)
    chosen = [original[i] for i in ids]
    base,base_id = rk.get_base(base_input)
    receipt = rk.find_cache(projected,frames,base_id,required_id=policy['cache_id'])
    if receipt is None:
        raise FileNotFoundError('Original projected cache required for T5')
    merged,model_id = rk.prepare_llm(base,root/'merged')
    if model_id != policy['model']:
        raise ValueError('Generation model differs from original NLL model')
    selected = root/'selection'
    selected.mkdir(exist_ok=True)
    array = np.load(target/'targets.npy',mmap_mode='r',allow_pickle=False)
    if array.shape != (len(records),1536):
        raise ValueError('Unexpected selection target shape')
    identity = dict(row_ids=ids.tolist(),target_sha=digest(target/'targets.npy'),model=model_id,
                    metric=metric,seed=seed,batch_size=batch_size,gpus=gpus)
    if (root/'pilot.json').exists() and read_json(root/'pilot.json') != identity:
        raise ValueError('Pilot identity changed; choose a fresh pilot output folder')
    atomic_json(root/'pilot.json',identity)
    np.save(selected/'targets.npy',array[ids])
    atomic_jsonl(selected/'samples.jsonl',rk.mapping_for(chosen))
    atomic_json(selected/'manifest.json',dict(targets_sha256=digest(selected/'targets.npy')))
    devices = rk.gpu_devices(gpus)
    files = {}
    for k in (None,*map(int,K)):
        name = 'full' if k is None else str(k)
        print('Generate T5',name,len(ids),'QA',flush=True)
        files[name] = str(run_generation(root/name,chosen,receipt,base,merged,selected,devices,
                                        batch_size=batch_size,ks=None if k is None else [k]*len(ids)))
    quality = root/'quality.npz'
    from internvl_router_crb.data import NLL_SHA
    build_quality(quality,records,ids,files,metric,NLL_SHA)
    return quality
