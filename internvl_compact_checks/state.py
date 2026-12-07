"""Torch-free immutable records, stable generation batches and task dependencies."""
import hashlib
from importlib.metadata import version
from pathlib import Path
import numpy as np
from internvl_benchmark.store import identity,digest,atomic_json,read_json,read_jsonl
from internvl_analysis.storage import Journal
from .config import SCHEMA,validate_options


def root_path(path):
    p=Path(path).resolve()
    return p.parent if p.name=='run.json' else p


def execution_identity():
    root=Path(__file__).parent
    files=('config.py','measurement.py','engine.py','state.py','worker.py','preflight.py','artifacts.py','runtime.py')
    shared=('internvl_benchmark/adapter.py','internvl_analysis/collector.py','internvl_analysis/measurement.py','internvl_analysis/localization.py','internvl_analysis/storage.py')
    return dict(files={name:digest(root/name) for name in files}|{name:digest(root.parent/name) for name in shared},
        versions={name:version(name) for name in ('torch','transformers','numpy','tokenizers','safetensors')})


def publish_run(root,run):
    root=root_path(root)
    raw={k:v for k,v in run.items() if k!='fingerprint'}
    atomic_json(root/'run.json',dict(raw,fingerprint=identity(raw)))
    return root/'run.json'


def read_run(path,*,check_execution=False):
    root=root_path(path);run=read_json(root/'run.json')
    if run.get('schema')!=SCHEMA:raise ValueError('Not a compact-checks run; use new OUTPUT')
    if identity({k:v for k,v in run.items() if k!='fingerprint'})!=run.get('fingerprint'):raise ValueError('Run fingerprint mismatch')
    validate_options(run['top_k'],run['batch_size'],run['tasks'])
    if digest(root/'inputs.jsonl')!=run['inputs_sha256']:raise ValueError('Input mapping checksum mismatch')
    rows=read_jsonl(root/'inputs.jsonl');available={r['sample_id'] for r in rows}
    if len(available)!=len(rows):raise ValueError('Duplicate source IDs')
    members=[sid for b in run['batches'] for sid in b['sample_ids']]
    if len(set(members))!=len(members) or set(members)!=set(run['work_ids']) or not set(members)<=available:raise ValueError('Generation batch mapping mismatch')
    if any(b['rank'] not in (0,1) or not 0<len(b['sample_ids'])<=run['batch_size'] for b in run['batches']):raise ValueError('Invalid generation batch')
    if check_execution and execution_identity()!=run['execution']:raise ValueError('Measurement code/library identity mismatch; use new OUTPUT')
    return run


def new_schedule(rows,work_ids,batch_size,previous=None):
    wanted=set(work_ids);available=[r['sample_id'] for r in rows if r['sample_id'] in wanted]
    if len(available)!=len(wanted):raise ValueError('Missing/duplicate workload IDs')
    old=[dict(b, sample_ids=list(b['sample_ids'])) for b in previous or []]
    assigned=[sid for b in old for sid in b['sample_ids']]
    if len(assigned)!=len(set(assigned)) or not set(assigned)<=wanted:raise ValueError('Cannot discard or duplicate published batches')
    if not old:
        mid=(len(available)+1)//2
        return [dict(rank=rank,sample_ids=part[i:i+batch_size]) for rank,part in enumerate((available[:mid],available[mid:])) for i in range(0,len(part),batch_size)]
    missing=[sid for sid in available if sid not in set(assigned)]
    counts=[sum(len(b['sample_ids']) for b in old if b['rank']==r) for r in (0,1)]
    for start in range(0,len(missing),batch_size):
        rank=0 if counts[0]<=counts[1] else 1;ids=missing[start:start+batch_size]
        old.append(dict(rank=rank,sample_ids=ids));counts[rank]+=len(ids)
    return old


def _identity_for(run,stage):
    if stage=='generation':return run['identities']['generation']
    if stage.startswith('condition_'):return run['identities']['causal']
    return run['identities']['shared']


def _key(sid):return hashlib.sha256(str(sid).encode()).hexdigest()


def _validate_record(run,stage,meta,arrays):
    def scalar(name,kind=None):
        a=np.asarray(arrays.get(name))
        if a.shape!=() or (kind=='bool' and a.dtype!=np.bool_) or (kind=='int' and not np.issubdtype(a.dtype,np.integer)):raise ValueError('Malformed scalar '+name)
        if not np.isfinite(a).all():raise ValueError('Nonfinite '+name)
        return a.item()
    def attention(a,shape,bound):
        a=np.asarray(a)
        if a.shape!=shape or a.dtype!=np.float32 or not np.isfinite(a).all() or (a<0).any() or (a.sum(-1,dtype=np.float64)>bound+1e-4*bound).any():raise ValueError('Invalid attention record')
    if stage=='generation':
        r=meta.get('record',{})
        if r.get('sample_id')!=meta.get('sample_id') or r.get('generation_status') not in ('valid','empty','invalid_multimodal_generation'):raise ValueError('Malformed generation record')
        ids=r.get('generated_ids',[])
        if any(type(i) is not int or i<0 for i in ids) or len(ids)>64:raise ValueError('Malformed generated IDs')
        if 'content_mask' in r and (len(r['content_mask'])!=len(ids) or any(type(x) is not bool for x in r['content_mask'])):raise ValueError('Malformed content mask')
    elif stage=='baseline':
        valid=scalar('valid','bool');count=scalar('count','int');scalar('score')
        if count<0 or (valid and count==0):raise ValueError('Invalid content count')
    elif stage.startswith('ranking_'):
        scalar('valid','bool');attention(arrays['map'],(1536,),24 if stage=='ranking_sum24' else 1)
    elif stage.startswith('phrase_'):
        a=np.asarray(arrays['maps'])
        if a.ndim!=2:raise ValueError('Invalid phrase map axes')
        attention(a,(len(a),1536),1);indices=[];parts=[]
        for entry in meta.get('localization',[]):
            part=entry.get('partition');parts.append(part)
            if part not in ('with_coordinates','without_coordinates'):raise ValueError('Invalid localization partition')
            ids=entry['map_indices']
            if len(ids)!=sum(d['status']=='eligible' for d in entry['decisions']) or any(type(j) is not int or not 0<=j<len(a) for j in ids):raise ValueError('Invalid phrase map binding')
            indices.extend(ids)
        if len(parts)!=len(set(parts)) or sorted(indices)!=list(range(len(a))):raise ValueError('Duplicate/orphan phrase maps')
    elif stage.startswith('condition_'):
        scalar('valid','bool');scalar('score');scalar('drop')
        chosen=meta.get('selected_indices',[])
        if len(chosen)!=run['top_k'] or len(set(chosen))!=len(chosen) or any(type(i) is not int or not 0<=i<1536 for i in chosen) or chosen!=sorted(chosen):raise ValueError('Invalid compact selection')
    else:raise ValueError('Unknown journal stage')


def load_record(root,run,sid,stage):
    value=Journal(root_path(root)/'work',_identity_for(run,stage)).load(stage,_key(sid))
    if value is not None:
        if value[0].get('sample_id')!=sid:raise ValueError('Journal membership mismatch')
        _validate_record(run,stage,*value)
    return value


def save_record(root,run,sid,stage,metadata,arrays=None):
    meta=dict(metadata,sample_id=sid)
    _validate_record(run,stage,meta,arrays or {})
    Journal(root_path(root)/'work',_identity_for(run,stage)).save(stage,_key(sid),meta,arrays)


def rows_for(root,run,task,rank=None):
    ids=set(run['work_ids']) if rank is None else {sid for b in run['batches'] if b['rank']==rank for sid in b['sample_ids']}
    rows=[r for r in read_jsonl(root_path(root)/'inputs.jsonl') if r['sample_id'] in ids]
    if task.startswith('localization'):
        rows=[r for r in rows if any(r.get('localization_targets',{}).values())]
    return rows


def _stages(tasks):
    stages=['generation']
    for task in tasks:
        if task.startswith('causal_'):
            stages.extend(['baseline','ranking_'+task.removeprefix('causal_')])
        else:stages.append('phrase_'+task.removeprefix('localization_'))
    return list(dict.fromkeys(stages))


def ready_for(root,run,task):
    tasks=run['tasks'] if task=='shared' else [task]
    for t in tasks:
        for row in rows_for(root,run,t):
            if any(load_record(root,run,row['sample_id'],s) is None for s in _stages([t])):return False
    return True


def task_complete(root,run,task,rank=None):
    if task!='shared' and (root_path(root)/'results'/task/'complete.json').exists():
        from .reporting import verify_task
        verify_task(root_path(root),run,task)
        return True
    if task=='shared':
        return all(all(load_record(root,run,r['sample_id'],s) is not None for s in _stages([t])) for t in run['tasks'] for r in rows_for(root,run,t,rank))
    if task.startswith('localization_'):
        return all(load_record(root,run,r['sample_id'],'phrase_'+task.rsplit('_',1)[1]) is not None for r in rows_for(root,run,task,rank))
    from .measurement import causal_specs
    specs=causal_specs([task.removeprefix('causal_')])
    for row in rows_for(root,run,task,rank):
        if any(load_record(root,run,row['sample_id'],s) is None for s in _stages([task])):return False
        for spec in specs:
            if load_record(root,run,row['sample_id'],'condition_'+spec['key']) is None:return False
    return True
