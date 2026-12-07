"""Independent causal/localization tasks with shared, sample-keyed generation."""
import hashlib
import time
from pathlib import Path
import numpy as np
from internvl_analysis.storage import Journal, shard_indices
from .config import LAYERS, VISUAL_TOKENS, CAUSAL_K
from .data import sum_layers, validate_sum
from .probing import condition_specs, _selected, _numpy


def _journal(root,run,stage):
    task='generation' if stage=='generation' else 'localization' if stage=='phrase_maps' else 'causal'
    return Journal(Path(root)/'probing_v2/state',run['identities'][task])


def _key(sample_id):return hashlib.sha256(str(sample_id).encode()).hexdigest()


def load_sample(root,run,sample_id,stage):
    saved=_journal(root,run,stage).load(stage,_key(sample_id))
    if saved is not None and saved[0].get('sample_id')!=sample_id:raise ValueError('Sample journal membership mismatch')
    return saved


def _save(root,run,row,stage,meta,arrays=None):
    _journal(root,run,stage).save(stage,_key(row['sample_id']),dict(meta,sample_id=row['sample_id']),arrays)


def _has_targets(row):
    return any(bool(targets) for targets in row.get('localization_targets',{}).values())


def task_complete(root,run,rows,task):
    if task not in ('causal','localization'):raise ValueError('Unknown probing task')
    stages=['generation','phrase_maps'] if task=='localization' else ['generation','causal_baseline',*['condition_'+s['key'] for s in condition_specs()]]
    for row in rows:
        if task=='localization' and not _has_targets(row):continue
        for stage in stages:
            saved=load_sample(root,run,row['sample_id'],stage)
            if saved is None:return False
            meta,a=saved
            if stage=='generation':
                if meta['record']['sample_id']!=row['sample_id']:raise ValueError('Generation membership mismatch')
            elif stage=='phrase_maps':
                validate_sum(a['targetmaps'])
                if a['targetmaps'].ndim!=2:raise ValueError('Malformed target maps')
                for part in meta['localization']:
                    if any(i<0 or i>=len(a['targetmaps']) for i in part['map_indices']):raise ValueError('Invalid target map binding')
            elif stage=='causal_baseline':
                validate_sum(a['ranking'])
                if a['ranking'].shape!=(VISUAL_TOKENS,) or not np.isfinite(a['score']).all():raise ValueError('Malformed causal baseline')
            elif not np.isfinite(a['scores']).all() or not np.isfinite(a['drops']).all():raise ValueError('Nonfinite causal condition')
    return True


def _features(rows,cache,fixture):
    values=[cache[r['feature_index']] for r in rows]
    if not fixture and any(np.asarray(a).shape!=(6,256,2048) or np.asarray(a).dtype!=np.float16 or not np.isfinite(a).all() for a in values):raise ValueError('Invalid projected features')
    return values


def _batch(root,run,rank,rows,model,tok,cache,tasks,ops,progress,check):
    import torch
    from internvl_analysis.localization import match_targets
    from internvl_analysis.measurement import relative_drop
    def saved(row,stage):return load_sample(root,run,row['sample_id'],stage)
    def prepare(batch):
        records=[saved(r,'generation')[0]['record'] for r in batch]
        return ops['prepare'](model,batch,_features(batch,cache,ops['fixture']),[r['generated_ids'] for r in records],special_ids=tok.all_special_ids)
    timing=dict(generation_seconds=0.,replay_seconds=0.,causal_seconds=0.)
    check();missing=[r for r in rows if saved(r,'generation') is None]
    if missing:
        progress(stage='generation',batch_size=len(missing))
        began=time.perf_counter()
        records=ops['generate'](model,tok,missing,_features(missing,cache,ops['fixture']))
        timing['generation_seconds']+=time.perf_counter()-began
        if len(records)!=len(missing) or [r['sample_id'] for r in records]!=[r['sample_id'] for r in missing]:raise ValueError('Generation membership mismatch')
        provenance=dict(rank=rank,sample_ids=[r['sample_id'] for r in missing],batch_size=run['policy']['batch_size'],attempt=run.get('attempt'))
        for row,record in zip(missing,records):_save(root,run,row,'generation',dict(record=record,batch=provenance))
    progress(stage='generation_committed',advance=len(missing))
    check();pending=[r for r in rows if ('causal' in tasks and saved(r,'causal_baseline') is None) or ('localization' in tasks and _has_targets(r) and saved(r,'phrase_maps') is None)]
    if pending:
        began=time.perf_counter()
        b=prepare(pending);records=[saved(r,'generation')[0]['record'] for r in pending]
        valid=np.array([r['generation_status']=='valid' for r in records],dtype=bool)
        query=[b['content_query_positions'][i] if 'causal' in tasks and saved(r,'causal_baseline') is None and valid[i] else [] for i,r in enumerate(pending)]
        groups={};bindings=[];audits={}
        for i,(row,record) in enumerate(zip(pending,records)):
            if 'localization' not in tasks or not _has_targets(row) or saved(row,'phrase_maps') is not None:continue
            partitions=[]
            for partition,targets in row.get('localization_targets',{}).items():
                decisions=match_targets(tok,record['generated_ids'],targets,generation_status=record['generation_status']);names=[]
                for j,d in enumerate(decisions):
                    if d['status']!='eligible':continue
                    name=f'target_{i}_{partition}_{j}';positions=[[] for _ in pending]
                    positions[i]=[b['generated_positions'][i][q] for q in d['token_indices']]
                    groups[name]=positions;names.append(name);bindings.append((name,i))
                partitions.append(dict(partition=partition,decisions=decisions,map_names=names))
            audits[i]=partitions
        need_causal='causal' in tasks and any(saved(r,'causal_baseline') is None for r in pending)
        reduced=None
        if need_causal or groups:
            progress(stage='replay',batch_size=len(pending))
            reduced=ops['replay'](model,b,query,layer_ids=list(LAYERS),query_groups=groups)
        timing['replay_seconds']+=time.perf_counter()-began
        if need_causal:
            ranking=sum_layers(reduced['visual']);counts=_numpy(reduced['query_count']).astype(np.int64)
            need=[i for i,r in enumerate(pending) if saved(r,'causal_baseline') is None]
            # Score only missing causal baselines. Local-only never invokes LM head.
            if need:
                began=time.perf_counter()
                sb=b if len(need)==len(pending) else prepare([pending[i] for i in need])
                scores=_numpy(ops['score'](model,sb)).astype('f4')
                timing['causal_seconds']+=time.perf_counter()-began
                del sb
            for slot,i in enumerate(need):
                score=float(scores[slot]) if valid[i] else 0.
                if not np.isfinite(score):raise ValueError('Nonfinite baseline score')
                _save(root,run,pending[i],'causal_baseline',{},dict(ranking=ranking[i],score=np.array(score,dtype='f4'),valid=np.array(valid[i]),count=np.array(counts[i])))
        for i,partitions in audits.items():
            maps=[]
            for part in partitions:
                part['map_indices']=[]
                for name in part.pop('map_names'):
                    part['map_indices'].append(len(maps));maps.append(sum_layers(_numpy(reduced['targets'][name])[i]))
            _save(root,run,pending[i],'phrase_maps',dict(generation_status=records[i]['generation_status'],localization=partitions),dict(targetmaps=np.stack(maps).astype('f4') if maps else np.empty((0,VISUAL_TOKENS),dtype='f4')))
        del b,reduced
    progress(stage='replay_committed')
    if 'causal' not in tasks:return timing
    for spec in condition_specs():
        check();stage='condition_'+spec['key'];missing=[r for r in rows if saved(r,stage) is None]
        if not missing:continue
        began=time.perf_counter()
        baselines=[saved(r,'causal_baseline')[1] for r in missing]
        ranking=np.stack([a['ranking'] for a in baselines]);selected=_selected(spec,missing,ranking,k=run['policy'].get('causal_top_k',CAUSAL_K));b=prepare(missing)
        b=dict(b,image_positions=torch.as_tensor(b['image_positions'],device=b['inputs_embeds'].device,dtype=torch.long))
        progress(stage='causal_condition',condition=spec['key'],batch_size=len(missing))
        changed=ops['zero'](b,selected,spec['action']);scores=_numpy(ops['score'](model,changed)).astype('f4')
        for i,(row,base) in enumerate(zip(missing,baselines)):
            valid=bool(base['valid']);score=float(scores[i]) if valid else 0.
            if not np.isfinite(score):raise ValueError('Nonfinite intervention score')
            drop=relative_drop(float(base['score']),score) if valid else 0.
            if not np.isfinite(drop):raise ValueError('Nonfinite intervention ratio')
            _save(root,run,row,stage,dict(selected_indices=selected[i]),dict(scores=np.array(score,dtype='f4'),drops=np.array(drop,dtype='f8'),valid=np.array(valid)))
        del changed,b
        timing['causal_seconds']+=time.perf_counter()-began
        progress(stage='causal_condition_committed',condition=spec['key'],advance=len(missing))

    return timing

def pending_rows(root,run,rows,tasks):
    return [row for row in rows if any(not task_complete(root,run,[row],task) for task in tasks)]


def execute_probing(root,run,rank,rows,model,tokenizer,cache,*,tasks=('causal','localization'),progress=lambda **kw:None,check=lambda:None,operations=None):
    import torch
    from internvl_analysis.collector import collect_replay_attention,prepare_replay_batch,score_fixed_answer
    from internvl_analysis.measurement import generate,zero_embeddings
    tasks=tuple(tasks)
    if not tasks or len(set(tasks))!=len(tasks) or any(t not in ('causal','localization') for t in tasks):raise ValueError('Invalid probing tasks')
    if len({r['sample_id'] for r in rows})!=len(rows):raise ValueError('Duplicate probing samples')
    ops=dict(generate=generate,prepare=prepare_replay_batch,replay=collect_replay_attention,score=score_fixed_answer,zero=zero_embeddings,fixture=operations is not None);ops.update(operations or {})
    indices=shard_indices(len(rows),rank);batch=run['policy']['batch_size']
    assigned=[rows[i] for i in indices]
    initial_pending={r['sample_id'] for r in pending_rows(root,run,assigned,tasks)}
    initial_complete=len(assigned)-len(initial_pending);new_committed=0
    timings=dict(generation_seconds=0.,replay_seconds=0.,causal_seconds=0.)
    with torch.inference_mode():
        for start in range(0,len(indices),batch):
            current=[rows[i] for i in indices[start:start+batch]]
            batch_timing=_batch(root,run,rank,current,model,tokenizer,cache,tasks,ops,progress,check)
            for key,value in batch_timing.items():timings[key]+=value
            new_committed+=sum(r['sample_id'] in initial_pending for r in current)
            progress(stage='probing_batch_complete',processed=initial_complete+new_committed,total=len(indices),new_committed=new_committed)
    for task in tasks:
        if not task_complete(root,run,[rows[i] for i in indices],task):raise ValueError('Incomplete probing task')
    return dict(processed=len(indices),tasks=list(tasks),timing=timings)
