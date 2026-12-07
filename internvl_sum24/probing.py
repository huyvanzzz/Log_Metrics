"""Generated-query and literal-phrase sum24 replay; ten zero-embedding interventions."""
from pathlib import Path
import numpy as np
from internvl_benchmark.store import atomic_json,read_json
from internvl_analysis.storage import Journal,shard_indices
from .config import CAUSAL_K,LAYERS,VISUAL_TOKENS
from .data import sum_layers,topk_indices,validate_sum


def condition_specs():
    return [dict(key=f'{kind}_{action}',kind=kind,action=action) for kind in ('top','bottom') for action in ('remove','keep')]+[
        dict(key=f'random_{repeat}_{action}',kind='random',repeat=repeat,action=action) for repeat in range(3) for action in ('remove','keep')]


def _numpy(value):return value.detach().cpu().numpy() if hasattr(value,'detach') else np.asarray(value)


def _selected(spec,rows,ranking,k=CAUSAL_K):
    from .config import validate_causal_k
    k=validate_causal_k(k)
    if spec['kind']=='random':
        from internvl_analysis.measurement import random_indices
        return [random_indices(r['sample_id'],k=k)[spec['repeat']] for r in rows]
    return topk_indices(ranking,k,largest=spec['kind']=='top').tolist()


def _batch(root,run,ids,rows,model,tokenizer,cache,ops,progress,check):
    """Own GPU temporaries only for one batch; all released before the next batch."""
    import torch
    from internvl_analysis.localization import match_targets
    from internvl_analysis.measurement import relative_drop
    journal=Journal(Path(root)/'probing/state',run['identities']['probing']);key=f'batch-{ids[0]:06d}'
    batch_rows=[rows[i] for i in ids];features=None;replay=None
    def read_features():
        nonlocal features
        if features is None:
            features=[cache[r['feature_index']] for r in batch_rows]
            if not ops.get('fixture') and any(np.asarray(a).shape!=(6,256,2048) or np.asarray(a).dtype!=np.float16 or not np.isfinite(a).all() for a in features):
                raise ValueError('Invalid projected feature batch')
        return features
    def prepare(records):
        nonlocal replay
        if replay is None:replay=ops['prepare'](model,batch_rows,read_features(),[r['generated_ids'] for r in records],special_ids=tokenizer.all_special_ids)
        return replay
    check();saved=journal.load('generation',key)
    if saved is None:
        progress(stage='probing_generation',condition=None)
        records=ops['generate'](model,tokenizer,batch_rows,read_features())
        if len(records)!=len(ids) or [r['sample_id'] for r in records]!=[r['sample_id'] for r in batch_rows]:raise ValueError('Generation membership mismatch')
        journal.save('generation',key,dict(ids=ids,records=records));saved=journal.load('generation',key)
    if saved[0]['ids']!=ids:raise ValueError('Generation IDs differ')
    records=saved[0]['records'];valid=np.array([r['generation_status']=='valid' for r in records],dtype=bool)
    progress(stage='probing_generation_committed',advance=1)
    check();saved=journal.load('baseline',key)
    if saved is None:
        b=prepare(records);query=[positions if valid[i] else [] for i,positions in enumerate(b['content_query_positions'])]
        decisions=[];query_groups={};bindings=[]
        for i,(row,record) in enumerate(zip(batch_rows,records)):
            partitions=[]
            for partition,targets in row.get('localization_targets',{}).items():
                audit=match_targets(tokenizer,record['generated_ids'],targets,generation_status=record['generation_status']);names=[]
                for j,decision in enumerate(audit):
                    if decision['status']!='eligible':continue
                    name=f'target_{i}_{partition}_{j}';positions=[[] for _ in ids]
                    positions[i]=[b['generated_positions'][i][q] for q in decision['token_indices']]
                    query_groups[name]=positions;names.append(name);bindings.append((name,i))
                partitions.append(dict(partition=partition,decisions=audit,map_names=names))
            decisions.append(dict(sample_id=row['sample_id'],generation_status=record['generation_status'],localization=partitions))
        progress(stage='probing_replay',condition=None)
        reduced=ops['replay'](model,b,query,layer_ids=list(LAYERS),query_groups=query_groups)
        ranking=sum_layers(reduced['visual']);counts=_numpy(reduced['query_count']).astype(np.int64)
        targetmaps=[];mapping={}
        for name,i in bindings:
            mapping[name]=len(targetmaps);targetmaps.append(sum_layers(_numpy(reduced['targets'][name])[i]))
        for row in decisions:
            for loc in row['localization']:loc['map_indices']=[mapping[name] for name in loc.pop('map_names')]
        scores=_numpy(ops['score'](model,b)).astype(np.float32);scores[~valid]=0
        if not np.isfinite(scores).all():raise ValueError('Nonfinite baseline log score')
        arrays=dict(ranking=ranking,scores=scores,valid=valid,counts=counts,targetmaps=np.stack(targetmaps).astype('f4') if targetmaps else np.empty((0,VISUAL_TOKENS),dtype='f4'))
        journal.save('baseline',key,dict(ids=ids,records=decisions,valid_indices=np.flatnonzero(valid).tolist()),arrays)
        saved=journal.load('baseline',key)
        del reduced,ranking,targetmaps,b
    if saved[0]['ids']!=ids or not np.array_equal(saved[1]['valid'],valid):raise ValueError('Baseline membership/validity differs')
    arrays=saved[1];validate_sum(arrays['ranking'])
    progress(stage='probing_baseline_committed',advance=1)
    for spec in condition_specs():
        check();stage='condition_'+spec['key'];old=journal.load(stage,key)
        if old is None:
            selected=_selected(spec,batch_rows,arrays['ranking'],k=run['policy'].get('causal_top_k',CAUSAL_K));b=prepare(records)
            b=dict(b,image_positions=torch.as_tensor(b['image_positions'],device=b['inputs_embeds'].device,dtype=torch.long))
            progress(stage='probing_condition',condition=spec['key'])
            changed=ops['zero'](b,selected,spec['action']);scores=_numpy(ops['score'](model,changed)).astype(np.float32);scores[~valid]=0
            if not np.isfinite(scores).all():raise ValueError('Nonfinite intervention score')
            drops=np.array([relative_drop(float(a),float(z)) if ok else 0. for a,z,ok in zip(arrays['scores'],scores,valid)],dtype=np.float64)
            journal.save(stage,key,dict(ids=ids,valid_indices=np.flatnonzero(valid).tolist(),selected_indices=selected),dict(scores=scores,drops=drops,valid=valid))
            del changed,b,scores
        elif old[0]['ids']!=ids or not np.array_equal(old[1]['valid'],valid):raise ValueError('Condition membership differs')
        progress(stage='probing_condition_committed',condition=spec['key'],advance=1)


def _validate_journals(root,run,rank):
    count=run['policy']['probing_count'];batch=run['policy']['batch_size'];indices=shard_indices(count,rank)
    journal=Journal(Path(root)/'probing/state',run['identities']['probing'])
    for start in range(0,len(indices),batch):
        ids=indices[start:start+batch];key=f'batch-{ids[0]:06d}'
        baseline=None
        for stage in ['generation','baseline',*['condition_'+s['key'] for s in condition_specs()]]:
            saved=journal.load(stage,key)
            if saved is None or saved[0]['ids']!=ids:raise ValueError('Incomplete probing journal coverage')
            if stage=='generation':
                if len(saved[0]['records'])!=len(ids):raise ValueError('Generation coverage differs')
            elif stage=='baseline':
                baseline=saved[1];validate_sum(baseline['ranking']);validate_sum(baseline['targetmaps'])
                if baseline['scores'].shape!=(len(ids),) or baseline['valid'].shape!=(len(ids),) or not np.isfinite(baseline['scores']).all():raise ValueError('Malformed probing baseline')
            elif not np.array_equal(saved[1]['valid'],baseline['valid']) or not np.isfinite(saved[1]['drops']).all() or not np.isfinite(saved[1]['scores']).all():raise ValueError('Malformed causal condition')
    return indices


def probing_complete(root,run,rank):
    path=Path(root)/'probing'/f'shard{rank}.json'
    if not path.exists():return False
    receipt=read_json(path)
    if receipt.get('fingerprint')!=run['identities']['probing']:raise ValueError('Probing shard identity differs')
    indices=_validate_journals(root,run,rank)
    if receipt.get('count')!=len(indices):raise ValueError('Probing shard count differs')
    return True


def execute_probing(root,run,rank,rows,model,tokenizer,cache,*,progress=lambda **k:None,check=lambda:None,operations=None):
    import torch
    from internvl_analysis.collector import collect_replay_attention,prepare_replay_batch,score_fixed_answer
    from internvl_analysis.measurement import generate,zero_embeddings
    ops=dict(generate=generate,prepare=prepare_replay_batch,replay=collect_replay_attention,score=score_fixed_answer,zero=zero_embeddings,fixture=operations is not None)
    ops.update(operations or {})
    indices=shard_indices(len(rows),rank);batch=run['policy']['batch_size'];work=0
    def notify(**value):
        nonlocal work
        work+=value.pop('advance',0);progress(**value,work=work)
    with torch.inference_mode():
        for start in range(0,len(indices),batch):
            ids=indices[start:start+batch];_batch(root,run,ids,rows,model,tokenizer,cache,ops,notify,check)
            progress(stage='probing_batch_complete',processed=start+len(ids),work=work)
    _validate_journals(root,run,rank)
    atomic_json(Path(root)/'probing'/f'shard{rank}.json',dict(fingerprint=run['identities']['probing'],count=len(indices),rank=rank))
    return dict(processed=len(indices),work=work)
