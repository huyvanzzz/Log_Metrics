"""Sample-keyed shared replay and compact conditions for persistent workers."""
import json
import time
from pathlib import Path
import numpy as np
from .measurement import prepare_compact_replay,causal_specs,reduce_ranking


def _numpy(a):
    return a.detach().cpu().numpy() if hasattr(a,'detach') else np.asarray(a)


def _rows(root,run,rank):
    source=Path(root)/run.get('inputs_file','inputs.jsonl')
    mapping={r['sample_id']:r for r in (json.loads(line) for line in source.read_text(encoding='utf-8').splitlines() if line)}
    work=set(run.get('work_ids',mapping))
    return [[mapping[s] for s in batch['sample_ids'] if s in work] for batch in run['batches'] if batch['rank']==rank]


def _operations(operations):
    from internvl_analysis.collector import collect_replay_attention,score_fixed_answer
    from internvl_analysis.measurement import generate
    ops=dict(prepare=prepare_compact_replay,replay=collect_replay_attention,score=score_fixed_answer,generate=generate,fixture=operations is not None)
    ops.update(operations or {});return ops


def _features(rows,cache,fixture):
    values=[cache[r['feature_index']] for r in rows]
    if not fixture and any(np.asarray(v).shape!=(6,256,2048) or np.asarray(v).dtype!=np.float16 or not np.isfinite(v).all() for v in values):raise ValueError('Invalid projected features')
    return values


def execute_shared(root,run,rank,model,tokenizer,cache,*,progress=lambda **kw:None,check=lambda:None,operations=None):
    import torch
    from .state import load_record,save_record
    from internvl_analysis.localization import match_targets
    ops=_operations(operations)
    rankings=[t.removeprefix('causal_') for t in run['tasks'] if t.startswith('causal_')]
    phrase_layers=[int(t.removeprefix('localization_')) for t in run['tasks'] if t.startswith('localization_')]
    layer_ids=list(range(24)) if 'sum24' in rankings else sorted(set([int(r) for r in rankings]+phrase_layers))
    load=lambda r,s:load_record(root,run,r['sample_id'],s)
    def save(r,s,m,a=None):save_record(root,run,r['sample_id'],s,m,a)
    batches=_rows(root,run,rank);assigned=[row for batch in batches for row in batch]
    def complete(row):
        stages=['generation']
        if rankings:stages+=['baseline']+['ranking_'+value for value in rankings]
        if any(row.get('localization_targets',{}).values()):stages+=['phrase_'+str(layer) for layer in phrase_layers]
        return all(load(row,stage) is not None for stage in stages)
    initial_complete={row['sample_id'] for row in assigned if complete(row)}
    initial_processed=len(initial_complete);new_processed=0;processed=initial_processed;began=time.perf_counter()
    progress(stage='shared_resume',initial_processed=initial_processed,processed=processed,total=len(assigned))
    with torch.inference_mode():
        for rows in batches:
            if not rows:continue
            check();missing=[r for r in rows if load(r,'generation') is None]
            if missing:
                progress(stage='generation',batch_size=len(missing))
                # A partially published generation batch is rerun with its original membership.
                # Existing immutable records are retained; missing records never change batching.
                records=ops['generate'](model,tokenizer,rows,_features(rows,cache,ops['fixture']))
                if [r['sample_id'] for r in records]!=[r['sample_id'] for r in rows]:raise ValueError('Generation membership mismatch')
                provenance=dict(rank=rank,sample_ids=[r['sample_id'] for r in rows],batch_size=run['batch_size'],attempt=run.get('attempt'))
                for row,record in zip(rows,records):
                    if load(row,'generation') is None:save(row,'generation',dict(record=record,batch=provenance))
            check()
            pending=[r for r in rows if any(load(r,'ranking_'+v) is None for v in rankings) or (rankings and load(r,'baseline') is None) or (any(r.get('localization_targets',{}).values()) and any(load(r,'phrase_'+str(l)) is None for l in phrase_layers))]
            if pending:
                records=[load(r,'generation')[0]['record'] for r in pending]
                b=ops['prepare'](model,pending,_features(pending,cache,ops['fixture']),[r['generated_ids'] for r in records],special_ids=tokenizer.all_special_ids)
                valid=np.array([r['generation_status']=='valid' for r in records]);query=[b['content_query_positions'][i] if rankings and valid[i] else [] for i in range(len(pending))]
                groups={};audits={}
                for i,(row,record) in enumerate(zip(pending,records)):
                    partitions=[]
                    if phrase_layers:
                        for part,targets in row.get('localization_targets',{}).items():
                            decisions=match_targets(tokenizer,record['generated_ids'],targets,generation_status=record['generation_status']);names=[]
                            for j,d in enumerate(decisions):
                                if d['status']!='eligible':continue
                                name=f'target_{i}_{part}_{j}';positions=[[] for _ in pending];positions[i]=[b['generated_positions'][i][q] for q in d['token_indices']];groups[name]=positions;names.append(name)
                            partitions.append(dict(partition=part,decisions=decisions,map_names=names))
                    audits[i]=partitions
                reduced=None
                if rankings or groups:
                    progress(stage='replay',batch_size=len(pending))
                    reduced=ops['replay'](model,b,query,layer_ids=layer_ids,query_groups=groups)
                for ranking in rankings:
                    values=reduce_ranking(reduced['visual'],layer_ids,ranking)
                    for i,row in enumerate(pending):
                        if load(row,'ranking_'+ranking) is None:save(row,'ranking_'+ranking,{},dict(map=values[i],valid=np.array(valid[i])))
                if rankings:
                    missing_base=[r for r in pending if load(r,'baseline') is None]
                    if missing_base:
                        sb=b if len(missing_base)==len(pending) else ops['prepare'](model,missing_base,_features(missing_base,cache,ops['fixture']),[load(r,'generation')[0]['record']['generated_ids'] for r in missing_base],special_ids=tokenizer.all_special_ids)
                        progress(stage='baseline',batch_size=len(missing_base));scores=_numpy(ops['score'](model,sb))
                        for i,row in enumerate(missing_base):
                            ok=load(row,'generation')[0]['record']['generation_status']=='valid';score=float(scores[i]) if ok else 0.
                            if not np.isfinite(score):raise ValueError('Nonfinite baseline score')
                            count=len(sb['content_query_positions'][i]);save(row,'baseline',{},dict(score=np.array(score,dtype='f4'),count=np.array(count),valid=np.array(ok)))
                        del sb
                for i,row in enumerate(pending):
                    if not any(row.get('localization_targets',{}).values()):continue
                    for layer in phrase_layers:
                        stage='phrase_'+str(layer)
                        if load(row,stage) is not None:continue
                        parts=[];maps=[]
                        for part in audits[i]:
                            indices=[]
                            for name in part['map_names']:
                                indices.append(len(maps));maps.append(reduce_ranking(reduced['targets'][name],layer_ids,str(layer))[i])
                            parts.append(dict(partition=part['partition'],decisions=part['decisions'],map_indices=indices))
                        save(row,stage,dict(localization=parts,generation_status=records[i]['generation_status']),dict(maps=np.stack(maps).astype('f4') if maps else np.empty((0,1536),dtype='f4')))
                del b,reduced
            advanced=sum(row['sample_id'] not in initial_complete for row in rows)
            new_processed+=advanced;processed=initial_processed+new_processed
            progress(stage='shared_committed',processed=processed,total=len(assigned),advance=advanced,new_committed=new_processed)
    return dict(processed=processed,elapsed=time.perf_counter()-began)


def execute_causal(root,run,rank,task,model,tokenizer,cache,*,progress=lambda **kw:None,check=lambda:None,operations=None):
    import torch
    from .state import load_record,save_record
    from internvl_analysis.measurement import stable_indices,random_indices,relative_drop
    if task not in ('causal_sum24','causal_16','causal_17'):raise ValueError('Invalid causal task')
    ranking=task.removeprefix('causal_');ops=_operations(operations);began=time.perf_counter();processed=0
    with torch.inference_mode():
        for spec in causal_specs([ranking]):
            stage='condition_'+spec['key']
            for rows in _rows(root,run,rank):
                check();missing=[r for r in rows if load_record(root,run,r['sample_id'],stage) is None]
                if not missing:continue
                records=[];selected=[];bases=[]
                for row in missing:
                    sid=row['sample_id'];generation=load_record(root,run,sid,'generation');base=load_record(root,run,sid,'baseline');rankmap=load_record(root,run,sid,'ranking_'+ranking)
                    if generation is None or base is None or rankmap is None:raise ValueError('Run shared generation/replay cell before causal task')
                    records.append(generation[0]['record']);bases.append(base[1])
                    indices=random_indices(sid,k=run['top_k'])[spec['repeat']] if spec['kind']=='random' else stable_indices(rankmap[1]['map'],k=run['top_k'],largest=spec['kind']=='top')
                    selected.append(sorted(indices))
                progress(stage='causal_condition',condition=spec['key'],batch_size=len(missing))
                batch=ops['prepare'](model,missing,_features(missing,cache,ops['fixture']),[r['generated_ids'] for r in records],selections=selected,action=spec['action'],special_ids=tokenizer.all_special_ids)
                scores=_numpy(ops['score'](model,batch))
                for i,row in enumerate(missing):
                    ok=bool(bases[i]['valid']);score=float(scores[i]) if ok else 0.;drop=relative_drop(float(bases[i]['score']),score) if ok else 0.
                    if not np.isfinite(score) or not np.isfinite(drop):raise ValueError('Nonfinite compact condition')
                    save_record(root,run,row['sample_id'],stage,dict(selected_indices=selected[i]),dict(score=np.array(score,dtype='f4'),drop=np.array(drop,dtype='f8'),valid=np.array(ok)))
                del batch
                processed+=len(missing);progress(stage='condition_committed',condition=spec['key'],processed=processed,advance=len(missing))
    return dict(processed=processed,elapsed=time.perf_counter()-began)
