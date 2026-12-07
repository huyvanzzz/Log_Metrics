"""Isolated two-GPU analysis worker with durable per-stage batch journals."""
import argparse
import math
import os
from pathlib import Path
import threading
import time
import numpy as np
from filelock import FileLock
from internvl_benchmark.store import atomic_json,read_json,digest
from .storage import Journal,PromptShard,shard_indices
from .config import BATCH_SIZE,RANKING_LAYERS,LAYER_GROUPS,TOP_K,validate_batch_size,validate_top_k


def _numpy(value):
    if hasattr(value,'detach'):return value.detach().cpu().numpy()
    return np.asarray(value)


def _execute_batches(config,rank,rows,model,tokenizer,reader,progress=lambda value:None,*,operations=None):
    """Run each fixed-membership batch; injectable operations support CPU fixtures."""
    from .collector import collect_prompt_attention,collect_replay_attention,prepare_replay_batch,score_fixed_answer
    from .measurement import generate,condition_specs,selected_for_condition,zero_embeddings,relative_drop
    from .localization import match_targets
    from internvl_benchmark.adapter import fuse_and_compact
    ops=dict(prompt=collect_prompt_attention,replay=collect_replay_attention,prepare=prepare_replay_batch,
             score=score_fixed_answer,generate=generate,zero=zero_embeddings,fuse=fuse_and_compact)
    ops.update(operations or {})
    def features(batch_rows):
        values=[reader[r['feature_index']] for r in batch_rows]
        for value in values:
            array=np.asarray(value)
            if not np.isfinite(array).all():raise ValueError('Nonfinite projected cache batch')
            if operations is None and (array.shape!=(6,256,2048) or array.dtype!=np.float16):
                raise ValueError('Projected cache batch geometry/dtype mismatch')
        return values
    indices=shard_indices(config['count'],rank,config['shards']);journal=Journal(Path(config['output'])/'state',config['fingerprint'])
    batch_size=validate_batch_size(config.get('batch_size',BATCH_SIZE))
    top_k=validate_top_k(config.get('top_k',config.get('measurement',{}).get('policy',{}).get('k',TOP_K)))
    kind=config['kind'];units=1 if kind=='prompt' else (2 if kind=='generated' else 28)
    work_total=math.ceil(len(indices)/batch_size)*units;work=0
    shard=PromptShard(config,rank) if kind=='prompt' else None
    def notify(stage,processed,**extra):progress(dict(stage=stage,processed=processed,work=work,work_total=work_total,**extra))
    for local in range(0,len(indices),batch_size):
        ids=indices[local:local+batch_size];batch_rows=[rows[i] for i in ids];key=f'batch-{ids[0]:06d}'
        if kind=='prompt':
            if all(i in shard.done for i in range(local,local+len(ids))):
                work+=1;notify('prompt',local+len(ids));continue
            if any(i in shard.done for i in range(local,local+len(ids))):raise ValueError('Partial fixed batch commit')
            projected=features(batch_rows)
            fused=ops['fuse'](model,batch_rows,projected)
            if 'image_positions' not in fused and 'input_ids' in fused:
                width=fused['input_ids'].shape[1]
                fused['image_positions']=[[width-len(r['input_ids'])+p for p in r['image_positions']] for r in batch_rows]
            notify('prompt_batch',local)
            values=_numpy(ops['prompt'](model,fused,layer_ids=config['layers'])).astype(np.float32,copy=False)
            shard.commit(local,values);work+=1;notify('prompt',local+len(ids));continue
        saved=journal.load('generation',key)
        projected=None
        if saved is None:
            projected=features(batch_rows)
            notify('generation_batch',local)
            records=ops['generate'](model,tokenizer,batch_rows,projected)
            if len(records)!=len(ids) or [r['sample_id'] for r in records]!=[r['sample_id'] for r in batch_rows]:raise ValueError('Generation sample coverage mismatch')
            journal.save('generation',key,dict(ids=ids,records=records));saved=journal.load('generation',key)
        if saved[0]['ids']!=ids:raise ValueError('Generation membership changed')
        records=saved[0]['records'];valid=np.array([r['generation_status']=='valid' for r in records],dtype=bool)
        work+=1;notify('generation',local)
        baseline=journal.load('baseline',key)
        replay_batch=None
        def prepare():
            nonlocal projected,replay_batch
            if replay_batch is None:
                if projected is None:projected=features(batch_rows)
                replay_batch=ops['prepare'](model,batch_rows,projected,[r['generated_ids'] for r in records],special_ids=tokenizer.all_special_ids)
            return replay_batch
        if baseline is None:
            b=prepare();query=[p if valid[i] else [] for i,p in enumerate(b['content_query_positions'])]
            decisions=[];query_groups={};bindings=[]
            if kind=='probing':
                for i,(row,record) in enumerate(zip(batch_rows,records)):
                    loc=[]
                    for partition,targets in row.get('localization_targets',{}).items():
                        audit=match_targets(tokenizer,record['generated_ids'],targets,generation_status=record['generation_status'])
                        names=[]
                        for j,decision in enumerate(audit):
                            if decision['status']=='eligible':
                                name=f'target_{i}_{partition}_{j}';positions=[[] for _ in ids]
                                positions[i]=[b['generated_positions'][i][t] for t in decision['token_indices']]
                                query_groups[name]=positions;names.append(name);bindings.append((name,i))
                        loc.append(dict(partition=partition,decisions=audit,map_names=names))
                    decisions.append(dict(sample_id=row['sample_id'],generation_status=record['generation_status'],localization=loc))
            notify('baseline_batch',local)
            requested_layers=config['layers'] if kind=='generated' or query_groups else list(RANKING_LAYERS)
            reduced=ops['replay'](model,b,query,prompt_mask=b['prompt_mask'],layer_ids=requested_layers,query_groups=query_groups)
            counts=_numpy(reduced['query_count']).astype(np.int64)
            if kind=='generated':
                arrays=dict(visual=_numpy(reduced['visual']).astype(np.float32),groups=_numpy(reduced['groups']).astype(np.float32),counts=counts,valid=valid)
                metadata=dict(ids=ids,valid_indices=np.flatnonzero(valid).tolist(),audit=[dict(sample_id=r['sample_id'],generation_status=r['generation_status']) for r in records])
            else:
                scores=_numpy(ops['score'](model,b)).astype(np.float32);scores[~valid]=0
                if not np.isfinite(scores).all():raise ValueError('Nonfinite baseline score')
                targetmaps=[];mapping={}
                for name,i in bindings:
                    maps=_numpy(reduced['targets'][name])[i]
                    mapping[name]=len(targetmaps);targetmaps.append(np.stack([maps[a:z+1].mean(0) for a,z in LAYER_GROUPS]))
                for row in decisions:
                    for loc in row['localization']:loc['map_indices']=[mapping[n] for n in loc.pop('map_names')]
                arrays=dict(ranking=_numpy(reduced['visual'])[:,[requested_layers.index(layer) for layer in RANKING_LAYERS]].astype(np.float32),scores=scores,valid=valid,counts=counts,
                    targetmaps=np.stack(targetmaps).astype(np.float32) if targetmaps else np.empty((0,6,config['visual_tokens']),dtype=np.float32))
                metadata=dict(ids=ids,records=decisions,valid_indices=np.flatnonzero(valid).tolist())
            journal.save('baseline',key,metadata,arrays);baseline=journal.load('baseline',key)
        if baseline[0]['ids']!=ids:raise ValueError('Baseline membership changed')
        work+=1;notify('baseline',local)
        if kind=='probing':
            arrays=baseline[1]
            for spec in condition_specs():
                stage='condition_'+spec['key'];old=journal.load(stage,key)
                if old is None:
                    selected=selected_for_condition(spec,batch_rows,arrays['ranking'],top_k=top_k)
                    b=prepare()
                    # zero_embeddings expects a rectangular physical-position tensor.
                    import torch
                    b=dict(b,image_positions=torch.as_tensor(b['image_positions'],device=b['inputs_embeds'].device))
                    notify('causal_batch',local,condition=spec['key'])
                    changed=ops['zero'](b,selected,spec['action'])
                    scores=_numpy(ops['score'](model,changed)).astype(np.float32);scores[~valid]=0
                    drops=np.array([relative_drop(float(a),float(z)) if ok else 0. for a,z,ok in zip(arrays['scores'],scores,valid)],dtype=np.float64)
                    journal.save(stage,key,dict(ids=ids,valid_indices=np.flatnonzero(valid).tolist(),selected_indices=selected),dict(scores=scores,drops=drops,valid=valid))
                elif old[0]['ids']!=ids:raise ValueError('Condition membership changed')
                work+=1;notify('causal',local,condition=spec['key'])
        notify('batch_complete',local+len(ids))
    return dict(processed=len(indices),work=work,work_total=work_total)


def execute_batches(config,rank,rows,model,tokenizer,reader,progress=lambda value:None,*,operations=None):
    import torch
    with torch.inference_mode():
        return _execute_batches(config,rank,rows,model,tokenizer,reader,progress,operations=operations)


def check_peer_failure(root,rank,fingerprint):
    peer=1-rank;path=Path(root)/f'status{peer}.json'
    if path.exists():
        state=read_json(path)
        if state.get('fingerprint')==fingerprint and state.get('state')=='failed':
            raise RuntimeError(f"GPU {peer} failed: {state.get('error','unknown worker error')}")


def run_worker(config_path,rank):
    from .runtime import read_run
    from internvl_benchmark.cache import CacheReader
    from internvl_benchmark.store import read_jsonl
    config=read_run(config_path);root=Path(config['output']);root.mkdir(parents=True,exist_ok=True)
    status=dict(rank=rank,fingerprint=config['fingerprint'],state='preflight',stage='loading',processed=0,work=0,work_total=0,pid=os.getpid())
    mutex=threading.Lock();stop=threading.Event();start=time.monotonic()
    def progress(values):
        if values.get('stage') and values.get('state',status['state'])=='running':
            check_peer_failure(root,rank,config['fingerprint'])
        with mutex:
            status.update(values);status['heartbeat']=time.time();status['elapsed_seconds']=time.monotonic()-start
            atomic_json(root/f'status{rank}.json',status)
    def heartbeat():
        while not stop.wait(10):progress({})
    with FileLock(str(root/f'worker{rank}.lock'),timeout=0):
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        try:
            progress({})
            if digest(config['inputs_file'])!=config['inputs_sha256']:raise ValueError('Input mapping checksum mismatch')
            rows=read_jsonl(config['inputs_file']);reader=CacheReader(config['cache_receipt'])
            if len(rows)!=config['count']:raise ValueError('Input count mismatch')
            from .preflight import numerical_preflight
            model,report=numerical_preflight(config,rank,rows,reader,progress)
            model.requires_grad_(False)
            atomic_json(root/f'preflight{rank}.json',report)
            progress(dict(state='ready',stage='preflight_complete'))
            while True:
                check_peer_failure(root,rank,config['fingerprint'])
                gate=root/'go.json'
                if gate.exists():
                    if read_json(gate).get('fingerprint')!=config['fingerprint']:raise ValueError('Preflight gate identity mismatch')
                    break
                stop.wait(2)
            from transformers import AutoTokenizer
            tokenizer=AutoTokenizer.from_pretrained(config['artifacts']['model_dir'],trust_remote_code=True,use_fast=False,local_files_only=True)
            progress(dict(state='running',stage='measurement'))
            result=execute_batches(config,rank,rows,model,tokenizer,reader,progress)
            progress(dict(state='done',stage='complete',**result))
        except BaseException as exc:
            progress(dict(state='failed',stage='failed',error=f'{type(exc).__name__}: {exc}'))
            raise
        finally:
            stop.set();thread.join(timeout=11)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--rank',type=int,choices=(0,1),required=True)
    args=parser.parse_args();run_worker(args.config,args.rank)

if __name__=='__main__':main()
