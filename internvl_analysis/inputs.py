"""Native prompt IDs, immutable sample mapping, and test-only subset joins."""
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm
from internvl_benchmark.cache import frame_key, CAMERAS
from internvl_benchmark.store import digest, read_json, read_jsonl, identity
from .config import VISUAL_TOKENS, SEED


def tokenize_rows(rows,tokenizer,render,cache_index):
    result=[];seen=set()
    for i,row in enumerate(tqdm(rows,desc='Native prompts',unit='question')):
        if row['eval_id']!=i or row['sample_id'] in seen:raise ValueError('Prepared row IDs/order changed')
        seen.add(row['sample_id'])
        if set(row['camera_paths'])!=set(CAMERAS):raise ValueError('Missing canonical cameras')
        key=frame_key(row['camera_paths'])
        if key not in cache_index:raise ValueError('Test frame missing from projected cache')
        ids=list(map(int,tokenizer(render(row['question']),add_special_tokens=True,truncation=False)['input_ids']))
        positions=[j for j,value in enumerate(ids) if value==92546]
        if len(positions)!=VISUAL_TOKENS or not ids or positions[-1]==len(ids)-1:raise ValueError('Native image/query positions invalid')
        result.append(dict(row,row_index=i,input_ids=ids,image_positions=positions,
            feature_key=key,feature_index=int(cache_index[key]),prompt_length=len(ids),
            query_position=len(ids)-1,query_id=ids[-1],query_token=tokenizer.decode(ids[-1:]),image_token_id=92546))
    return result


def filtered_data(directory,rows):
    directory=Path(directory);manifest=read_json(directory/'manifest.json')
    from .config import COUNTS
    if manifest['counts']['causal']['questions']!=COUNTS['probing']:raise ValueError('Filtered dataset counts changed')
    if identity(manifest['identity'])!=manifest['fingerprint']:raise ValueError('Filtered manifest fingerprint mismatch')
    names=('causal.jsonl','localization_with_coordinates.jsonl','localization_without_coordinates.jsonl')
    for name in names:
        if digest(directory/name)!=manifest['identity']['file_sha256'][name]:raise ValueError('Filtered dataset checksum mismatch')
    causal=read_jsonl(directory/names[0]);source={r['sample_id']:r for r in rows};selected={}
    for row in causal:
        original=source.get(row['sample_id'])
        if original is None or any(row[k]!=original[k] for k in ('eval_id','question','answer','camera_paths')):
            raise ValueError('Filtered/prepared sample mismatch')
        if row['sample_id'] in selected:raise ValueError('Duplicate filtered sample')
        selected[row['sample_id']]=dict(original,localization_targets={'with_coordinates':[],'without_coordinates':[]})
    for name,partition,questions,targets in ((names[1],'with_coordinates',749,749),(names[2],'without_coordinates',210,652)):
        records=read_jsonl(directory/name)
        if len(records)!=questions or sum(len(r['targets']) for r in records)!=targets:raise ValueError('Localization counts changed')
        seen=set()
        for row in records:
            if row['sample_id'] not in selected or row['sample_id'] in seen:raise ValueError('Localization subset/ID mismatch')
            seen.add(row['sample_id']);original=selected[row['sample_id']]
            if any(row[k]!=original[k] for k in ('eval_id','question','answer','camera_paths')):raise ValueError('Localization source mismatch')
            original['localization_targets'][partition]=row['targets']
    return [selected[r['sample_id']] for r in rows if r['sample_id'] in selected],manifest['fingerprint']


def select_rows(rows,kind,*,generated_count=1000):
    if kind=='prompt':return list(rows)
    if kind=='generated':
        ordered=sorted(rows,key=lambda r:r['sample_id'])
        indices=np.random.Generator(np.random.PCG64(SEED)).choice(len(ordered),size=generated_count,replace=False)
        # Membership is random; physical writes retain original prepared order.
        ids={ordered[i]['sample_id'] for i in indices}
        return [r for r in rows if r['sample_id'] in ids]
    raise ValueError('Unknown subset kind')


def prepare_test_inputs(artifacts,cache_receipt):
    from transformers import AutoTokenizer
    from internvl_benchmark.inputs import render_prompt,conversation_factory
    tokenizer=AutoTokenizer.from_pretrained(artifacts['model_dir'],trust_remote_code=True,use_fast=False,local_files_only=True)
    for token,value in (('<IMG_CONTEXT>',92546),('<|im_end|>',92542),('</s>',2)):
        if tokenizer.convert_tokens_to_ids(token)!=value:raise ValueError('Native tokenizer special IDs changed')
    factory=conversation_factory(artifacts['model_dir'])
    rows=read_jsonl(artifacts['prepared_file'])
    if len(rows)!=16817 or len({frame_key(r['camera_paths']) for r in rows})!=189:raise ValueError('Test sample/frame coverage mismatch')
    return tokenize_rows(rows,tokenizer,lambda q:render_prompt(q,factory),cache_receipt['index'])
