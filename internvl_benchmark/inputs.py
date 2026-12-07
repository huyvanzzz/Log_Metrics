"""One-time native multi-camera prompt tokenization and deterministic quotas."""
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
from tqdm.auto import tqdm

from .config import (CAMERA_KEYS, COUNT, EOS_TOKEN_ID, IMAGE_TOKEN_ID, MAX_NEW_TOKENS,
                     PAD_TOKEN_ID, SEED, TOP_K, VISUAL_TOKENS, validate_top_k)
from .store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl


def random_selection(sample_id,seed=SEED,*,top_k=TOP_K):
    validate_top_k(top_k)
    raw = hashlib.sha256(f'{seed}:{sample_id}'.encode('utf-8')).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(raw,'big')))
    return sorted(rng.choice(VISUAL_TOKENS,size=top_k,replace=False).tolist())


def answer_quota(tokenizer,answer):
    ids = tokenizer(answer,add_special_tokens=False)['input_ids']
    if not ids:
        raise ValueError('Reference answer has empty token content')
    return min(len(ids)+1,MAX_NEW_TOKENS)


def conversation_factory(model_dir):
    path = Path(model_dir)/'conversation.py'
    name = '_internvl_conversation_'+digest(path)[:16]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name,path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    factory = sys.modules[name].get_conv_template
    return lambda: factory('internvl2_5')


def render_prompt(question,factory):
    conversation = factory()
    content = ''.join(f'{camera}:<image>\n' for camera in CAMERA_KEYS)+question
    conversation.append_message(conversation.roles[0],content)
    conversation.append_message(conversation.roles[1],None)
    prompt = conversation.get_prompt()
    if prompt.count('<image>') != 6:
        raise ValueError('Native prompt must contain exactly six image placeholders')
    for _ in CAMERA_KEYS:
        prompt = prompt.replace('<image>','<img>'+'<IMG_CONTEXT>'*256+'</img>',1)
    return prompt


def read_inputs(path):
    return read_jsonl(path)


def prepare_inputs(prepared_file,model_dir,output_file,*,expected_count=COUNT,
                   tokenizer=None,conversation_factory=None,top_k=TOP_K):
    validate_top_k(top_k)
    output = Path(output_file)
    receipt_path = output.with_suffix('.identity.json')
    model_dir = Path(model_dir)
    files = ('tokenizer.model','tokenizer_config.json','special_tokens_map.json',
             'added_tokens.json','tokenization_internlm2.py','conversation.py','config.json')
    policy = dict(version=2,prepared_sha256=digest(prepared_file),count=expected_count,
        tokenizer={name:digest(model_dir/name) for name in files if (model_dir/name).is_file()},
        camera_order=list(CAMERA_KEYS),image_tokens=VISUAL_TOKENS,seed=SEED,top_k=top_k,
        quota='min(reference_no_specials_length+EOS,512)',prompt='native_internvl2_5_six_camera_labels')
    if receipt_path.exists():
        previous = read_json(receipt_path)
        if previous['policy'] != policy:
            raise ValueError('Prepared inputs identity mismatch; choose a new output')
        if not output.is_file() or digest(output)!=previous['sha256']:
            raise ValueError('Prepared inputs checksum mismatch')
        return previous
    if output.exists():
        raise ValueError('Inputs exist without completed receipt; preserve/remove incomplete inputs first')
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir),trust_remote_code=True,use_fast=False,
                                                   local_files_only=True)
    for token,expected in (('<IMG_CONTEXT>',IMAGE_TOKEN_ID),('<|im_end|>',EOS_TOKEN_ID),('</s>',PAD_TOKEN_ID)):
        if tokenizer.convert_tokens_to_ids(token)!=expected:
            raise ValueError(f'Native tokenizer ID mismatch for {token}')
    factory = conversation_factory or globals()['conversation_factory'](model_dir)
    originals = read_jsonl(prepared_file)
    if len(originals)!=expected_count:
        raise ValueError('Full test count mismatch')
    rows=[]; seen=set(); frame_index={}
    from .cache import frame_key
    for i,source in enumerate(tqdm(originals,desc='Prepare native prompts/quotas',unit='question')):
        if (source['eval_id']!=i or source['sample_id'] in seen or source.get('split','test')!='test'):
            raise ValueError('Prepared test must have unique sample IDs and original dense eval order')
        seen.add(source['sample_id'])
        if set(source['camera_paths'])!=set(CAMERA_KEYS):
            raise ValueError('Six camera paths required')
        key = frame_key(source['camera_paths'])
        frame_index.setdefault(key,len(frame_index))
        prompt = render_prompt(source['question'],factory)
        ids = tokenizer(prompt,add_special_tokens=True,truncation=False)['input_ids']
        positions = [j for j,token in enumerate(ids) if token==IMAGE_TOKEN_ID]
        if len(positions)!=VISUAL_TOKENS or ids[-1]==PAD_TOKEN_ID:
            raise ValueError('Native prompt image positions or suffix invalid')
        quota = answer_quota(tokenizer,source['answer'])
        if len(ids)+quota>16384:
            raise ValueError('Prompt plus quota exceeds native tokenizer context; no silent truncation')
        rows.append(dict(source,row_index=i,feature_key=key,feature_index=frame_index[key],
            input_ids=ids,image_positions=positions,original_length=len(ids),query_position=len(ids)-1,
            quota=quota,selection=random_selection(source['sample_id'],top_k=top_k)))
    atomic_jsonl(output,rows)
    result = dict(policy=policy,count=len(rows),frame_count=len(frame_index),sha256=digest(output),
                  frame_keys=list(frame_index),selection_sha256=identity([r['selection'] for r in rows]))
    atomic_json(receipt_path,result)
    return result
