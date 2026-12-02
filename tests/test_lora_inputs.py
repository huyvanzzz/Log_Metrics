import json
import re
import pytest
from internvl_lora.inputs import prepare_inputs, load_inputs
from internvl_benchmark.cache import frame_key
from internvl_benchmark.config import CAMERA_KEYS

class Conversation:
    roles=('user','assistant')
    def __init__(self): self.messages=[]
    def append_message(self,role,value): self.messages.append(value)
    def get_prompt(self):
        return 'system\n'+self.messages[0]+'\nassistant\n'+('' if self.messages[1] is None else self.messages[1]+'<|im_end|>\n')

class Tokenizer:
    def convert_tokens_to_ids(self,t): return {'<IMG_CONTEXT>':92546,'<|im_end|>':92542,'</s>':2}[t]
    def __call__(self,text,**kw):
        matches=list(re.finditer(r'<IMG_CONTEXT>|<\|im_end\|>|.',text,re.S))
        ids=[1]+[{'<IMG_CONTEXT>':92546,'<|im_end|>':92542}.get(m[0],100+ord(m[0][0])) for m in matches]
        out={'input_ids':ids}
        if kw.get('return_offsets_mapping'): out['offset_mapping']=[(0,0)]+[(m.start(),m.end()) for m in matches]
        return out

def fixture(tmp_path):
    files={};index={}
    for split in ('train','val','test'):
        row=dict(sample_id=split,split=split,question='what?',answer='red',camera_paths={c:f'{split}/{c}.jpg' for c in CAMERA_KEYS})
        index[frame_key(row['camera_paths'])]=len(index)
        files[split]=tmp_path/(split+'.jsonl');files[split].write_text(json.dumps(row)+'\n',encoding='utf8')
    model=tmp_path/'model';model.mkdir()
    return dict(prepared_files=files,model_dir=model,cache_receipt={'index':index},output=tmp_path/'inputs',tokenizer=Tokenizer(),fast_tokenizer=Tokenizer(),conversation_factory=Conversation,expected_counts={s:1 for s in files})

def test_compact_masks_preservation_and_reuse(tmp_path):
    args=fixture(tmp_path);receipt=prepare_inputs(**args)
    prepared=load_inputs(args['output']);row=prepared.split('train')[0]
    assert len(row['image_positions'])==1536
    assert row['answer']=='red' and row['sample_id']=='train'
    assert row['labels'][row['labels']!=-100].tolist()==[214,201,200,92542]
    assert (row['labels'][row['image_positions']]==-100).all()
    assert len(row['inference_input_ids'])==row['prompt_length']
    assert (row['labels'][:row['prompt_length']]==-100).all()
    assert len(prepared.ids)<500 and len(prepared.prefix)>1536
    class Forbidden:
        def __call__(self,*a,**kw): raise AssertionError('Retokenized')
    args['tokenizer']=Forbidden();assert prepare_inputs(**args)==receipt
    del row,prepared
    import gc
    gc.collect()
    with (args['output']/'labels.npy').open('r+b') as stream: stream.seek(-1,2);stream.write(b'x')
    with pytest.raises(ValueError,match='checksum'):load_inputs(args['output'])

def test_parity_failure_publishes_nothing(tmp_path):
    args=fixture(tmp_path)
    class Wrong(Tokenizer):
        def __call__(self,*a,**kw):
            out=super().__call__(*a,**kw);out['input_ids'][-1]+=1;return out
    args['fast_tokenizer']=Wrong()
    with pytest.raises(ValueError,match='parity'):prepare_inputs(**args)
    assert not args['output'].exists()

def test_context_guard_does_not_truncate(tmp_path):
    args=fixture(tmp_path);p=args['prepared_files']['train'];row=json.loads(p.read_text());row['question']='a'*5000;p.write_text(json.dumps(row))
    with pytest.raises(ValueError,match='4096'): prepare_inputs(**args)
    assert not args['output'].exists()

def test_worker_reopen_reuses_validated_stat_receipt(tmp_path,monkeypatch):
    import pickle
    args=fixture(tmp_path);prepare_inputs(**args)
    prepared=load_inputs(args['output']);payload=pickle.dumps(prepared)
    def forbidden(*a,**kw):raise AssertionError('Worker rehashed complete inputs')
    monkeypatch.setattr('internvl_lora.inputs.digest',forbidden)
    reopened=pickle.loads(payload)
    assert reopened.split('test')[0]['sample_id']=='test'
    path=args['output']/'rows.jsonl'
    with path.open('ab') as stream:stream.write(b' ')
    with pytest.raises(ValueError,match='changed'):pickle.loads(payload)

def test_pinned_native_tokenizer_fast_smoke(tmp_path):
    """Real pinned remote tokenizer, cached small assets; network errors fail visibly."""
    import os
    from pathlib import Path
    import requests
    from transformers import AutoTokenizer
    from internvl_lora.inputs import _fast
    revision='573169ee54df216786bb9a189e9a32a060a008cf'
    model=Path(os.environ.get('LOCALAPPDATA',str(tmp_path)))/'internvl-lora-tests'/revision
    model.mkdir(parents=True,exist_ok=True)
    names=('tokenizer.model','tokenizer_config.json','special_tokens_map.json','added_tokens.json',
           'tokenization_internlm2.py','tokenization_internlm2_fast.py')
    for name in names:
        target=model/name
        if not target.exists():
            response=requests.get(f'https://huggingface.co/OpenGVLab/InternVL2_5-2B/resolve/{revision}/{name}',timeout=60)
            response.raise_for_status()
            assert len(response.content)<2*1024*1024
            target.write_bytes(response.content)
    slow=AutoTokenizer.from_pretrained(str(model),trust_remote_code=True,use_fast=False,local_files_only=True)
    fast=_fast(model)
    assert type(fast).__name__=='InternLM2TokenizerFast' and fast.is_fast
    text='<|im_start|>assistant\nThe car is red.<|im_end|>\n'
    a=slow(text,add_special_tokens=True,truncation=False)['input_ids']
    b=fast(text,add_special_tokens=True,truncation=False,return_offsets_mapping=True)
    assert a==b['input_ids']
    assert len(a)==len(b['offset_mapping'])

def test_prefix_split_matches_full_encoding_bitwise_and_avoids_rescanning_images(tmp_path):
    class SplitTokenizer:
        def __init__(self): self.full_calls=0
        def convert_tokens_to_ids(self,t): return {'<IMG_CONTEXT>':92546,'<|im_end|>':92542,'</s>':2}[t]
        def __call__(self,text,add_special_tokens=True,**kw):
            if '<IMG_CONTEXT>' in text: self.full_calls+=1
            matches=list(re.finditer(r'<IMG_CONTEXT>|<\|im_end\|>|.',text,re.S))
            ids=([1] if add_special_tokens else [])+[{'<IMG_CONTEXT>':92546,'<|im_end|>':92542}.get(m[0],100+ord(m[0][0])) for m in matches]
            out={'input_ids':ids}
            if kw.get('return_offsets_mapping'):
                out['offset_mapping']=([(0,0)] if add_special_tokens else [])+[(m.start(),m.end()) for m in matches]
            return out
    files={};index={}
    for s_idx,split in enumerate(('train','val','test')):
        rows=[]
        for q_idx in range(3):
            row=dict(sample_id=f'{split}-{q_idx}',split=split,question=f'question {q_idx}?',answer=f'ans {q_idx}',
                     camera_paths={c:f'{split}/{c}.jpg' for c in CAMERA_KEYS})
            rows.append(row)
        index[frame_key(rows[0]['camera_paths'])]=s_idx
        files[split]=tmp_path/(split+'.jsonl')
        files[split].write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    model=tmp_path/'model';model.mkdir()
    slow_split=SplitTokenizer();fast_split=SplitTokenizer()
    r_split=prepare_inputs(files,model,{'index':index},tmp_path/'out_split',
        tokenizer=slow_split,fast_tokenizer=fast_split,conversation_factory=Conversation,
        expected_counts={s:3 for s in files})
    # Sample 0 runs full + prefix probe (3 slow calls, 2 fast calls); remaining 8 samples never touch <IMG_CONTEXT>.
    assert slow_split.full_calls==3 and fast_split.full_calls==2
    # Compare bitwise against Tokenizer() which ignores add_special_tokens=False (forcing full-string path).
    r_full=prepare_inputs(files,model,{'index':index},tmp_path/'out_full',
        tokenizer=Tokenizer(),fast_tokenizer=Tokenizer(),conversation_factory=Conversation,
        expected_counts={s:3 for s in files})
    assert r_split['files']==r_full['files']
    assert r_split['fingerprint']==r_full['fingerprint']

def test_empty_answer_supervises_chat_eos_without_dropping_sample(tmp_path):
    class NativeEmptyConv(Conversation):
        sep='<|im_end|>\n'
        def get_prompt(self):
            return 'system\n'+self.messages[0]+'\nassistant\n'+((self.messages[1]+self.sep) if self.messages[1] else '')
    args=fixture(tmp_path)
    args['conversation_factory']=NativeEmptyConv
    val_path=args['prepared_files']['val']
    row=json.loads(val_path.read_text(encoding='utf8'))
    row['answer']=''
    val_path.write_text(json.dumps(row)+'\n',encoding='utf8')
    prepare_inputs(**args)
    prepared=load_inputs(args['output'])
    val_row=prepared.split('val')[0]
    assert val_row['answer']==''
    assert val_row['labels'][val_row['labels']!=-100].tolist()==[92542]
    assert (val_row['labels'][:val_row['prompt_length']]==-100).all()
