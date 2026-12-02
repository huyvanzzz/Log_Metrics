"""Validated native answer-only SFT inputs, stored with one shared visual prefix."""
from pathlib import Path
import importlib.util
import json
import os
import shutil
import tempfile
import numpy as np
from internvl_benchmark.store import atomic_json, atomic_jsonl, digest, identity, read_json, read_jsonl
from internvl_benchmark.inputs import render_prompt, conversation_factory as native_factory
from internvl_benchmark.cache import frame_key
from internvl_benchmark.config import CAMERA_KEYS, IMAGE_TOKEN_ID, EOS_TOKEN_ID

COUNTS = {'train':341381, 'val':19785, 'test':16817}

def _fast(model_dir):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    cls=get_class_from_dynamic_module('tokenization_internlm2_fast.InternLM2TokenizerFast',
                                     str(model_dir),local_files_only=True)
    return cls.from_pretrained(str(model_dir),local_files_only=True)

def _encode(tokenizer, text, *, add_special_tokens=True, **kwargs):
    return tokenizer(text, add_special_tokens=add_special_tokens, truncation=False, **kwargs)

def _training_text(question, answer, factory):
    prompt = render_prompt(question, factory)
    conv = factory()
    content = ''.join(f'{c}:<image>\n' for c in CAMERA_KEYS)+question
    conv.append_message(conv.roles[0], content)
    conv.append_message(conv.roles[1], answer)
    full = conv.get_prompt()
    for _ in CAMERA_KEYS:
        full = full.replace('<image>', '<img>'+'<IMG_CONTEXT>'*256+'</img>', 1)
    if answer == '' and full == prompt:
        full = prompt + getattr(conv, 'sep', '<|im_end|>\n')
    if not full.startswith(prompt) or not full[len(prompt):].startswith(answer):
        raise ValueError('Native conversation does not preserve assistant prefix')
    return prompt, full

def prepare_inputs(prepared_files, model_dir, cache_receipt, output, *, tokenizer=None,
                   fast_tokenizer=None, conversation_factory=None, expected_counts=None):
    expected_counts = expected_counts or COUNTS
    output = Path(output)
    model_dir = Path(model_dir)
    policy = {'version':2, 'prepared':{k:digest(p) for k,p in prepared_files.items()},
              'counts':expected_counts, 'cache_index':identity(cache_receipt['index']),
              'tokenizer':{p.name:digest(p) for p in sorted(model_dir.iterdir())
                           if p.is_file() and (p.suffix in ('.json','.model','.py'))},
              'max_length':4096, 'labels':'answer+EOS', 'template':'internvl2_5'}
    if (output/'receipt.json').exists():
        receipt = read_json(output/'receipt.json')
        if receipt['policy'] != policy: raise ValueError('Inputs fingerprint mismatch; choose new output')
        load_inputs(output)
        return receipt
    if output.exists(): raise ValueError('Incomplete inputs exist; refusing overwrite')
    if set(prepared_files) != set(expected_counts): raise ValueError('Full split coverage required')
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True,
                                                  use_fast=False, local_files_only=True)
    fast_tokenizer = fast_tokenizer or _fast(model_dir)
    for token, value in (('<IMG_CONTEXT>',IMAGE_TOKEN_ID),('<|im_end|>',EOS_TOKEN_ID),('</s>',2)):
        if tokenizer.convert_tokens_to_ids(token) != value: raise ValueError('Native tokenizer special ID mismatch')
    factory = conversation_factory or native_factory(model_dir)
    # Stage everything until full-corpus parity, coverage and lengths pass.
    output.parent.mkdir(parents=True,exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name+'.',dir=output.parent))
    prefix = None
    split_cache = None
    split_checked = False
    offsets=[0]; rows=[]; split_ranges={}; seen=set(); seen_frames={}
    ids_stream=(staging/"ids.raw").open("wb")
    labels_stream=(staging/"labels.raw").open("wb")
    try:
        from tqdm.auto import tqdm
        for split, source_path in prepared_files.items():
            start=len(rows)
            with Path(source_path).open(encoding='utf8') as stream:
                for line in tqdm(stream,desc=f'Tokenize {split}',total=expected_counts[split]):
                    if not line.strip(): continue
                    source=json.loads(line)
                    if source['sample_id'] in seen or source.get('split',split)!=split:
                        raise ValueError('Duplicate sample ID or incorrect split')
                    seen.add(source['sample_id'])
                    if set(source['camera_paths']) != set(CAMERA_KEYS): raise ValueError('Six camera paths required')
                    key=frame_key(source['camera_paths'])
                    if key not in cache_receipt['index']: raise ValueError('Missing cached camera group')
                    if key in seen_frames and seen_frames[key]!=split: raise ValueError('Camera group overlaps splits')
                    seen_frames[key]=split
                    prompt, text=_training_text(source['question'],source['answer'],factory)
                    use_split=(split_cache is not None and prompt.startswith(split_cache[0])
                               and '<IMG_CONTEXT>' not in text[split_cache[1]:]
                               and '</img>' not in text[split_cache[1]:])
                    if use_split:
                        _,cut,p_ids,p_offsets=split_cache
                        s_ids=list(_encode(tokenizer,text[cut:],add_special_tokens=False)['input_ids'])
                        s_fast=_encode(fast_tokenizer,text[cut:],add_special_tokens=False,return_offsets_mapping=True)
                        s_prompt=list(_encode(tokenizer,prompt[cut:],add_special_tokens=False)['input_ids'])
                        ids=p_ids+s_ids
                        fast_ids=p_ids+list(s_fast['input_ids'])
                        token_offsets=p_offsets+[(a+cut,b+cut) for a,b in s_fast['offset_mapping']]
                        prompt_ids=p_ids+s_prompt
                    else:
                        ids=list(_encode(tokenizer,text)['input_ids'])
                        encoded=_encode(fast_tokenizer,text,return_offsets_mapping=True)
                        fast_ids=list(encoded['input_ids'])
                        token_offsets=list(encoded['offset_mapping'])
                        prompt_ids=list(_encode(tokenizer,prompt)['input_ids'])
                    if ids != fast_ids: raise ValueError(f'Native/fast ID parity failed: {source["sample_id"]}')
                    if ids[:len(prompt_ids)]!=prompt_ids: raise ValueError('Assistant token prefix equality failed')
                    if not split_checked and '</img>' in prompt:
                        split_checked=True
                        cut=prompt.rindex('</img>')+len('</img>')
                        p_str=prompt[:cut]
                        p_slow=list(_encode(tokenizer,p_str)['input_ids'])
                        p_fast=_encode(fast_tokenizer,p_str,return_offsets_mapping=True)
                        s_slow=list(_encode(tokenizer,text[cut:],add_special_tokens=False)['input_ids'])
                        s_fast=_encode(fast_tokenizer,text[cut:],add_special_tokens=False,return_offsets_mapping=True)
                        s_prompt=list(_encode(tokenizer,prompt[cut:],add_special_tokens=False)['input_ids'])
                        if (p_slow==list(p_fast['input_ids']) and p_slow+s_slow==ids
                                and p_slow+list(s_fast['input_ids'])==fast_ids and p_slow+s_prompt==prompt_ids
                                and [(a+cut,b+cut) for a,b in s_fast['offset_mapping']]==token_offsets[len(p_slow):]):
                            split_cache=(p_str,cut,p_slow,list(p_fast['offset_mapping']))
                    if len(ids)>4096: raise ValueError(f'4096 context exceeded: {source["sample_id"]}; no truncation')
                    positions=[i for i,x in enumerate(ids) if x==IMAGE_TOKEN_ID]
                    if len(positions)!=1536: raise ValueError('Expected 1536 image tokens')
                    begin=len(prompt); end=begin+len(source['answer']); labels=[-100]*len(ids)
                    if len(token_offsets)!=len(ids): raise ValueError('Invalid offsets')
                    for i,(a,b) in enumerate(token_offsets):
                        if a<begin<b or a<end<b: raise ValueError('Token crosses answer boundary; refusing guess')
                        if begin<=a<b<=end: labels[i]=ids[i]
                    eos=[i for i,(a,b) in enumerate(token_offsets) if ids[i]==EOS_TOKEN_ID and a==end and b==end+len('<|im_end|>')]
                    if len(eos)!=1: raise ValueError('Missing exact native answer EOS boundary')
                    labels[eos[0]]=EOS_TOKEN_ID
                    if source['answer']!='' and not any(x!=-100 for x in labels[:eos[0]]): raise ValueError('Empty supervised answer')
                    if prefix is None: prefix=ids[:positions[-1]+1]
                    n=len(prefix)
                    if ids[:n]!=prefix: raise ValueError('Visual prefix is not shared across corpus')
                    if any(x!=-100 for x in labels[:n]): raise ValueError('Shared prefix contains supervised tokens')
                    np.asarray(ids[n:],dtype=np.int32).tofile(ids_stream)
                    np.asarray(labels[n:],dtype=np.int32).tofile(labels_stream)
                    offsets.append(offsets[-1]+len(ids)-n)
                    rows.append(dict(source,feature_index=cache_receipt['index'][key],prompt_length=len(prompt_ids)))
            count=len(rows)-start
            if count!=expected_counts[split]: raise ValueError(f'Full {split} count mismatch')
            split_ranges[split]=[start,len(rows)]
        ids_stream.close(); labels_stream.close()
        if prefix is None: raise ValueError('Empty corpus')
        for name in ('ids','labels'):
            target=np.lib.format.open_memmap(staging/(name+'.npy'),mode='w+',dtype=np.int32,shape=(offsets[-1],))
            source=np.memmap(staging/(name+'.raw'),mode='r',dtype=np.int32)
            for start in range(0,len(source),1024*1024): target[start:start+1024*1024]=source[start:start+1024*1024]
            target.flush(); del source,target
            (staging/(name+'.raw')).unlink()
        np.save(staging/'prefix.npy',np.asarray(prefix,dtype=np.int32),allow_pickle=False)
        np.save(staging/'offsets.npy',np.asarray(offsets,dtype=np.int64),allow_pickle=False)
        row_offsets=[]
        with (staging/'rows.jsonl').open('wb') as stream:
            for row in rows:
                row_offsets.append(stream.tell())
                stream.write((json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode('utf8'))
            stream.flush();os.fsync(stream.fileno())
        np.save(staging/'row_offsets.npy',np.asarray(row_offsets,dtype=np.int64),allow_pickle=False)
        files={p.name:digest(p) for p in staging.iterdir()}
        receipt={'complete':True,'policy':policy,'counts':dict(expected_counts),'splits':split_ranges,
                 'files':files,'fingerprint':identity({'policy':policy,'files':files}),
                 'path':str(output.resolve()),'receipt_path':str((output/'receipt.json').resolve())}
        atomic_json(staging/'receipt.json',receipt)
        os.replace(staging,output)
        return receipt
    finally:
        ids_stream.close(); labels_stream.close()
        if staging.exists(): shutil.rmtree(staging)

class InputSplit:
    def __init__(self,parent,start,end): self.parent=parent; self.start=start; self.end=end
    def __len__(self): return self.end-self.start
    def __getitem__(self,index):
        if index<0: index+=len(self)
        if not 0<=index<len(self): raise IndexError(index)
        p=self.parent; index+=self.start
        a,b=p.offsets[index:index+2]
        ids=np.concatenate((p.prefix,p.ids[a:b]))
        labels=np.concatenate((np.full(len(p.prefix),-100,dtype=np.int32),p.labels[a:b]))
        row=p.rows[index]
        return dict(row,input_ids=ids,labels=labels,image_positions=np.flatnonzero(ids==IMAGE_TOKEN_ID),
                    inference_input_ids=ids[:row['prompt_length']])

class LazyRows:
    def __init__(self,path):
        self.path=Path(path)
        self.offsets=np.load(self.path.with_name('row_offsets.npy'),mmap_mode='r',allow_pickle=False)
    def __getitem__(self,index):
        with self.path.open('rb') as stream:
            stream.seek(int(self.offsets[index]));return json.loads(stream.readline())

class PreparedInputs:
    def __init__(self,directory,*,validated=None):
        self.directory=Path(directory); self.receipt=read_json(self.directory/'receipt.json')
        if not self.receipt.get('complete'): raise ValueError('Incomplete inputs')
        if self.receipt['fingerprint']!=identity({'policy':self.receipt['policy'],'files':self.receipt['files']}):
            raise ValueError('Inputs fingerprint mismatch')
        names=[*self.receipt['files'],'receipt.json']
        signatures={name:self._signature(self.directory/name) for name in names}
        if validated is not None:
            if signatures!=validated['signatures'] or self.receipt['fingerprint']!=validated['fingerprint']:
                raise ValueError('Inputs changed after validation')
        else:
            for name,h in self.receipt['files'].items():
                if digest(self.directory/name)!=h: raise ValueError('Inputs checksum mismatch')
            if signatures!={name:self._signature(self.directory/name) for name in names}:
                raise ValueError('Inputs changed during validation')
        self.validated={'signatures':signatures,'fingerprint':self.receipt['fingerprint']}
        self.rows=LazyRows(self.directory/'rows.jsonl')
        for name in ('prefix','ids','labels','offsets'):
            setattr(self,name,np.load(self.directory/(name+'.npy'),mmap_mode='r',allow_pickle=False))
        if (len(self.offsets)!=len(self.rows.offsets)+1 or self.offsets[0]!=0
                or self.offsets[-1]!=len(self.ids) or len(self.ids)!=len(self.labels)
                or (np.diff(self.offsets)<0).any()):
            raise ValueError('Invalid compact input arrays')
    @staticmethod
    def _signature(path):
        stat=path.stat();return (stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns)
    def __getstate__(self): return {'directory':self.directory,'validated':self.validated}
    def __setstate__(self,state): self.__init__(state['directory'],validated=state['validated'])
    def split(self,name): return InputSplit(self,*self.receipt['splits'][name])

def load_inputs(directory): return PreparedInputs(directory)
