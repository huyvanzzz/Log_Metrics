"""Optional full-test quality evaluation: natural EOS, without timing quotas."""
import os
from pathlib import Path
import time

import torch
from filelock import FileLock
from tqdm.auto import tqdm
from internvl_benchmark.store import atomic_json,atomic_jsonl,digest,identity,read_json


def generation_rows(sources):
    rows=[]
    for source in sources:
        ids=list(map(int,source['inference_input_ids']))
        image=[int(i) for i in source['image_positions']]
        if any(i>=len(ids) for i in image):raise ValueError('Image position lies outside inference prompt')
        rows.append(dict(sample_id=source['sample_id'],eval_id=int(source['eval_id']),
                         input_ids=ids,image_positions=image,feature_index=int(source['feature_index'])))
    return rows


@torch.inference_mode()
def generate_natural(model,tokenizer,rows,projected):
    from internvl_benchmark.adapter import fuse_and_compact
    fused=fuse_and_compact(model,rows,projected,topk=False)
    width=fused['input_ids'].shape[1]
    outputs=model.generate(**fused,do_sample=False,num_beams=1,max_new_tokens=512,
        eos_token_id=92542,pad_token_id=2,use_cache=True,repetition_penalty=1.,no_repeat_ngram_size=0)
    result=[]
    for ids in outputs[:,width:].cpu().tolist():
        if 92542 in ids:ids=ids[:ids.index(92542)+1]
        result.append(dict(prediction=tokenizer.decode(ids,skip_special_tokens=True),generated_ids=ids))
    return result


def best_adapter(config):
    root=Path(config['drive'])/'best';pointer=read_json(root/'best.json')
    path=(root/pointer['path']).resolve()
    if path.parent!=root.resolve() or pointer['fingerprint']!=config['fingerprint']:
        raise ValueError('Best adapter identity mismatch')
    manifest=read_json(path/'complete.json')
    if manifest['fingerprint']!=config['fingerprint']:raise ValueError('Best adapter manifest identity mismatch')
    for name,checksum in manifest['files'].items():
        file=(path/name).resolve()
        if not file.is_relative_to(path) or digest(file)!=checksum:raise ValueError('Best adapter checksum mismatch')
    return path,manifest


def committed_predictions(config):
    root=Path(config['output'])/'test'
    test=read_json(root/'run.json'); predictions=[]
    for file in sorted((root/'batches').glob('*.json')):
        batch=read_json(file);checksum=batch.pop('sha256')
        if identity(batch)!=checksum or batch['fingerprint']!=test['fingerprint']:
            raise ValueError(f'Test batch checksum/identity mismatch: {file}')
        rows=batch['predictions'];start=batch['start']
        if start!=len(predictions) or file.stem!=f'{start:06d}':raise ValueError('Test batch coverage/order mismatch')
        if [r['eval_id'] for r in rows]!=list(range(start,start+len(rows))):raise ValueError('Test eval IDs changed')
        if any(r['sample_id']!=f"test-{r['eval_id']}" for r in rows):raise ValueError('Test sample IDs changed')
        predictions.extend(rows)
    if len({p['sample_id'] for p in predictions})!=len(predictions):raise ValueError('Duplicate test predictions')
    return test,predictions


def score_test(config_path):
    """CPU-only rescoring of complete committed predictions."""
    config=read_json(config_path);test,rows=committed_predictions(config)
    if len(rows)!=test['count']:raise ValueError('Full-test predictions are incomplete')
    from internvl_benchmark.scoring import score_rows
    result=score_rows(rows,expected_count=test['count'])
    result.update(predictions_fingerprint=test['fingerprint'])
    root=Path(config['output'])/'test'
    atomic_jsonl(root/'predictions.jsonl',rows);atomic_json(root/'metrics.json',result)
    return result


def evaluate_best(config_path,*,batch_size=None):
    from .workflow import notebook_compute
    config=read_json(config_path)
    with notebook_compute(config['output'],'test'):
        return _evaluate_best(config_path,batch_size=batch_size)


def _evaluate_best(config_path,*,batch_size=None):
    from .runtime import default_eval_batch_size
    config=read_json(config_path);root=Path(config['output'])/'test';root.mkdir(exist_ok=True,parents=True)
    size=batch_size if batch_size is not None else (config.get('eval_batch_size') or default_eval_batch_size(config['profile']['microbatch']))
    if type(size) is not int or size<1:raise ValueError('Test batch_size must be a positive integer')
    adapter_path,manifest=best_adapter(config)
    policy=dict(model=config['measurement']['model'],adapter_files=manifest['files'],
        inputs=config['measurement']['inputs'],cache=config['measurement']['cache'],
        generation='greedy_natural_EOS_512',batch_size=size,
        sources={name:digest(Path(__file__).parent/name) for name in ('evaluation.py','model.py')})
    count=config['artifacts']['inputs_receipt']['counts']['test']
    test=dict(fingerprint=identity(policy),policy=policy,count=count)
    test_path=root/'run.json'
    with FileLock(str(root/'evaluation.lock'),timeout=0):
        if test_path.exists() and read_json(test_path)!=test:raise ValueError('Existing test configuration differs')
        atomic_json(test_path,test)
        _,predictions=committed_predictions(config)
        if len(predictions)==count:return score_test(config_path)
        from .inputs import load_inputs
        from .cache import open_cache
        from .model import load_native_language
        from internvl_benchmark.adapter import build_adapter
        from peft import PeftModel
        from transformers import AutoTokenizer
        dataset=load_inputs(config['artifacts']['inputs_dir']).split('test')
        reader=open_cache(config['cache_receipt'])
        native=load_native_language(config['artifacts']['model_dir'],'cuda:0',expected_geometry=dict(
            hidden_size=2048,num_hidden_layers=24,num_attention_heads=16,num_key_value_heads=8,vocab_size=92553))
        peft=PeftModel.from_pretrained(native,str(adapter_path),is_trainable=False)
        model=build_adapter(peft.get_base_model()).eval()
        tokenizer=AutoTokenizer.from_pretrained(config['artifacts']['model_dir'],trust_remote_code=True,use_fast=False,local_files_only=True)
        start=len(predictions)
        (root/'batches').mkdir(exist_ok=True)
        with tqdm(total=count,initial=start,desc='Best LoRA full test',unit='question') as progress:
            for start in range(start,count,size):
                sources=[dataset[i] for i in range(start,min(start+size,count))]
                rows=generation_rows(sources);projected=[reader[r['feature_index']] for r in rows]
                generated=generate_natural(model,tokenizer,rows,projected)
                batch_rows=[dict(sample_id=s['sample_id'],eval_id=int(s['eval_id']),reference=s['answer'],**result)
                            for s,result in zip(sources,generated)]
                batch=dict(start=start,fingerprint=test['fingerprint'],predictions=batch_rows)
                atomic_json(root/'batches'/f'{start:06d}.json',dict(batch,sha256=identity(batch)))
                progress.update(len(sources))
        # No GPU work runs concurrently with scoring.
        del model,peft,native
        import gc
        gc.collect();torch.cuda.empty_cache()
        return score_test(config_path)
