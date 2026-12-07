"""Tiny real native decoder: cache -> fusion -> generate -> commit -> report -> ZIP."""
import json
import zipfile

import numpy as np
import torch

from test_internvl_adapter import native


def test_real_native_decoder_pipeline_without_vision_or_projector(native,tmp_path):
    from internvl_benchmark.adapter import build_adapter,generate_batch
    from internvl_benchmark.cache import _build_frames,open_cache
    from internvl_benchmark.inputs import random_selection
    from internvl_benchmark.worker import execute_config
    from internvl_benchmark.store import atomic_json,atomic_jsonl
    from internvl_benchmark.report import report_run,zip_results
    cls=type(native);cfg_cls=type(native.config)
    model=build_adapter(cls(cfg_cls(vocab_size=92553,hidden_size=16,intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=4096)).eval())
    frames=[[f'data/frame{i}/cam{j}.jpg' for j in range(6)] for i in range(2)]
    receipt=_build_frames(tmp_path/'cache',frames,{'fixture':True},
        lambda paths:np.ones((6,256,16),np.float16),geometry=(6,256,16))
    reader=open_cache(receipt)
    rows=[dict(row_index=i,eval_id=i,sample_id=f'test-{i}',feature_index=i%2,answer='red',
        input_ids=[1]+[92546]*1536+[8],image_positions=list(range(1,1537)),
        selection=random_selection(f'test-{i}'),quota=2+i) for i in range(3)]
    inputs=tmp_path/'inputs.jsonl';atomic_jsonl(inputs,rows)
    config=dict(output=str(tmp_path),fingerprint='tiny-native',count=3,batch_size=16,
        schema_version=2,top_k=64,configs=['base','top_k'],artifacts={'inputs_file':str(inputs)})
    run=atomic_json(tmp_path/'run.json',config)
    class Tokenizer:
        def decode(self,ids,**kwargs):return ' '.join(str(i) for i in ids if i!=92542)
    old_threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        for name in config['configs']:
            for rank in range(2):
                def generate(batch):
                    projected=np.stack([reader[r['feature_index']] for r in batch])
                    return generate_batch(model,Tokenizer(),batch,projected,topk=name=='top_k')
                execute_config(config,rank,name,rows,generate,lambda:None)
        summary=report_run(run,score_fn=lambda rows,expected_count:
            dict(metrics={'fixture_count':expected_count},diagnostics={'count':len(rows)}))
        assert summary['configs']['base']['useful_quota_tokens']==9
        for name in config['configs']:
            predictions=[json.loads(line) for line in (tmp_path/'predictions'/f'{name}.jsonl').read_text().splitlines()]
            assert [len(p['generated_ids']) for p in predictions]==[2,3,4]
            assert all(p['generated_ids'][-1]==92542 for p in predictions)
        with zipfile.ZipFile(zip_results(run)) as archive:
            assert archive.testzip() is None
            assert 'predictions/top_k.jsonl' in archive.namelist()
    finally:
        torch.set_num_threads(old_threads)
