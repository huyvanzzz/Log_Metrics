"""Small real-file workflow: committed cache → loss updates → best → metrics/ZIP."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=torch.nn.Embedding(12,4).requires_grad_(False)
        self.output=torch.nn.Linear(4,12,bias=False).requires_grad_(False)
        self.adapter=torch.nn.Linear(4,4,bias=False)
    def get_input_embeddings(self):return self.emb
    def get_base_model(self):return self
    def model(self,inputs_embeds,**kwargs):
        return SimpleNamespace(last_hidden_state=inputs_embeds+self.adapter(inputs_embeds))
    def save_pretrained(self,path,**kwargs):
        Path(path).mkdir(parents=True,exist_ok=True)
        torch.save(self.adapter.state_dict(),Path(path)/'adapter.pt')


def test_cache_to_training_best_scoring_and_zip(tmp_path):
    from internvl_lora.cache import initialize_cache,commit_batch,finalize_cache
    from internvl_lora.worker import execute_training
    from internvl_lora.data import make_loader
    from internvl_lora.evaluation import score_test
    from internvl_lora.workflow import zip_training_results
    from internvl_benchmark.store import atomic_json,identity
    cameras=('Front','Front-Left','Front-Right','Back','Back-Left','Back-Right')
    frames=[{c:f'{i}/{c}.jpg' for c in cameras} for i in range(2)]
    cache=initialize_cache(tmp_path/'cache',frames,{},geometry=(6,1,4))
    commit_batch(cache,0,[0],np.ones((1,6,1,4),dtype=np.float16))
    commit_batch(cache,1,[1],np.ones((1,6,1,4),dtype=np.float16)*2)
    receipt=finalize_cache(cache)
    class Inputs:
        def split(self,name):
            return [dict(sample_id=f'{name}-{i}',eval_id=i,feature_index=i,
                         input_ids=np.array([1]+[5]*6+[6,7,8]),
                         labels=np.array([-100]*8+[7,8]),image_positions=np.arange(1,7)) for i in range(2)]
    output=tmp_path/'out';drive=tmp_path/'drive'
    config=dict(output=str(output),drive=str(drive),fingerprint='fixture',cache_receipt=receipt,
        profile=dict(microbatch=1,gradient_accumulation_steps=64),
        artifacts=dict(inputs_receipt=dict(counts=dict(train=2,val=2,test=2))))
    model=Model();frozen=model.emb.weight.clone()
    state=execute_training(config,model,Inputs(),
        loader_fn=lambda *a,**k:make_loader(*a,**k,workers=0))
    assert state['stage']=='complete' and state['step']==2
    torch.testing.assert_close(model.emb.weight,frozen,rtol=0,atol=0)
    assert (drive/'best'/'best.json').is_file()
    # Scoring consumes committed predictions and is independent of GPU/model/cache payload.
    test=output/'test';(test/'batches').mkdir(parents=True)
    atomic_json(test/'run.json',dict(fingerprint='generated',count=2))
    batch=dict(start=0,fingerprint='generated',predictions=[dict(sample_id=f'test-{i}',eval_id=i,
        reference='a red car is ahead',prediction='a red car is ahead',generated_ids=[7,8]) for i in range(2)])
    atomic_json(test/'batches'/'000000.json',dict(batch,sha256=identity(batch)))
    path=output/'run.json';atomic_json(path,config)
    result=score_test(path)
    assert set(result['metrics'])=={'BLEU-1','BLEU-2','BLEU-3','BLEU-4','METEOR','ROUGE-L','CIDEr'}
    archive=zip_training_results(path)
    import zipfile
    with zipfile.ZipFile(archive) as z:
        assert 'test/metrics.json' in z.namelist()
        assert any(n.startswith('best_adapter/') for n in z.namelist())
        assert any(n.startswith('attempts/') for n in z.namelist())
        assert not any('projected.npy' in n for n in z.namelist())
