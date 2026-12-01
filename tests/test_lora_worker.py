from pathlib import Path
import torch
from internvl_benchmark.store import atomic_json


class Tiny(torch.nn.Sequential):
    def __init__(self):super().__init__(torch.nn.Linear(1,4),torch.nn.Dropout(.2),torch.nn.Linear(4,1))
    def save_pretrained(self,path,**kwargs):
        Path(path).mkdir(parents=True,exist_ok=True)
        torch.save(self.state_dict(),Path(path)/'adapter.pt')


class Inputs:
    def split(self,name):return torch.arange(65 if name=='train' else 3,dtype=torch.float32).div(100)[:,None]


def loader(dataset,receipt,batch_size,*,epoch=0,start=0,shuffle=True,**kwargs):
    generator=torch.Generator().manual_seed(42+epoch)
    order=torch.randperm(len(dataset),generator=generator).tolist() if shuffle else list(range(len(dataset)))
    return [dict(x=dataset[order[i:i+batch_size]],sample_ids=order[i:i+batch_size])
            for i in range(start,len(dataset),batch_size)]


def loss(model,batch):return model(batch['x']).square().mean(),len(batch['x'])


def test_optimizer_boundary_resume_equals_continuous(tmp_path):
    from internvl_lora.worker import execute_training
    def config(name):
        return dict(output=str(tmp_path/name),drive=str(tmp_path/(name+'-drive')),fingerprint='same',
            profile=dict(microbatch=32,gradient_accumulation_steps=2,backend='flash_attention_2'),cache_receipt={},
            artifacts=dict(inputs_receipt=dict(counts=dict(train=65))))
    torch.manual_seed(123); a=Tiny(); initial={k:v.clone() for k,v in a.state_dict().items()}
    torch.manual_seed(99)
    full=execute_training(config('full'),a,Inputs(),loader_fn=loader,loss_fn=loss)
    expected={k:v.clone() for k,v in a.state_dict().items()}
    b=Tiny(); b.load_state_dict(initial); torch.manual_seed(99)
    c=config('resume')
    def stop_after_step(state):
        if state.get('step')==1:atomic_json(Path(c['output'])/'stop.json',{'action':'stop'})
    stopped=execute_training(c,b,Inputs(),loader_fn=loader,loss_fn=loss,on_progress=stop_after_step)
    assert stopped['stage']=='stopped'
    (Path(c['output'])/'stop.json').unlink()
    # Simulate a different process and RNG state; checkpoint must restore both.
    b=Tiny(); torch.manual_seed(999)
    cold=dict(c,output=str(tmp_path/'new-colab-local'),profile=dict(c['profile'],backend='sdpa'))
    resumed=execute_training(cold,b,Inputs(),loader_fn=loader,loss_fn=loss,
        adapter_loader=lambda m,p:m.load_state_dict(torch.load(p/'adapter.pt',weights_only=True)))
    assert full['step']==resumed['step']==4
    for name,value in b.state_dict().items():torch.testing.assert_close(value,expected[name],rtol=0,atol=0)
    attempts=list((Path(c['drive'])/'attempts').iterdir())
    assert len(attempts)==2
    assert all((p/'environment.json').is_file() for p in attempts)
    import json
    assert {json.loads((p/'environment.json').read_text())['backend'] for p in attempts}=={'flash_attention_2','sdpa'}
    steps=[]
    for file in (Path(c['drive'])/'attempts').rglob('training.jsonl'):
        steps.extend(json.loads(line)['step'] for line in file.read_text().splitlines())
    assert sorted(steps)==[1,2,3,4]
