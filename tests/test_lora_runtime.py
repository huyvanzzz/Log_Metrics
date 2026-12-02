import json
from pathlib import Path
import pytest


def fixture_artifacts(tmp_path):
    path=tmp_path/'inputs'; path.mkdir()
    receipt=dict(fingerprint='inputs',counts=dict(train=5,val=2,test=3))
    (path/'receipt.json').write_text(json.dumps(receipt))
    return dict(model_dir=str(tmp_path/'model'),model_identity={'weights':'frozen'},
                inputs_dir=str(path),inputs_receipt=receipt)


def test_profile_requires_explicit_approval_and_fixed_effective_batch():
    from internvl_lora.runtime import approved_profile
    report=dict(backend='sdpa',selected=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=True,passed=True))
    with pytest.raises(ValueError,match='approve'):
        approved_profile(report,False)
    profile=approved_profile(report,True)
    assert profile['microbatch']*profile['gradient_accumulation_steps']==64
    report['selected']['gradient_accumulation_steps']=4
    with pytest.raises(ValueError,match='64'):
        approved_profile(report,True)


def test_resume_rejects_batch_change_before_overwriting(tmp_path):
    from internvl_lora.runtime import prepare_run
    artifacts=fixture_artifacts(tmp_path)
    cache=dict(manifest={'payload_sha256':'cache'},path='/local/cache')
    profile=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=True,backend='sdpa')
    config=prepare_run(tmp_path/'out',tmp_path/'drive',artifacts,cache,profile)
    before=Path(config).read_bytes()
    changed=dict(profile,microbatch=16,gradient_accumulation_steps=4)
    with pytest.raises(ValueError,match='identity'):
        prepare_run(tmp_path/'out',tmp_path/'drive',artifacts,cache,changed)
    assert Path(config).read_bytes()==before
    assert prepare_run(tmp_path/'out',tmp_path/'drive',artifacts,cache,profile)==config


def test_resume_new_local_session_checks_drive_identity(tmp_path):
    from internvl_lora.runtime import prepare_run
    a=fixture_artifacts(tmp_path); c=dict(manifest={},path='/cache')
    p=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=False,backend='sdpa')
    prepare_run(tmp_path/'one',tmp_path/'drive',a,c,p)
    with pytest.raises(ValueError,match='identity'):
        prepare_run(tmp_path/'two',tmp_path/'drive',a,c,dict(p,microbatch=4,gradient_accumulation_steps=16))


def test_pull_guard_detects_lora_process(tmp_path,monkeypatch):
    import importlib.util,sys,types
    spec=importlib.util.spec_from_file_location('setup_lora','scripts/kaggle_source_setup.py')
    helper=importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    module=types.ModuleType('internvl_lora.runtime')
    class Live:
        def poll(self):return None
    module._PROCESSES={1:Live()}
    monkeypatch.setitem(sys.modules,module.__name__,module)
    with pytest.raises(RuntimeError,match='worker'):
        helper.ensure_no_workers([tmp_path])


def test_worker_rejects_edited_operational_profile(tmp_path):
    from internvl_lora.runtime import prepare_run,validate_run
    from internvl_benchmark.store import read_json
    a=fixture_artifacts(tmp_path)
    c=dict(manifest={},path='/cache')
    p=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=False,backend='sdpa')
    path=prepare_run(tmp_path/'out',tmp_path/'drive',a,c,p)
    config=read_json(path);config['profile']=dict(p,microbatch=16,gradient_accumulation_steps=4)
    with pytest.raises(ValueError,match='profile'):
        validate_run(config)


@pytest.mark.parametrize('first,second',[('flash_attention_2','sdpa'),('sdpa','flash_attention_2')])
def test_cold_resume_backend_change_keeps_checkpoint_identity(tmp_path,first,second):
    import torch
    from internvl_lora.runtime import prepare_run,validate_run
    from internvl_lora.checkpoint import save_checkpoint,latest_checkpoint,restore_checkpoint
    from internvl_benchmark.store import read_json
    from test_lora_checkpoint import Adapter
    a=fixture_artifacts(tmp_path);cache=dict(manifest={},path='/cache')
    profile=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=True,backend=first)
    initial=read_json(prepare_run(tmp_path/'one',tmp_path/'drive',a,cache,profile))
    model=Adapter(2,1);opt=torch.optim.AdamW(model.parameters());sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1)
    checkpoint=save_checkpoint(model,opt,sched,tmp_path/'one'/'checkpoints',tmp_path/'drive'/'checkpoints',
        state=dict(step=3,epoch=0,cursor=192),fingerprint=initial['fingerprint'])
    resumed=read_json(prepare_run(tmp_path/'two',tmp_path/'drive',a,cache,dict(profile,backend=second)))
    assert resumed['fingerprint']==initial['fingerprint']
    assert 'backend' not in resumed['measurement']['profile']
    assert validate_run(resumed)['profile']['backend']==second
    assert latest_checkpoint(tmp_path/'drive'/'checkpoints',fingerprint=resumed['fingerprint'])==checkpoint
    assert restore_checkpoint(checkpoint,model,opt,sched,fingerprint=resumed['fingerprint'],
        adapter_loader=lambda m,p:m.load_state_dict(torch.load(p/'adapter.pt',weights_only=True)))['cursor']==192


def test_checkpointing_change_still_rejected(tmp_path):
    from internvl_lora.runtime import prepare_run
    a=fixture_artifacts(tmp_path);cache=dict(manifest={},path='/cache')
    p=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=True,backend='sdpa')
    prepare_run(tmp_path/'one',tmp_path/'drive',a,cache,p)
    with pytest.raises(ValueError,match='identity'):
        prepare_run(tmp_path/'two',tmp_path/'drive',a,cache,dict(p,checkpointing=False))


def test_validation_progress_has_its_own_bar(tmp_path,monkeypatch):
    import tqdm.auto
    import internvl_lora.runtime as runtime
    config=dict(output=str(tmp_path),artifacts=dict(inputs_receipt=dict(counts=dict(train=64))))
    states=iter([dict(stage='validation',step=1,epoch=1,validation_batch=1,validation_batches=2),
                 dict(stage='validation',step=1,epoch=1,validation_batch=2,validation_batches=2),
                 dict(stage='complete',step=2,epoch=2)])
    monkeypatch.setattr(runtime,'read_json',lambda p:next(states) if Path(p).name=='status.json' else config)
    (tmp_path/'status.json').write_text('{}')
    monkeypatch.setattr(runtime.time,'sleep',lambda _:None)
    bars=[]
    class Bar:
        def __init__(self,**kwargs):self.n=0;self.closed=False;self.kwargs=kwargs;bars.append(self)
        def update(self,n):self.n+=n
        def set_postfix(self,*args,**kwargs):pass
        def close(self):self.closed=True
    monkeypatch.setattr(tqdm.auto,'tqdm',Bar)
    runtime.wait_training(tmp_path/'run.json')
    validation=[b for b in bars if b.kwargs['desc'].startswith('Validation')]
    assert len(validation)==1 and validation[0].kwargs['total']==2
    assert validation[0].n==2 and validation[0].closed


def test_backend_cannot_change_under_an_active_attempt(tmp_path,monkeypatch):
    import internvl_lora.runtime as runtime
    from internvl_benchmark.store import atomic_json
    a=fixture_artifacts(tmp_path);cache=dict(manifest={},path='/cache')
    profile=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=True,backend='sdpa')
    path=runtime.prepare_run(tmp_path/'out',tmp_path/'drive',a,cache,profile)
    before=path.read_bytes()
    atomic_json(tmp_path/'out'/'train_worker.json',dict(pid=123,fingerprint='run'))
    monkeypatch.setattr(runtime,'pid_alive',lambda _:True)
    with pytest.raises(RuntimeError,match='running'):
        runtime.prepare_run(tmp_path/'out',tmp_path/'drive',a,cache,dict(profile,backend='flash_attention_2'))
    assert path.read_bytes()==before


def test_default_eval_batch_size_scales_with_vram_and_keeps_fingerprint(tmp_path,monkeypatch):
    import types,torch
    from internvl_lora.runtime import default_eval_batch_size,prepare_run
    from internvl_benchmark.store import read_json
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    assert default_eval_batch_size(fallback=8)==8
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda _:types.SimpleNamespace(total_memory=40*1024**3))
    assert default_eval_batch_size(fallback=8)==64
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda _:types.SimpleNamespace(total_memory=80*1024**3))
    assert default_eval_batch_size(fallback=8)==128
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda _:types.SimpleNamespace(total_memory=96*1024**3))
    assert default_eval_batch_size(fallback=8)==128
    a=fixture_artifacts(tmp_path);cache=dict(manifest={},path='/cache')
    p=dict(microbatch=8,gradient_accumulation_steps=8,checkpointing=True,backend='sdpa')
    first=read_json(prepare_run(tmp_path/'one',tmp_path/'drive',a,cache,p,eval_batch_size=64))
    second=read_json(prepare_run(tmp_path/'two',tmp_path/'drive',a,cache,p,eval_batch_size=128))
    assert first['fingerprint']==second['fingerprint']
    assert first['eval_batch_size']==64 and second['eval_batch_size']==128
