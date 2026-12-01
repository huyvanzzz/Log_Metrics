from internvl_lora.backend import inspect_environment, select_backend

def test_cpu_environment_is_explicit():
    env=inspect_environment()
    assert 'torch' in env and 'cuda_available' in env
    if not env['cuda_available']:
        import pytest
        with pytest.raises(RuntimeError,match='CUDA'): select_backend()

def test_calibration_refuses_unverified_cpu(tmp_path):
    import pytest, torch
    from internvl_lora.calibration import calibrate
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError,match='CUDA'): calibrate(torch.nn.Linear(2,2),lambda n: {},tmp_path/'profile.json')

def test_calibration_selects_fastest_tested_and_restores_state(monkeypatch,tmp_path):
    import types,torch
    import internvl_lora.calibration as c
    weight=torch.tensor(2.,requires_grad=True)
    class Parameter:
        device=torch.device('cuda:0'); requires_grad=True
        def numel(self): return 1
        @property
        def grad(self): return weight.grad
        @grad.setter
        def grad(self,value): weight.grad=value
    class Fake:
        training=False
        _training_checkpointing=False
        model=types.SimpleNamespace(layers=[types.SimpleNamespace(attention=types.SimpleNamespace(_training_backend='sdpa'))])
        def parameters(self): return iter([Parameter()])
        def train(self,mode=True): self.training=mode; return self
        def zero_grad(self,set_to_none=True): weight.grad=None
    model=Fake(); weight.grad=torch.tensor(7.)
    state=torch.get_rng_state().clone()
    calls=[]
    monkeypatch.setattr(c,'inspect_environment',lambda:{'cuda_available':True,'gpu':'fixture'})
    monkeypatch.setattr(c,'set_checkpointing',lambda m,v:setattr(m,'_training_checkpointing',v))
    reserved=[]
    monkeypatch.setattr(c,'_reserve_optimizer_memory',lambda params,device:(reserved.append(12) or [object(),object(),object()],12))
    def loss(m,b):
        calls.append((len(b['input_ids']),m._training_checkpointing))
        torch.rand(1)
        return weight.square(),4
    monkeypatch.setattr(c,'supervised_loss',loss)
    for name in ('synchronize','empty_cache','reset_peak_memory_stats','set_rng_state_all'):
        monkeypatch.setattr(torch.cuda,name,lambda *a,**kw:None)
    monkeypatch.setattr(torch.cuda,'get_rng_state_all',lambda:[])
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda *a:123)
    report=c.calibrate(model,lambda n:{'input_ids':torch.ones(n,9)},tmp_path/'profile.json')
    assert calls==[(n,cp) for n in [4,8,16,32,64] for cp in [False,True]]
    assert report['selected'] in report['attempts'] and all(a['passed'] for a in report['attempts'])
    assert report['selected']['sequence_length']==9
    assert report['optimizer_memory_reserve_bytes']==12 and reserved==[12]
    assert not model.training and not model._training_checkpointing
    assert weight.item()==2 and weight.grad.item()==7
    torch.testing.assert_close(torch.get_rng_state(),state)

def test_backend_selection_requires_verified_backward(monkeypatch):
    import internvl_lora.backend as b
    monkeypatch.setattr(b,'inspect_environment',lambda:{'cuda_available':True})
    calls=[]
    def verify(name):
        calls.append(name)
        if name=='flash_attention_2': raise ImportError('no installed wheel')
    monkeypatch.setattr(b,'verify_backend',verify)
    result=b.select_backend()
    assert calls==['flash_attention_2','sdpa']
    assert result['backend']=='sdpa' and result['verified_forward_backward']
    monkeypatch.setattr(b,'verify_backend',lambda name:(_ for _ in ()).throw(RuntimeError('unsupported GPU kernel')))
    import pytest
    with pytest.raises(RuntimeError,match='No verified fused'): b.select_backend()

def test_official_wheel_resolver_matches_every_binary_tag():
    from internvl_lora.backend import resolve_official_wheel
    env=dict(python='3.11.12',torch='2.8.0+cu126',cuda='12.6',python_tag='cp311',platform_tag='linux_x86_64',cxx11_abi=False)
    good='flash_attn-2.8.3.post2+cu12torch2.8cxx11abiFALSE-cp311-cp311-linux_x86_64.whl'
    def asset(name): return {'name':name,'browser_download_url':'https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/'+name}
    assets=[asset(good.replace('torch2.8','torch2.7')),asset(good.replace('cp311','cp312')),asset(good.replace('cu12','cu11')),asset(good.replace('FALSE','TRUE')),asset(good)]
    assert resolve_official_wheel(assets,env)==asset(good)['browser_download_url']
    assert resolve_official_wheel(assets[:-1],env) is None
    wrong=asset(good); wrong['browser_download_url']='https://example.com/'+good
    assert resolve_official_wheel([wrong],env) is None

def test_prepare_backend_installs_one_exact_official_wheel_then_verifies(monkeypatch):
    import internvl_lora.backend as b
    env=dict(cuda_available=True,python='3.11.12',torch='2.8.0',cuda='12.6',python_tag='cp311',platform_tag='linux_x86_64',cxx11_abi=False)
    name='flash_attn-2.8.3.post2+cu12torch2.8cxx11abiFALSE-cp311-cp311-linux_x86_64.whl'
    url='https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/'+name
    installed=[]
    monkeypatch.setattr(b,'inspect_environment',lambda:env)
    monkeypatch.setattr(b,'_release_assets',lambda:[dict(name=name,browser_download_url=url)])
    monkeypatch.setattr(b,'_install_wheel',lambda value:installed.append(value))
    def verify(name):
        if name=='flash_attention_2' and not installed: raise ImportError('not installed')
    monkeypatch.setattr(b,'verify_backend',verify)
    profile=b.prepare_backend()
    assert installed==[url] and profile['backend']=='flash_attention_2'
    assert profile['verified_forward_backward'] and profile['wheel_url']==url


def test_optimizer_memory_reservation_has_three_fp32_buffers():
    import torch
    from internvl_lora.calibration import _reserve_optimizer_memory
    params=[torch.nn.Parameter(torch.ones(3,dtype=torch.bfloat16)),torch.nn.Parameter(torch.ones(2))]
    buffers,size=_reserve_optimizer_memory(params,'cpu')
    assert len(buffers)==3 and size==3*5*4
    assert all(x.dtype==torch.float32 and x.numel()==5 for x in buffers)
