import importlib
import torch
import pytest


def module():
    return importlib.import_module('internvl_online_pruning.preflight')


def test_compare_logits_accepts_documented_near_ties():
    preflight = module()
    assert preflight.compare_logits(torch.tensor([[[1., 0.]]]), torch.tensor([[[1.01, 0.]]]), 'probe')['max_abs'] > 0
    result=preflight.compare_logits(torch.tensor([[[1., 1.01]]]), torch.tensor([[[1.01, 1.]]]), 'probe')
    assert result['argmax_mismatches']==1
    assert result['near_tie_compatible']
    assert result['mismatches'][0]['candidate_reference_margin']>0
    with pytest.raises(RuntimeError, match='parity'):
        preflight.compare_logits(torch.tensor([[[3., 0.]]]), torch.tensor([[[1., 0.]]]), 'probe')


def test_attention_diagnostics_do_not_accept_dtype_or_shape_drift():
    check = module().compare_attention_diagnostic
    value = torch.ones(2, 3, dtype=torch.float16)
    assert check(value, value.clone())['max_abs'] == 0
    with pytest.raises(RuntimeError, match='FP16'):
        check(value.float(), value.float())
    with pytest.raises(RuntimeError, match='shape'):
        check(value, value[:1])
    with pytest.raises(RuntimeError, match='finite'):
        check(value * float('nan'), value)


def test_prefix_probe_freezes_selections_and_compares_identical_prefixes():
    class Session:
        def __init__(self):
            self.stages = {'15': torch.tensor([[0, 2]])}
            self.history = []
            self.tokens = []
        def prefill(self, rows, projected, **kwargs):
            self.history.append(('prefill', kwargs))
            return torch.tensor([[[2., 0.]]]), ()
        def decode(self, token):
            self.tokens.append(token.clone())
            self.history.append(('decode', len(self.tokens)))
            return torch.tensor([[[2., 0.]]])
        def recompute(self, rows, projected, generated_ids, *, frozen_stages):
            self.history.append(('recompute', generated_ids.clone(), frozen_stages))
            return torch.tensor([[[2., 0.]]])
    session = Session()
    result = module().prefix_probe(session, [{'input_ids': [1, 2]}], None)
    assert len(result) == 5
    assert [entry[0] for entry in session.history] == ['prefill'] + ['decode'] * 4 + ['recompute'] * 5
    for index, entry in enumerate(session.history[5:]):
        assert entry[1].shape == (1, index)
        assert torch.equal(entry[2]['15'], session.stages['15'])
        assert torch.equal(entry[1], torch.zeros((1, index), dtype=torch.long))


def test_production_preflight_rejects_cpu_before_work():
    class Model:
        def get_input_embeddings(self):
            return torch.nn.Embedding(2, 2, dtype=torch.float16)
    with pytest.raises(RuntimeError, match='CUDA'):
        module().numerical_preflight(Model(), None, [], None, 'mvpruner', 8, None, None)


def fake_production(monkeypatch,batch_size=1):
    from contextlib import nullcontext
    from types import SimpleNamespace
    preflight=module()
    class Model:
        config=SimpleNamespace(num_hidden_layers=24,hidden_size=2048)
        model=SimpleNamespace(layers=[None]*24)
        def get_input_embeddings(self):return SimpleNamespace(weight=SimpleNamespace(device=torch.device('cuda:0')))
        def parameters(self):return iter([torch.zeros(1,dtype=torch.float16)])
    class Session:
        def __init__(self):
            self.stages={'15':torch.tensor([[0,1]])};self.calls=[];self.diagnostics=0
        def prefill(self,rows,projected,**kwargs):
            assert len(rows)<=batch_size
            self.calls.append((len(rows),kwargs))
            self.stages={'15':torch.zeros((len(rows),2),dtype=torch.long)}
            return torch.tensor([[[2.,0.]]]*len(rows))
        def last_head_diagnostic(self):return torch.ones(1,2),torch.ones(1,2)
        def attention_diagnostics(self):
            self.diagnostics+=1
            return [(torch.ones(1,2,dtype=torch.float16),torch.ones(1,2,dtype=torch.float16))]
    monkeypatch.setattr(preflight,'prefix_probe',lambda *args:[])
    monkeypatch.setattr(preflight,'_read',lambda cache,rows:torch.zeros((len(rows),1)))
    monkeypatch.setattr(preflight,'eager_oracle',lambda model:nullcontext())
    monkeypatch.setattr(preflight,'_efficient_kernel_probe',lambda *args:['flash_attention'])
    for name in ('empty_cache','reset_peak_memory_stats','synchronize'):
        monkeypatch.setattr(torch.cuda,name,lambda *args:None)
    for name in ('max_memory_allocated','max_memory_reserved'):
        monkeypatch.setattr(torch.cuda,name,lambda *args:1)
    import internvl_online_pruning.engine as engine
    monkeypatch.setattr(engine,'generate_batch',lambda model,tokenizer,rows,projected,method,**kwargs:[dict(generated_ids=[1]*512) for _ in rows])
    return preflight,Model(),Session(),[dict(input_ids=[1]*(i+1)) for i in range(max(2,batch_size))]


def test_dict_method_runs_stage2_and_single_capacity_never_probes_pair(monkeypatch):
    p,model,session,rows=fake_production(monkeypatch)
    result=p.numerical_preflight(model,None,rows,None,{'name':'mvpruner'},1,session)
    assert result['passed'] and session.diagnostics==1
    assert 'stage2_native_attention' in result['checks']
    assert all(size==1 for size,_ in session.calls)
    allkeep=[kwargs for _,kwargs in session.calls if kwargs.get('disable_pruning')]
    assert len(allkeep)==2 and all(kwargs.get('use_cache') is False for kwargs in allkeep)


def test_pair_probe_is_used_when_capacity_supports_it(monkeypatch):
    p,model,session,rows=fake_production(monkeypatch,2)
    p.numerical_preflight(model,None,rows,None,{'name':'v2drop'},2,session)
    assert any(size==2 for size,_ in session.calls)
    assert session.diagnostics==0


def test_production_model_architecture_is_fixed(monkeypatch):
    p,model,session,rows=fake_production(monkeypatch)
    model.model.layers=[None]*23
    with pytest.raises(RuntimeError,match='24'):
        p.numerical_preflight(model,None,rows,None,{'name':'mvpruner'},1,session)
