from types import SimpleNamespace
import pytest
import torch


def test_preflight_shared_once_and_each_pending_config(monkeypatch):
    import internvl_topk_sweep.preflight as p
    calls=[];model=SimpleNamespace()
    monkeypatch.setattr(p,'validate_model',lambda m:None)
    monkeypatch.setattr(p,'shared_checks',lambda *a,**k:calls.append('shared') or {'head':True})
    monkeypatch.setattr(p,'config_checks',lambda model,tok,rows,cache,cfg,sel,batch,progress:calls.append(cfg['name']) or {'stress':512})
    cs=[dict(name='small',layer=16,k=32),dict(name='big',layer=16,k=256)]
    report=p.numerical_preflight(model,None,[],None,cs,lambda c:c['k'],8)
    assert calls==['shared','small','big'] and report['passed']
    monkeypatch.setattr(p,'config_checks',lambda *a,**k:(_ for _ in ()).throw(RuntimeError('OOM')))
    with pytest.raises(RuntimeError,match='OOM'):p.numerical_preflight(model,None,[],None,cs,lambda c:None,8)


def test_parity_device_and_near_tie():
    from internvl_topk_sweep.preflight import compare
    result=compare(torch.tensor([[[1.,1.001,0.]]]),torch.tensor([[[1.001,1.,0.]]]))
    assert result['argmax_mismatches']==1
    with pytest.raises(ValueError):compare(torch.tensor([[[10.,0.]]]),torch.tensor([[[0.,10.]]]))
