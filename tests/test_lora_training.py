import torch
import pytest


def test_accumulation_matches_mean_microbatches_including_tail():
    from internvl_lora.training import train_window
    a = torch.nn.Linear(1,1, bias=False)
    b = torch.nn.Linear(1,1, bias=False); b.load_state_dict(a.state_dict())
    batches = [torch.tensor([[1.],[2.],[3.],[4.]]),torch.tensor([[10.]])]
    oa = torch.optim.SGD(a.parameters(),lr=.01)
    ob = torch.optim.SGD(b.parameters(),lr=.01)
    loss_fn = lambda m,x: (m(x).square().mean(),x.numel())
    result = train_window(a,batches,oa,None,loss_fn=loss_fn,clip=None)
    sum(loss_fn(b,x)[0] for x in batches).div(2).backward(); ob.step()
    torch.testing.assert_close(a.weight,b.weight)
    assert result['tokens'] == 5 and result['microbatches'] == 2
    # A token-weighted mean would differ: this test protects the agreed objective.


def test_nonfinite_loss_never_updates_weights():
    from internvl_lora.training import train_window
    m=torch.nn.Linear(1,1); before=m.weight.clone(); opt=torch.optim.SGD(m.parameters(),lr=.1)
    with pytest.raises(FloatingPointError):
        train_window(m,[None],opt,None,loss_fn=lambda m,b:(m.weight.sum()*float('nan'),1))
    torch.testing.assert_close(m.weight,before)


def test_validation_is_token_weighted_and_restores_mode():
    from internvl_lora.training import validate
    m=torch.nn.Linear(1,1).train()
    value=validate(m,[(2.,1),(5.,3)],loss_fn=lambda m,b:(torch.tensor(b[0]),b[1]))
    assert value == pytest.approx(4.25)
    assert m.training
