"""Small CPU autograd checks run by Kaggle before costly experiments."""
def run():
    import numpy as np
    import torch
    from .experiment import rank_loss, decision_objective
    from .calibration import soft_policy
    from .targets import K
    pred=torch.zeros(2,6,dtype=torch.float64,requires_grad=True)
    truth=torch.tensor([[1.]*6,[0.]*6],dtype=torch.float64)
    loss,n=rank_loss(pred,truth,np.array([0,1]),{'frame_row':np.array([0,1])},'random',
                     {'rank_tie':np.zeros(6),'rank_temp':np.ones(6)},np.random.default_rng(1))
    loss.backward()
    assert n==12 and (pred.grad[0]<0).all() and (pred.grad[1]>0).all()
    d=np.array([[.5,.3,.2,.1,.05,.03,.01],[.1,.08,.04,.03,.02,.01,0.]])
    temp,price,scale=.01,.0003,.1
    logp=np.log(soft_policy(d,price,temp))
    logits=torch.tensor(logp,dtype=torch.float64,requires_grad=True)
    objective=decision_objective(logits,torch.tensor(d),torch.tensor(K),64,scale,temp,price*64/scale)
    objective.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().max()<1e-8
    # Removing entropy or decoding with the dual price twice violates this known optimum.
    print('Autograd self-checks passed: pairwise gradient sign and entropy-constrained optimum')


if __name__=='__main__':
    run()
