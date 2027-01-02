import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from internvl_benchmark.store import atomic_json,identity
from internvl_router_reg.model import CurveRouter
from internvl_router_reg.losses import soft_bce
from rd_router import K7,TRAIN_TYPES
from rd_router.model import RDRouter,decode,predict_curve
from rd_router.utility import differences,fit_scales,utility_loss,objective
from rd_router.policy import grid,cost_matrix,choose,calibrate
from rd_router.training import train,load_model,RECIPE_E1
from rd_router.metrics import observed_quality
from rd_router.official import topk,plan_batches


def inputs(batch=2):
    return torch.randn(batch,6,16,2048),torch.randn(batch,3,2048),torch.ones(batch,3,dtype=torch.bool)


def test_baseline_exact_state_forward_loss_gradient_and_policy(tmp_path):
    from internvl_router_reg.policy import choose as legacy_choose,cost_matrix as legacy_cost
    torch.manual_seed(42);base=CurveRouter(cells=16,max_question=119).eval()
    torch.manual_seed(42);rd=RDRouter().eval()
    assert list(base.state_dict())==list(rd.state_dict())
    for key,value in base.state_dict().items():
        torch.testing.assert_close(value,rd.state_dict()[key],rtol=0,atol=0)
    args=inputs();y=torch.rand(2,7)
    a,b=base(*args),rd(*args)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    la=soft_bce(a,y);lb,_,_=objective(b,y,0.)
    torch.testing.assert_close(la,lb,rtol=0,atol=0)
    la.backward();lb.backward()
    for p,q in zip(base.parameters(),rd.parameters()):
        torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
    c=cost_matrix([1630,1690]);np.testing.assert_array_equal(c,legacy_cost([1630,1690]))
    for lam in (0.,1e-4,.1,1.,100.):
        np.testing.assert_array_equal(choose(a.detach().sigmoid().numpy(),c,lam),legacy_choose(a.detach().sigmoid().numpy(),c,lam))
    path=tmp_path/'legacy.pt';torch.save({'model':base.state_dict()},path)
    loaded,meta=load_model(path)
    assert meta is None and loaded.head_type=='independent_7'
    torch.testing.assert_close(loaded(*args),a,rtol=0,atol=0)


@pytest.mark.parametrize('head',['independent_7','monotonic_7','log_logistic_2p','power_law_2p'])
def test_shapes_extremes_gradients(head):
    width=2 if head.endswith('2p') else 7
    raw=torch.randn(3,width,requires_grad=True)
    z=decode(raw,head);assert z.shape==(3,7) and z.dtype==torch.float32
    z.square().mean().backward();assert torch.isfinite(raw.grad).all()
    for scale in (1.,1000.):
        raw=torch.tensor([[-scale]*width,[scale]*width],requires_grad=True)
        p=decode(raw,head).sigmoid()
        assert torch.isfinite(p).all() and (p>=0).all() and (p<=1).all()
        if head!='independent_7':
            assert (p[:,1:]<=p[:,:-1]).all()
        p.mean().backward();assert torch.isfinite(raw.grad).all()
    if width==2:
        raw=torch.randn(3,2)
        dense=decode(raw,head,grid('dense_integer'))
        assert dense.shape==(3,505)
        torch.testing.assert_close(dense[:,np.asarray(K7)-8],decode(raw,head),rtol=0,atol=0)
        if head=='log_logistic_2p':
            torch.testing.assert_close(dense[:,0],raw[:,0],rtol=0,atol=0)
    else:
        with pytest.raises(ValueError):decode(raw,head,grid('dense_integer'))


def test_c1_endpoints_and_nonmonotone():
    raw=np.array([[2,-2,3,-3,4,-4,0]],dtype='float32')
    dense=predict_curve(raw,'independent_7',grid('dense_integer'),True)
    np.testing.assert_array_equal(dense[:,np.asarray(K7)-8],predict_curve(raw,'independent_7'))
    assert (np.diff(dense)>0).any()


def test_signed_utility_scales_masks_and_gamma_zero():
    y=np.array([[.8,.4,.6,.6,.2,.1,.0],[0,0,0,0,0,0,0]],dtype='float32')
    c=np.array([[1,2,4,5,7,11,15],[1,3,5,7,9,11,13]],dtype='float32')
    g,v=differences(y,c)
    assert g[0,0]==pytest.approx(.4) and g[0,1]==pytest.approx(-.1) and g[0,2]==0
    stats=fit_scales(y,c)
    z=torch.logit(torch.from_numpy(y).clamp(1e-6,1-1e-6)).requires_grad_()
    p=z.detach().sigmoid()
    loss=utility_loss(z,p,torch.from_numpy(c),stats)
    assert loss.item()==0
    loss.backward();assert torch.isfinite(z.grad).all()
    for _ in range(2):
        a=torch.randn(2,7,requires_grad=True);b=a.detach().clone().requires_grad_()
        la=soft_bce(a,torch.from_numpy(y));lb,_,_=objective(b,torch.from_numpy(y),0.)
        la.backward();lb.backward();torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
    c[:,1]=c[:,0]
    g,v=differences(y,c);assert not v[:,0].any()
    assert np.isfinite(fit_scales(y,c)['scale']).all()
    c[:,1]=0
    with pytest.raises(ValueError):differences(y,c)
    flat=np.zeros((4,7))
    with pytest.warns(UserWarning):stats=fit_scales(flat,np.tile(np.arange(7),(4,1)))
    z=torch.zeros(4,7,requires_grad=True)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        u=utility_loss(z,torch.from_numpy(flat),torch.tensor(np.tile(np.arange(7),(4,1))),stats)
    u.backward();assert torch.isfinite(z.grad).all()


def test_policy_reference_ties_masks_monotonic_calibration():
    rng=np.random.default_rng(13);k=grid('dense_integer')
    p=rng.uniform(size=(8,len(k)));c=cost_matrix(np.arange(8)*31+1630,k)
    means=[]
    for lam in [0,.01,.1,1,10,100,1e6]:
        idx=choose(p,c,lam,k)
        ref=[min(range(len(k)),key=lambda j:p[i,j]+lam*c[i,j]) for i in range(len(p))]
        np.testing.assert_array_equal(idx,ref);means.append(k[idx].mean())
    assert (np.diff(means)<=0).all()
    np.testing.assert_array_equal(choose(np.zeros_like(p),c,0.,k),np.zeros(8))
    for mode,target in [('mean_k',64),('mean_k',8),('mean_k',512),('mean_prefill_tflops',float(c[:,80].mean()))]:
        cal=calibrate(p,c,target,k,mode=mode)
        assert cal['value']<=target and cal['source']=='validation'
        idx=choose(p,c,cal['lam'],k)
        assert cal['mean_k']==k[idx].mean()
    f=np.ones_like(p,dtype=bool);f[0]=False
    with pytest.raises(ValueError):choose(p,c,1,k,f)
    f[0,43-8]=True
    assert k[choose(p,c,1,k,f)[0]]==43
    with pytest.raises(ValueError):calibrate(p,c,7,k)
    p=np.array([[1.,0.]])
    cal=calibrate(p,np.array([[1.,2.]]),43,[8,512])
    assert cal['mean_k']==8


def test_no_fabricated_dense_ground_truth_and_selection():
    with pytest.raises(ValueError):observed_quality(np.zeros((1,7)),[43])
    order=np.random.default_rng(11).permutation(1536)
    np.testing.assert_array_equal(topk(order,43),np.sort(order[:43]))
    ks=np.array([43,8,43,95,512,8,95])
    batches=plan_batches(ks,np.arange(7)+1600,2)
    assert sorted(sum(batches,[]))==list(range(7))
    assert all(len(set(ks[batch]))==1 for batch in batches)


class Synthetic:
    def __init__(self):
        rng=np.random.default_rng(12)
        self.device=torch.device('cpu');self.fingerprint='synthetic_smoke_only'
        self.rows=[np.arange(4),np.arange(4,6),np.arange(6,8)]
        self.ids=np.array([f'synthetic-{i}' for i in range(8)])
        self.target=rng.uniform(.001,.3,(8,7)).astype('float32')
        self.a=dict(prompt_length=np.arange(8)+1630)
        self.args=inputs(8)
    def batch(self,rows):return tuple(x[rows] for x in self.args)


def test_five_checkpoint_types_short_train_reload_resume_and_e1_legacy(tmp_path):
    from internvl_router_reg.training import train as legacy_train
    from internvl_router.training import seed_everything
    data=Synthetic();recipe=dict(RECIPE_E1,epochs=1,batch_size=2)
    for name in TRAIN_TYPES:
        folder=tmp_path/name
        gamma=.1 if name in ('rd_e5','rd_e6') else 0.
        result=train(data,folder,name,gamma,recipe=recipe,smoke=True)
        assert result['complete']
        m,meta=load_model(folder/'checkpoints/best.pt')
        assert meta['smoke'] and meta['data_fingerprint']==data.fingerprint
        assert m(*data.batch([0])).shape==(1,7)
        repeat=train(data,folder,name,gamma,recipe=recipe,smoke=True)
        assert result==repeat
    # Legacy one-epoch parameter update must match bit for bit, not just shapes.
    seed_everything(recipe['seed']);legacy=CurveRouter(cells=16,max_question=119)
    legacy_train(tmp_path/'legacy',loss_name='soft_bce',model=legacy,batch_fn=data.batch,
        train_rows=data.rows[0],train_targets=data.target[data.rows[0]],
        evaluate=lambda m:dict(loss=1.,mse=1.,deg_pct=1.,gain_pct=0.,mean_k=64.),
        recipe=recipe,fingerprint='synthetic')
    new,_=load_model(tmp_path/'rd_e1/checkpoints/best.pt')
    for key,value in legacy.state_dict().items():
        torch.testing.assert_close(value,new.state_dict()[key],rtol=0,atol=0)
    from rd_router.evaluation import select_runs,evaluate
    selection=tmp_path/'selection.json'
    select_runs([tmp_path/name for name in TRAIN_TYPES],selection)
    results=evaluate(data,selection,tmp_path/'eval',targets=(64,))
    for a,b in [('rd_e3','rd_e4'),('rd_e6','rd_e7')]:
        x=np.load(tmp_path/f'eval/{a}/predictions_7_test.npz')
        y=np.load(tmp_path/f'eval/{b}/predictions_7_test.npz')
        np.testing.assert_array_equal(x['raw'],y['raw']);np.testing.assert_array_equal(x['pred_d'],y['pred_d'])
        assert str(x['checkpoint_sha'])==str(y['checkpoint_sha'])
    for row in results:
        if row['experiment'] in ('rd_e4','rd_e7','rd_c1'):
            assert row['deg_pct'] is None and row['evaluation_source']=='prediction_only'
    stats=json.loads((tmp_path/'rd_e6/utility_stats.json').read_text())
    assert stats['train_ids_sha']==identity(data.ids[:4].tolist())


def test_epoch_resume_identical(tmp_path):
    data=Synthetic();recipe=dict(RECIPE_E1,epochs=2,batch_size=2)
    train(data,tmp_path/'full','rd_e6',.1,recipe=recipe,smoke=True)
    train(data,tmp_path/'resume','rd_e6',.1,recipe=recipe,smoke=True,stop_after=1)
    result=train(data,tmp_path/'resume','rd_e6',.1,recipe=recipe,smoke=True)
    assert result['complete']
    from internvl_router.checkpoint import load
    a=load(tmp_path/'full/checkpoints/latest.pt');b=load(tmp_path/'resume/checkpoints/latest.pt')
    for key,value in a['model'].items():torch.testing.assert_close(value,b['model'][key],rtol=0,atol=0)


def test_native_compactor_unequal_k_and_batch_one():
    # This is the real baseline compactor with a tiny embedding table, no VLM.
    from internvl_benchmark.adapter import fuse_and_compact
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__();self.embedding=torch.nn.Embedding(10,4)
            self.model=SimpleNamespace(layers=[SimpleNamespace(attention=SimpleNamespace())])
        def get_input_embeddings(self):return self.embedding
    model=Fake()
    frames=np.random.default_rng(10).normal(size=(2,6,256,4)).astype('float32')
    rows=[dict(input_ids=[1]+[3]*1536+[4,5],image_positions=list(range(1,1537)),selection=list(range(k))) for k in (43,95)]
    batch=fuse_and_compact(model,rows,frames,topk=True)
    assert batch['input_ids'].shape==(2,98)
    for i,k in enumerate((43,95)):
        one=fuse_and_compact(model,rows[i:i+1],frames[i:i+1],topk=True)
        assert one['attention_mask'].sum()==k+3
        for name in ('input_ids','attention_mask','prompt_positions','inputs_embeds'):
            torch.testing.assert_close(batch[name][i,-(k+3):],one[name][0],rtol=0,atol=0)
