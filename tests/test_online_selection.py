import math
import pytest
import torch
from internvl_online_pruning.selection import allocate_bounded_budget, stage1_indices, stage2_indices, variation_indices


def scalar_budget(weights, capacity, total):
    weights = [max(0., float(w)) for w in weights]
    if sum(weights) <= 1e-8:
        weights = list(capacity)
    quotas = [w / sum(weights) * total for w in weights]
    out = [min(c, max(1, math.floor(q))) for q,c in zip(quotas,capacity)]
    while sum(out) > total:
        i = max((i for i in range(len(out)) if out[i]>1), key=lambda i: (out[i]-quotas[i],-i))
        out[i] -= 1
    while sum(out) < total:
        i = max((i for i in range(len(out)) if out[i]<capacity[i]), key=lambda i: (quotas[i]-out[i],-i))
        out[i] += 1
    return out


def test_budget_oracle_capacity_and_ties():
    w = torch.tensor([[1.,1.,1.],[100.,1.,0.],[0.,0.,0.]])
    cap = torch.tensor([[4,4,4],[2,6,4],[2,6,4]])
    actual = allocate_bounded_budget(w,cap,total=8)
    assert actual.tolist() == [scalar_budget(a,b,8) for a,b in zip(w.tolist(),cap.tolist())]
    assert actual[0].tolist() == [3,3,2]


def test_stage1_fp16_batch_independence_and_exact_budget():
    torch.manual_seed(42)
    v=torch.randn(2,24,8).half(); q=torch.randn(2,3,8).half()
    mask=torch.tensor([[True,False,False],[True,True,False]])
    idx,cams,d=stage1_indices(v,q,mask,keep=12,num_views=6)
    assert idx.shape==(2,12) and idx.dtype==torch.long
    assert torch.equal(cams,idx//4)
    for key in ('relevance','stage1_diversity','stage1_dra_weights'):
        assert d[key].dtype==torch.float16
    for b in range(2):
        single=stage1_indices(v[b:b+1],q[b:b+1],mask[b:b+1],keep=12)[0]
        assert torch.equal(single,idx[b:b+1])
    assert torch.all(d['stage1_budgets'].sum(1)==12)


def test_stage2_stable_ties_and_fp16():
    scores=torch.ones(2,24,dtype=torch.float16)
    cams=torch.arange(6).repeat_interleave(4).expand(2,-1)
    idx,out,d=stage2_indices(scores,cams,keep=12)
    assert idx[0].tolist()==[0,1,4,5,8,9,12,13,16,17,20,21]
    assert d['camera_relevance'].dtype==torch.float16
    assert torch.equal(out,cams.gather(1,idx))
    assert torch.equal(idx[0:1],stage2_indices(scores[0:1],cams[0:1],keep=12)[0])


def test_variation_larger_first_ties_original_id_restore_order():
    before=torch.zeros(1,4,2,dtype=torch.float16)
    after=torch.tensor([[[3.,0.],[1.,0.],[3.,0.],[2.,0.]]],dtype=torch.float16)
    ids=torch.tensor([[9,1,4,7]])
    assert variation_indices(before,after,ids,keep=2).tolist()==[[2,0]]
    assert variation_indices(before,after,ids,keep=1).tolist()==[[2]]


@pytest.mark.parametrize('fn', ['stage1','stage2','variation'])
def test_reject_nonfinite(fn):
    with pytest.raises(FloatingPointError):
        if fn=='stage1': stage1_indices(torch.full((1,12,2),float('nan')),torch.ones(1,1,2),torch.ones(1,1,dtype=torch.bool),keep=6)
        elif fn=='stage2': stage2_indices(torch.full((1,12),float('inf')),torch.arange(6).repeat_interleave(2)[None],keep=6)
        else: variation_indices(torch.zeros(1,2,1),torch.full((1,2,1),float('nan')),torch.tensor([[0,1]]),keep=1)


def test_invalid_question_and_capacity():
    with pytest.raises(ValueError): stage1_indices(torch.ones(1,12,2),torch.ones(1,1,2),torch.zeros(1,1,dtype=torch.bool),keep=6)
    with pytest.raises(ValueError): allocate_bounded_budget(torch.ones(1,6),torch.ones(1,6,dtype=torch.long),total=7)

def test_stage1_scalar_independent_oracle():
    import random
    rng=random.Random(7)
    cameras=[[[rng.uniform(-1,1) for _ in range(3)] for _ in range(4)] for _ in range(3)]
    question=[[.3,-.2,.7],[-.8,.4,.2]]
    distances=[]; relevance=[]; diversity=[]
    for camera in cameras:
        normalized=[[x/math.sqrt(sum(t*t for t in token)) for x in token] for token in camera]
        matrix=[[float('inf') if i==j else 1-sum(x*y for x,y in zip(a,b)) for j,b in enumerate(normalized)] for i,a in enumerate(normalized)]
        distances.append(matrix)
        diversity.append(sum(min(row) for row in matrix)/4)
        token_relevance=[0.]*4
        for q in question:
            logits=[sum(x*y for x,y in zip(token,q)) for token in camera]
            exp=[math.exp(x-max(logits)) for x in logits]
            for i in range(4): token_relevance[i]+=exp[i]/sum(exp)/len(question)
        relevance.append(token_relevance)
    exp=[math.exp((v-max(diversity))/(max(diversity)-min(diversity)+1e-5)) for v in diversity]
    shares=[v/(sum(exp)+1e-8) for v in exp]
    budget=scalar_budget(shares,[4]*3,7)
    expected=[]
    for c in range(3):
        chosen=[max(range(4),key=lambda i:(relevance[c][i],-i))]
        while len(chosen)<budget[c]:
            chosen.append(max((i for i in range(4) if i not in chosen),key=lambda i:(min(distances[c][j][i] for j in chosen)*relevance[c][i],-i)))
        expected.extend(c*4+i for i in chosen)
    idx,_,debug=stage1_indices(torch.tensor(cameras).reshape(1,12,3),torch.tensor(question)[None],torch.ones(1,2,dtype=torch.bool),keep=7,num_views=3)
    assert idx.tolist()==[sorted(expected)]
    torch.testing.assert_close(debug['stage1_dra_weights'],torch.tensor([shares]))
    torch.testing.assert_close(debug['relevance'],torch.tensor([relevance]))


def test_stage2_normalization_and_uneven_capacity_scalar_oracle():
    scores=torch.tensor([[.1,.7,.9,.4,.2,.6,.3,.8]],dtype=torch.float16)
    cams=torch.tensor([[0,0,1,1,1,2,2,2]])
    idx,_,debug=stage2_indices(scores,cams,keep=6,num_views=3)
    means=torch.tensor([[scores[0,:2].mean(),scores[0,2:5].mean(),scores[0,5:].mean()]],dtype=torch.float16)
    z=(means-means.max(1,keepdim=True).values)/(means.max()-means.min()+1e-5)
    shares=z.exp()/(z.exp().sum(1,keepdim=True)+1e-8)
    torch.testing.assert_close(debug['stage2_dra_weights'],shares,rtol=0,atol=0)
    budget=scalar_budget((torch.tensor([2.,3.,3.])*(1+shares[0]-torch.tensor([2.,3.,3.])/8)).tolist(),[2,3,3],6)
    expected=[]
    for c in range(3):
        candidates=[i for i in range(8) if cams[0,i]==c]
        expected.extend(sorted(candidates,key=lambda i:(-float(scores[0,i]),i))[:budget[c]])
    assert idx.tolist()==[sorted(expected)]


def test_fp16_nonfinite_intermediates_raise_without_promotion():
    # eps=1e-12 underflows in FP16: upstream zero-vector normalization is invalid.
    with pytest.raises(FloatingPointError):
        stage1_indices(torch.zeros(1,12,2,dtype=torch.float16),torch.ones(1,1,2,dtype=torch.float16),torch.ones(1,1,dtype=torch.bool),keep=6)
    with pytest.raises(FloatingPointError):
        variation_indices(torch.full((1,2,1),-65504.,dtype=torch.float16),torch.full((1,2,1),65504.,dtype=torch.float16),torch.tensor([[0,1]]),keep=1)

def test_stage2_budget_weight_arithmetic_keeps_half_one_plus_share():
    scores=torch.arange(24,dtype=torch.float16).reshape(1,24)/24
    cams=torch.arange(6).repeat_interleave(4)[None]
    _,_,debug=stage2_indices(scores,cams,keep=12)
    counts=torch.full((1,6),4,dtype=torch.float32)
    expected=counts*(1+debug['stage2_dra_weights']-counts/24)
    torch.testing.assert_close(debug['weights'],expected,rtol=0,atol=0)


def test_stage1_relevance_uses_half_mean_of_valid_questions():
    torch.manual_seed(12)
    v=torch.randn(2,24,8,dtype=torch.float16)
    q=torch.randn(2,5,8,dtype=torch.float16)
    mask=torch.tensor([[True,True,True,False,False],[True,False,True,True,True]])
    _,_,debug=stage1_indices(v,q,mask,keep=12)
    probabilities=torch.einsum('bvnd,bqd->bvnq',v.reshape(2,6,4,8),q).softmax(2)
    expected=torch.stack([probabilities[b,...,mask[b]].mean(-1) for b in range(2)])
    torch.testing.assert_close(debug['relevance'],expected,rtol=0,atol=0)
