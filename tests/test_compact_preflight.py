import pytest


def test_preflight_is_gpu_gated():
    from internvl_compact_checks.preflight import numerical_preflight
    import torch
    if torch.cuda.is_available():pytest.skip('CPU guard test')
    with pytest.raises(RuntimeError,match='CUDA'):
        numerical_preflight(None,None,[],[],8)


def test_attention_backend_requires_efficient_kernel():
    from internvl_compact_checks.preflight import efficient_kernel_names
    with pytest.raises(RuntimeError,match='efficient'):
        efficient_kernel_names(['aten::_scaled_dot_product_attention_math'])
    assert efficient_kernel_names(['aten::_scaled_dot_product_efficient_attention'])



def test_predecessor_logits_uses_decoder_and_selected_positions():
    import types
    import torch
    from internvl_compact_checks.preflight import predecessor_logits
    head=torch.nn.Linear(3,7,bias=False);seen=[]
    head.register_forward_pre_hook(lambda module,args:seen.append(args[0].shape))
    class Model:
        model=staticmethod(lambda **kw:types.SimpleNamespace(last_hidden_state=kw['inputs_embeds']))
        output=head
        def __call__(self,*a,**k):raise AssertionError('outer head forbidden')
    h=torch.arange(18,dtype=torch.float32).reshape(1,6,3)
    batch=dict(inputs_embeds=h,attention_mask=torch.ones(1,6,dtype=torch.long),content_labels=torch.tensor([[-100,-100,2,-100,4,5]]))
    result=predecessor_logits(Model(),batch,chunk_size=2)
    torch.testing.assert_close(result[0],head(h[0,[1,3,4]]).detach())
    assert seen[:2]==[torch.Size([2,3]),torch.Size([1,3])]
