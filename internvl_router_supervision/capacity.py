"""Architecture and cost helpers for the two larger E1 routers (lazy Torch imports)."""
import numpy as np


ARCHITECTURES = {
    'E1_L4_D256_H4': dict(d_in=2048, d_model=256, heads=4, ffn=512,
                         layers=4, bottleneck=64, dropout=0.1),
    'E1_L4_D384_H6': dict(d_in=2048, d_model=384, heads=6, ffn=768,
                         layers=4, bottleneck=64, dropout=0.1),
}
BASELINE_ARCH = dict(ARCHITECTURES['E1_L4_D256_H4'], layers=2)
BASELINE_NAME = 'T0_mse_baseline'


def validate_arch(arch):
    if arch not in [BASELINE_ARCH, *ARCHITECTURES.values()]:
        raise ValueError('Expected baseline or capacity-study architectures')
    return dict(arch)


def parameter_count(arch, max_question=119, cells=16):
    d, f, h, i = (arch[k] for k in ('d_model', 'ffn', 'bottleneck', 'd_in'))
    block = 4*d*d + 2*d*f + 9*d + f
    return (4*i + 2*(i*d+d) + (6+cells+max_question+3+1)*d
            + arch['layers']*block + 2*d + d*h+h + h*7+7)


def router_cost(arch, lengths):
    """Matmul FLOPs per QA, same convention as the original E1 cost report."""
    arch = validate_arch(arch)
    length = np.asarray(lengths, dtype=np.float64)
    n = length + 97
    d, f, h = (arch[k] for k in ('d_model', 'ffn', 'bottleneck'))
    return (2*(length+96)*arch['d_in']*d
            + arch['layers']*(8*n*d*d + 4*n*n*d + 4*n*d*f)
            + 2*(d*h+h*7))


def make_model(mode, max_question, arch):
    from internvl_router_reg.model import CurveRouter
    if mode != 'E1':
        raise ValueError('Capacity study supports E1 only')
    return CurveRouter(cells=16, max_question=max_question, arch=validate_arch(arch))


def selfcheck(device='cuda:0'):
    """Executed on Kaggle before training: counts, masks, gradients and state loading."""
    import torch
    from torch.nn import functional as F
    from internvl_router_crb.data import MAX_Q
    results = []
    for name, arch in ARCHITECTURES.items():
        torch.manual_seed(42)
        model = make_model('E1', MAX_Q, arch).to(device).eval()
        actual = sum(p.numel() for p in model.parameters())
        assert actual == parameter_count(arch, MAX_Q)
        assert len(model.blocks) == 4
        assert all(b.heads == arch['heads'] for b in model.blocks)
        visual = torch.randn(2, 6, 16, 2048, device=device)
        question = torch.randn(2, 5, 2048, device=device)
        mask = torch.tensor([[True, True, False, False, False], [True]*5], device=device)
        with torch.inference_mode():
            z = model(visual, question, mask)
            changed = question.clone()
            changed[0, 2:] = torch.randn_like(changed[0, 2:])*100
            torch.testing.assert_close(z, model(visual, changed, mask), atol=1e-5, rtol=1e-4)
            assert z.shape == (2, 7) and torch.isfinite(z).all()
            restored = make_model('E1', MAX_Q, arch).to(device).eval()
            restored.load_state_dict(model.state_dict(), strict=True)
            torch.testing.assert_close(z, restored(visual, question, mask), atol=0, rtol=0)
        del restored
        model.train()
        with torch.autocast('cuda', dtype=torch.float16, enabled=str(device).startswith('cuda')):
            logits = model(visual, question, mask)
        loss = F.mse_loss(logits.float().sigmoid(), torch.full((2, 7), .5, device=device))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        results.append(dict(variant=name, parameters=actual, forward_backward='passed'))
        del model, visual, question, changed, z, logits, loss
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return results
