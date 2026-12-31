"""Original 2L/256 E1 weights, with variable visual sequence length and source geometry."""
import torch
from internvl_router_reg.model import CurveRouter


class TokenRouter(CurveRouter):
    def forward(self, visual, question, mask):
        tokens,cameras,region_weights = visual
        if tokens.ndim!=3 or tokens.shape[2]!=2048 or cameras.shape!=tokens.shape[:2] or region_weights.shape!=(*tokens.shape[:2],16):
            raise ValueError('Invalid compressed visual inputs/geometry')
        b = len(tokens)
        v = self.visual_proj(self.visual_norm(tokens.float()))
        with torch.autocast(device_type=tokens.device.type,enabled=False):
            cell = region_weights.float()@self.cell.weight.float()
        v = v+self.camera(cameras)+cell+self.kind.weight[1]
        q = self.question_proj(self.question_norm(question.float()))
        q = q+self.position.weight[:question.shape[1]]+self.kind.weight[2]
        cls = (self.cls+self.kind.weight[0]).expand(b,-1,-1)
        x = torch.cat((cls,v,q),1)
        attend = torch.cat((torch.ones(b,1+tokens.shape[1],dtype=torch.bool,device=mask.device),mask.bool()),1)
        for block in self.blocks:
            x = block(x,attend)
        return self.head(x[:,0])


def make_model(mode, max_question):
    if mode!='E1':
        raise ValueError('Only joint E1-style routers are supported')
    return TokenRouter(cells=16,max_question=max_question)


def selfcheck():
    from .selection import pool_plan,selected_geometry
    import numpy as np
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = make_model('E1',119).cuda().eval()
    assert sum(p.numel() for p in model.parameters())==2166023
    q = torch.randn(2,5,2048,device='cuda')
    mask = torch.ones(2,5,dtype=torch.bool,device='cuda')
    checks = []
    for count in (9,32,64,96,128):
        indices = np.tile(np.arange(count),(2,1))
        cam,weights = selected_geometry(indices)
        tokens = torch.randn(2,count,2048,device='cuda')
        geometry = (tokens,torch.tensor(cam,device='cuda'),torch.tensor(weights,device='cuda'))
        z = model(geometry,q,mask)
        assert z.shape==(2,7) and torch.isfinite(z).all()
        z.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        model.zero_grad(set_to_none=True)
        checks.append(dict(visual_tokens=count,shape=list(z.shape),finite_backward=True))
    _,cam,weights = pool_plan(96)
    tokens = torch.randn(2,96,2048,device='cuda')
    geometry = (tokens,torch.tensor(np.tile(cam,(2,1)),device='cuda'),
                torch.tensor(np.tile(weights,(2,1,1)),device='cuda'))
    original = CurveRouter(cells=16,max_question=119).cuda().eval()
    original.load_state_dict(model.state_dict(),strict=True)
    with torch.inference_mode():
        torch.testing.assert_close(model(geometry,q,mask),original(tokens.reshape(2,6,16,2048),q,mask),atol=1e-6,rtol=1e-5)
    del original,model
    torch.cuda.empty_cache()
    return checks
