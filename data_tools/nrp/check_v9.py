"""GPU smoke test for V9 ablations using synthetic inputs and V8 weights."""
import torch
from universal_v9 import Universal, V8, rings, focus_loss
from loss_v2 import objective


def check():
    torch.manual_seed(42)
    base = V8("message").cuda().eval()
    a = torch.ones(1, 3, 40, 40, device="cuda")
    assert torch.equal(rings(a), a.repeat(1, 4, 1, 1))
    a.zero_()
    a[:, :, 20, 20] = 1.
    assert not rings(a)[..., 20, 20].any()
    x = torch.randn(1,10,8,64,64,device="cuda")
    t = torch.randn(1,3,64,64,device="cuda")
    for name in ("tune","detail","reach","both","focus"):
        model = Universal(name,base.state_dict()).cuda()
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad))
        for length in (1,2,3,5,8,10):
            inp = x[:, -length:]
            with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                ref = base(inp,t)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out = model(inp,t)
            assert torch.equal(out,ref)
            y = torch.rand_like(out.float()).gt(.97).float()
            v = torch.ones_like(y) if length>1 else torch.zeros_like(y)
            loss = objective(out,y,v,y[:,2:],v[:,2:],None,"bce_dice","arrival",41)
            if name=="focus":
                loss += focus_loss(out,y,v)
            opt.zero_grad()
            if length==10:
                grad, = torch.autograd.grad(out[:,2:].float().mean(),model.af[-1].weight,retain_graph=True)
                assert grad.abs().sum()>0
            loss.backward()
            norms = torch.stack([p.grad.float().norm() for p in model.parameters() if p.requires_grad])
            assert torch.isfinite(norms).all()
        opt.step()
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
            new = model(inp,t)
        assert torch.equal(new[:,1],ref[:,1])
        assert not torch.equal(new[:,0],ref[:,0]) and not torch.equal(new[:,2:],ref[:,2:])
        print("PASS",name, sum(p.numel() for p in model.parameters() if p.requires_grad))


if __name__=="__main__":
    check()

