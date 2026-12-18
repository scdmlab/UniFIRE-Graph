"""V32 forward and input derivative identity checks on synthetic CPU inputs."""
import torch
from universal_v32 import V8,Universal,MODES,route
from loss_v2 import objective


def check():
    assert __debug__
    torch.set_num_threads(2)
    torch.manual_seed(32)
    x=torch.randn(2,4,5,6,requires_grad=True)
    up=torch.randn_like(x)
    for k,(sa,sb) in MODES.items():
        result=route(x,k)
        assert torch.equal(result,x)
        if sa and sb:
            assert not result.requires_grad
        else:
            g,=torch.autograd.grad(result,x,up)
            assert torch.equal(g,up*up.new_tensor([not sa,not sb]*2)[None,:,None,None])
    for s in (42,43,45):
        torch.manual_seed(s)
        base=V8("message")
        nets={}
        for k in MODES:
            torch.manual_seed(s)
            m=nets[k]=Universal(k)
            assert list(m.state_dict())==list(base.state_dict())
            assert all(torch.equal(a,b) for a,b in zip(base.parameters(),m.parameters(),strict=True))
        for d in (10,8,5,3,2,1):
            x,t=torch.rand(1,d,8,32,40),torch.rand(1,3,32,40)
            y=(torch.rand(1,7,32,40)>.85).float()
            valid=torch.ones_like(y)
            future=y[:,1:].cumsum(1)[:,1:].clamp_max(1)
            def derivatives(m):
                z=m(x,t)
                # direct, growth-only, and full arrival-supervised derivatives
                vals=[z[:,:2].square().mean(),z[:,2:].square().mean(),
                      objective(z,y,valid,future,valid[:,2:],None,"bce_dice","arrival",20)]
                out=[]
                for loss in vals:
                    m.zero_grad(set_to_none=True)
                    loss.backward(retain_graph=True)
                    grads={k:a.grad.clone() for k,a in m.named_parameters()}
                    assert all(torch.isfinite(v).all() for v in grads.values())
                    out.append(grads)
                return z.detach(),out
            orig,expected=derivatives(base)
            for k,(sa,sb) in MODES.items():
                got,grads=derivatives(nets[k])
                assert torch.equal(got,orig)
                for key in expected[0]:
                    assert torch.equal(grads[0][key],expected[0][key])
                    if k=="linked" or key.startswith(("state.","front.","front_features.")):
                        for g,e in zip(grads,expected):
                            assert torch.equal(g[key],e[key])
                for prefix,stop in (("af.",sa),("ba.",sb)):
                    g=sum(w.abs().sum() for name,w in grads[1].items() if name.startswith(prefix))
                    assert bool(g==0)==stop
                    assert sum(w.abs().sum() for name,w in grads[2].items() if name.startswith(prefix))>0
                assert grads[1]["state.weight"].abs().sum()>0
                assert grads[1]["decode1.0.0.weight"].abs().sum()>0
    print("V32: 3 seeds x 6 lengths, matched V8 forward and linked gradients, isolated AF/BA "
          "gradient stops, direct and shared gradients, arrival and trainable growth path passed.")


if __name__=="__main__":
    check()
