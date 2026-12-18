"""Offline graph checks, including cropped boundaries and exact V8 initialization."""
import torch
from universal_v12 import Universal, Message, route
from launch_v12 import ARMS


def check():
    torch.set_num_threads(2)
    torch.manual_seed(77)
    # Non-square patch grid and extreme corner impulse. No opposite-edge leakage.
    value = torch.rand(2,2,9,7,8)
    args = ([torch.rand(2,2,4,7,8) for _ in range(2)]+
            [torch.rand(2,2,7,8) for _ in range(2)]+[torch.rand(2,3,7,8)])
    check_close = torch.testing.assert_close
    sent = route(value,*args,"transport")
    check_close(sent.sum((-2,-1)),value.sum((-2,-1)))
    received = route(value,*args,"affinity")
    check_close(route(torch.ones_like(value),*args,"affinity"),torch.ones_like(value))
    check_close(route(value,*args,"dual"),torch.cat((received[:,:1],sent[:,1:]),1))
    impulse = torch.zeros_like(value)
    impulse[...,0,0]=1
    for mode in ARMS:
        out = route(impulse,*args,mode)
        assert not out[...,2:,:].any() and not out[...,:,2:].any()
        # The edge operator commutes with square-grid D4 augmentation.
        for k in range(8):
            def d4(t):
                u = t.rot90(k%4,(-2,-1))
                return u.flip(-1) if k>=4 else u
            check_close(route(d4(value),*map(d4,args),mode),d4(route(value,*args,mode)))
    counts = set()
    for days in (1,2,3,5,8,10):
        torch.manual_seed(7)
        x,terrain = torch.rand(2,days,8,32,40),torch.rand(2,3,32,40)
        torch.manual_seed(42)
        base = Message("message")(x,terrain).detach()
        assert base.shape == (2,7,32,40)
        for kind in ARMS:
            torch.manual_seed(42)
            model = Universal(kind)
            counts.add(sum(p.numel() for p in model.parameters()))
            check_close(model(x,terrain),base)
            torch.nn.init.normal_(model.flow.mix[-1].weight,std=.03)
            out = model(x,terrain)
            assert torch.isfinite(out).all()
            out.mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all()
                       for p in model.flow.parameters())
    assert counts == {335723}
    print("Passed: edge conservation, dual identity, no wrap, D4, 30 initializations, gradients, parameter count.")


if __name__ == "__main__":
    check()
