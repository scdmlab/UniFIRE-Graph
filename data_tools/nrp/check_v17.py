"""Operator checks before submitting the stationary graph factorial."""
import torch
from universal_v16 import propagate as previous
from universal_v17 import propagate, Universal

def check():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    shape=(2,1,9,11)
    h=torch.rand(2,4,9,11)
    src=torch.rand(*shape)
    topo=torch.rand(2,3,9,11)
    burn=torch.rand(*shape)
    eq=torch.testing.assert_close
    def run(k,t=topo,b=burn):
        return propagate(src,h,t,b,k)
    eq(previous(src,h,topo,burn,"static"),run("static"))
    eq(run("static",0*topo),run("burn"))
    eq(run("static",b=0*burn),run("terrain"))
    eq(run("static",0*topo,0*burn),run("distance"))
    assert not torch.allclose(run("distance"),run("burn"))
    assert not torch.allclose(run("distance"),run("terrain"))
    for name in ("distance","burn","terrain","static"):
        x=run(name)
        eq(x.sum((-2,-1)),src.sum((-2,-1)).expand(-1,5))
        eq(x,propagate(src,h[:,:1],topo,burn,name))
        for i in range(8):
            def d4(a):
                r=a.rot90(i%4,(-2,-1))
                return r.flip(-1) if i>=4 else r
            eq(d4(x),propagate(*map(d4,(src,h,topo,burn)),name))
    model=Universal("static")
    img=torch.rand(2,5,8,32,40)
    land=torch.rand(2,3,32,40)
    with torch.no_grad():
        model.residual.mix[-1].weight.normal_(0,.3)
        y=model.base(img,land)
        pred=model(img,land)
        assert torch.equal(y[:,:3],pred[:,:3]) and (pred[:,3:]-y[:,3:]).abs().max()>.01
    print("Passed: matched V16, full factorial, conservation, history independence of routing, D4, D1 identity after perturbation.")

if __name__=="__main__":
    check()
