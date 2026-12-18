"""V18 operator tests for frozen forecast prefix, degeneracy, support loss and geometry."""
import torch
from universal_v17 import propagate as prior
from universal_v18 import occupancy, propagate, Universal


def check():
    torch.manual_seed(45)
    torch.set_num_threads(2)
    p=torch.rand(2,7,36,44)
    occ=occupancy(p)
    eq=torch.testing.assert_close
    assert (occ[:,1:]>=occ[:,:-1]-1.e-6).all()
    # Dk occupancy may not use the k-th predicted increment or any later one.
    for k in range(1,6):
        other=p.clone()
        other[:,1+k:]=1-p[:,1+k:]
        eq(occupancy(other)[:,:k],occ[:,:k])
    src=torch.rand(2,1,9,11)
    one=occ[:,:1].expand_as(occ)
    for k in ("node","uniform","burn"):
        old=prior(src,src,torch.rand(2,3,9,11),torch.nn.functional.avg_pool2d(p[:,1:2],4),k)
        eq(propagate(src,occ,k),old,atol=3e-6,rtol=3e-6)
    for k1,k2 in (("burn","update"),("absorb","both")):
        eq(propagate(src,one,k1),propagate(src,one,k2))
        eq(propagate(src,occ,k1)[:,:1],propagate(src,occ,k2)[:,:1])
    for k in ("burn","update","absorb","both"):
        flow=propagate(src,occ,k)
        total=flow.sum((-2,-1))
        if k in ("burn","update"):
            eq(total,src.sum((-2,-1)).expand_as(total))
        else:
            assert not propagate(src,torch.ones_like(occ),k).any()
            assert (total[:,1:]<=total[:,:-1]+1.e-5).all()
        for i in range(8):
            def d4(t):
                u=t.rot90(i%4,(-2,-1))
                return u.flip(-1) if i>=4 else u
            eq(propagate(d4(src),d4(occ),k),d4(flow))
        s=torch.zeros_like(src)
        s[...,0,0]=1
        z=propagate(s,occ,k)
        assert not z[...,6:,:].any() and not z[...,:,6:].any()
    model=Universal("both")
    x,z=torch.rand(2,3,8,32,40),torch.rand(2,3,32,40)
    with torch.no_grad():
        model.residual.mix[-1].weight.normal_(0,.3)
        base=model.base(x,z)
        out=model(x,z)
        assert torch.equal(out[:,:3],base[:,:3]) and (out[:,3:]-base[:,3:]).abs().max()>.01
    print("Passed V17 controls, predicted prefix, static degeneracy, D4, boundaries, mass bounds and AF/BA/D1 identity.")


if __name__=="__main__":
    check()
