"""Deterministic operator checks independent of the evaluation fires."""
import torch
from universal_v15 import headings
from universal_v16 import propagate


def main():
    torch.set_num_threads(2)
    source=torch.zeros(1,1,15,17)
    source[0,0,7,8]=1
    xs=torch.zeros(1,2,15,17)
    xs[0,0,7,7]=1
    xs[:,1:]=source
    top=torch.zeros(1,3,15,17)
    ba=source*0
    assert headings(xs)[0,:,7,8].argmax().item()==5
    values={}
    for k in ("motion","reverse","static"):
        x=propagate(source,xs,top,ba,k)
        torch.testing.assert_close(x.sum((-2,-1)),torch.ones((1,5)))
        values[k]=(x*torch.arange(-8,9)).sum((-2,-1))
        for i in range(8):
            def remap(t):
                y=t.rot90(i%4,(-2,-1))
                return y.flip(-1) if i>=4 else y
            torch.testing.assert_close(remap(x),propagate(*map(remap,(source,xs,top,ba)),k))
        with_one=propagate(source,xs[:,1:],top,ba,k)
        torch.testing.assert_close(with_one,propagate(source,xs,top,ba,"static"))
    assert (values["motion"]>0).all() and (values["reverse"]<0).all()
    torch.testing.assert_close(values["motion"],-values["reverse"])
    torch.testing.assert_close(values["static"],values["static"]*0)
    source.zero_()
    source[0,0,0,0]=1
    x=propagate(source,xs,top,ba,"motion")
    assert not x[...,6:,:].any() and not x[...,:,6:].any()
    torch.testing.assert_close(x.sum((-2,-1)),torch.ones((1,5)))
    print("Motion / reverse / static centroid shifts in patch units")
    for k,v in values.items():
        print(k,v)
    print("Passed: direction, conservation, D4, T=1 symmetry, no wrap.")


if __name__=="__main__":
    main()
