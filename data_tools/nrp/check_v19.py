"""Independent graph and AF isolation tests. Uses synthetic examples only."""
import math
import torch
from loss_v2 import objective
from universal_v19 import ARMS, Universal, reference, thermal


def scalar(i4,i5,heat,k,r):
    h,w=i4.shape[-2:]
    result=torch.empty(1,4,h,w)
    for i in range(h):
        for j in range(w):
            for c in (0,1):
                edges=[]
                if k!="node":
                    for u in (i-r,i,i+r):
                        for v in (j-r,j,j+r):
                            if not (0<=u<h and 0<=v<w) or (u,v)==(i,j):
                                continue
                            a,b=float(i4[0,c,u,v]),float(i5[0,c,u,v])
                            factor=1.
                            if k in ("cold","matched","swap"):
                                factor=.01+(1-float(heat[0,1-c if k=="swap" else c,u,v]))**2
                            if k in ("similar","matched","swap"):
                                factor*=math.exp(-min(12,10*abs(b-float(i5[0,c,i,j]))))
                            edges.append((factor,a,a-b))
                if not edges:
                    edges=[(1.,i4[0,c,i,j],i4[0,c,i,j]-i5[0,c,i,j])]
                for l in (1,2):
                    result[0,c+2*(l-1),i,j]=sum(x[0]*x[l] for x in edges)/sum(x[0] for x in edges)
    return result


def main():
    torch.set_num_threads(2)
    torch.manual_seed(46)
    fields=thermal(torch.rand(1,8,7,9))
    for k in ARMS:
        for r in (1,3,12):
            m=reference(*fields,k,r)
            torch.testing.assert_close(m,scalar(*fields,k,r),rtol=1.e-5,atol=1.e-6)
            for rotate in range(4):
                for mirror in (False,True):
                    def transform(t):
                        return torch.rot90(t.flip(-1) if mirror else t,rotate,(-2,-1))
                    out=reference(*map(transform,fields),k,r)
                    torch.testing.assert_close(out,transform(m),rtol=1.e-5,atol=1.e-6)
    z=torch.zeros(1,2,9,9)
    spike=z.clone()
    spike[0,0,4,4]=1
    for k in ARMS[1:]:
        assert reference(spike,z,spike,k,1)[0,0,4,4]==0
    assert reference(spike,z,spike,"matched",1)[0,0,4,5]<.002
    torch.testing.assert_close(reference(spike,z,spike,"swap",1)[0,0,4,5],torch.tensor(.125),
                               rtol=1.e-6,atol=1.e-8)
    assert reference(spike,spike,z,"similar",1)[0,0,4,5]<.001
    for k in ARMS:
        mod=Universal(k).train()
        x,terrain=torch.rand(2,2,8,32,40),torch.rand(2,3,32,40)
        with torch.no_grad():
            base=mod.base(x,terrain)
            mod.residual.mix[-1].weight.normal_(0,.04)
        out=mod(x,terrain)
        assert torch.equal(base[:,1:],out[:,1:]) and not torch.equal(base[:,:1],out[:,:1])
        y=(torch.rand_like(out)<.1).float()
        v=torch.ones_like(y)
        grads=[]
        for physics in ("none","arrival"):
            loss=objective(out,y,v,y[:,2:],v[:,2:],None,"bce_dice",physics,41)
            grads.append(torch.autograd.grad(loss,list(mod.residual.parameters()),retain_graph=True))
        for before,after in zip(*grads):
            assert torch.isfinite(before).all() and before.abs().sum()>0
            torch.testing.assert_close(before,after,rtol=0,atol=0)
        assert len(mod.base.af._forward_pre_hooks)==0
    print("V19 passed scalar graph, boundaries, D4, day/night swap, heat and I5 gating, AF isolation and paired gradients.")


if __name__=="__main__":
    main()
