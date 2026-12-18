"""Independent daily edge oracle and V8 initialization / derivative checks."""
import inspect
import torch
from torch.nn import functional as F
from universal_v33 import V8,Universal,ARMS,weights,neighbors,Daily,OriginalDaily


def edges():
    for h,w in [(1,1),(2,3),(5,4)]:
        z,s,l,f,m,d=torch.rand(6,1,1,h,w).unbind(0)
        l=(l*4).floor()
        v=torch.randn(1,3,h,w)
        for k in (*ARMS,"message"):
            a=weights(z,s,l,f,m,d,k)
            y=(a*neighbors(v)).sum(2)
            assert torch.isfinite(a).all()
            torch.testing.assert_close(a.sum(2),torch.ones_like(z))
            if k=="uniform":
                torch.testing.assert_close(y,F.avg_pool2d(v,3,1,1,count_include_pad=False))
            if k in ("thermal","uniform"):
                assert torch.equal(a,weights(1-z,1-s,torch.zeros_like(l),f,m,d,k))
            if k in ("terrain","uniform"):
                assert torch.equal(a,weights(z,s,l,1-f,1-m,1-d,k))
            # Compare all edge coefficients with a loop over sender coordinates.
            expected=torch.zeros_like(a)
            for i in range(h):
                for j in range(w):
                    uv,idx=[],[]
                    for u in range(max(0,i-1),min(h,i+2)):
                        for v0 in range(max(0,j-1),min(w,j+2)):
                            p,q=(0,0,i,j),(0,0,u,v0)
                            val=0.
                            if k in ("thermal","message"):
                                val+=float(2*f[q]+m[q]+d[q])
                            if k in ("terrain","message"):
                                dz=float(z[p]-z[q])
                                val+=2*dz-8*abs(dz)-abs(float(s[p]-s[q]))-.5*int(l[p]!=l[q])
                            uv.append(val)
                            idx.append(3*(u-i+1)+v0-j+1)
                    expected[0,0,idx,i,j]=torch.tensor(uv).softmax(0)
            torch.testing.assert_close(a,expected,atol=1e-6,rtol=1e-6)
            # This applies to the patch operator, not nearest-neighbor land subsampling.
            for angle in range(4):
                for flip in (0,1):
                    def turn(x):
                        return torch.rot90(x.flip(-1) if flip else x,angle,(-2,-1))
                    alt=weights(*map(turn,(z,s,l,f,m,d)),k)
                    torch.testing.assert_close(turn(y),(alt*neighbors(turn(v))).sum(2))


def check():
    assert __debug__
    torch.set_num_threads(2)
    torch.manual_seed(33)
    edges()
    assert Universal.forward is V8.forward
    assert (inspect.getsource(Daily.forward).split("if self.send:")[0]==
            inspect.getsource(OriginalDaily.forward).split("if self.send:")[0])
    for s in (42,43,45):
        torch.manual_seed(s)
        base=V8("message")
        point=V8("point")
        models={}
        for k in (*ARMS,"point","message"):
            torch.manual_seed(s)
            alt=models[k]=Universal(k)
            assert list(alt.state_dict())==list(base.state_dict())
            assert sum(p.numel() for p in alt.parameters())==327971
            assert all(torch.equal(r,q) for r,q in zip(base.parameters(),alt.parameters(),strict=True))
        for d in (1,2,3,5,8,10):
            x,t=torch.rand(1,d,8,32,40),torch.rand(1,3,32,40)
            with torch.no_grad():
                ref=base(x,t)
                assert all(torch.equal(ref,net(x,t)) for net in models.values())
        torch.nn.init.normal_(base.daily.output[-1].weight,std=.02)
        for net in (*models.values(),point):
            net.load_state_dict(base.state_dict(),strict=True)
        def run(net):
            net.zero_grad(set_to_none=True)
            y=net(x,t)
            y.square().mean().backward()
            assert y.shape==(1,7,32,40)
            grads={key:q.grad.clone() for key,q in net.named_parameters()}
            assert all(torch.isfinite(g).all() for g in grads.values())
            assert grads["daily.value.0.weight"].abs().max()>0
            return y.detach(),grads
        for d in (1,2,3,5,8,10):
            x,t=torch.rand(1,d,8,32,40),torch.rand(1,3,32,40)
            out={k:run(net) for k,net in models.items()}
            for k,net in (("point",point),("message",base)):
                y,g=run(net)
                assert torch.equal(y,out[k][0])
                assert all(torch.equal(g[key],out[k][1][key]) for key in g)
            assert all(not torch.equal(out[k][0],out[l][0]) for k in out for l in out if k!=l)
    print("V33 independent edge weights, valid means, D4 on patch graph, all 18 initialization and trained-branch checks passed. Exact V8 Point and Message outputs + gradients.")


if __name__=="__main__":
    check()
