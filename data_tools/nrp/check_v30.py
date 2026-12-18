"""V30 offline CPU checks. Only synthetic inputs, no weights or data files."""
import torch
from universal_v8 import Universal as V8
from universal_v30 import ARMS, Universal, aggregate


def reference(q,v,peak,arm):
    """Enumerate directed edges by destination, without unfold or padding."""
    b,c,h,w=q.shape
    locations=[(r,s) for r in range(h) for s in range(w)]
    result=[]
    for distances in ((1,),(2,3)):
        messages=[]
        for r,s in locations:
            src=[(i,j) for i,j in locations if max(abs(r-i),abs(s-j)) in distances]
            if arm=="node" or not src:
                messages.append(v[:,:,r,s])
                continue
            rows,cols=zip(*src)
            values=v[:,:,rows,cols]
            # Positive factors instead of additive logits and a softmax.
            weight=torch.ones_like(values[:,:1])
            if arm in ("content","coupled"):
                to=q[:,:,r,s,None]
                cosine=torch.nn.functional.cosine_similarity(to,values,dim=1)
                weight=weight*(4*cosine[:,None]).exp()
            if arm in ("source","coupled"):
                weight=weight*(.01+peak[:,:,rows,cols])
            messages.append((values*weight).sum(2)/weight.sum(2))
        result.append(torch.stack(messages,-1).view(b,c,h,w))
    return tuple(result)


def op_checks():
    # Include degenerate maps. A fallback is also required when only one
    # destination in a shell lacks neighbors, e.g. the center of a 3x3 map.
    for h,w in ((1,1),(1,2),(3,3),(7,9)):
        q=torch.randn(2,5,h,w,requires_grad=True)
        v=torch.randn_like(q,requires_grad=True)
        p=torch.rand(2,1,h,w,requires_grad=True)
        up=torch.randn(2,2,5,h,w)
        for arm in ARMS:
            got=torch.stack(aggregate(q,v,p,arm))
            want=torch.stack(reference(q,v,p,arm))
            torch.testing.assert_close(got,want,rtol=2e-5,atol=2e-6)
            # Compare vector-Jacobian products too, so detach or a reversed
            # sender/receiver gradient cannot pass only via a correct forward.
            def gradients(x):
                grads=torch.autograd.grad(x,(q,v,p),up,allow_unused=True)
                return [torch.zeros_like(t) if g is None else g
                        for t,g in zip((q,v,p),grads)]
            for g,expected in zip(gradients(got),gradients(want)):
                torch.testing.assert_close(g,expected,rtol=2e-4,atol=2e-5)
            if (h,w)!=(7,9):
                continue
            with torch.no_grad():
                for rot in range(4):
                    for flip in (False,True):
                        def move(x):
                            return torch.rot90(x.flip(-1) if flip else x,rot,(-2,-1))
                        y=torch.stack(aggregate(move(q),move(v),move(p),arm))
                        torch.testing.assert_close(y,move(got),rtol=2e-5,atol=2e-6)
    # Three near and twelve far senders at the corner. Center, radius four
    # and padding must be excluded. Zero queries exercise cosine safety.
    q=torch.zeros(1,4,5,6)
    v=q.clone()
    v[0,range(4),range(4),[0,1,3,4]]=1
    p=torch.zeros_like(q[:,:1])
    for arm in ARMS:
        if arm=="node":
            continue
        near,far=aggregate(q,v,p,arm)
        torch.testing.assert_close(near[0,:,0,0],torch.tensor([0.,1/3,0.,0.]))
        torch.testing.assert_close(far[0,:,0,0],torch.tensor([0.,0.,1/12,0.]))
        assert torch.isfinite(near).all() and torch.isfinite(far).all()


@torch.no_grad()
def routing_check(m,arm):
    # Inspect the values actually reaching fusion. An aggregate unit test
    # alone would miss a swapped AF and BA, or average in place of peak.
    latent=torch.randn(2,24,20,28)
    terrain=torch.rand(2,3,20,28)
    p=torch.rand(2,2,20,28)
    peak=p[:,0:1].reshape(2,1,5,4,7,4).amax((3,5))
    tapped={}
    def save(name):
        def hook(module,args,result):
            tapped[name]=result if name=="project" else args[0]
        return hook
    hooks=[getattr(m.transfer,name).register_forward_hook(save(name))
           for name in ("project","fuse")]
    try:
        y=m.transfer(latent,p,terrain)
        assert torch.equal(y,torch.zeros_like(latent))
        q,v=tapped["project"].float().chunk(2,1)
        expected=torch.cat((q,v,*reference(q,v,peak,arm)),1)
        torch.testing.assert_close(tapped["fuse"],expected,rtol=2e-5,atol=2e-6)
    finally:
        for hook in hooks:
            hook.remove()


def model_checks():
    for seed in (42,43,45):
        torch.manual_seed(seed)
        base=V8("message")
        models={}
        for arm in ARMS:
            torch.manual_seed(seed)
            model=models[arm]=Universal(arm)
            assert all(t.requires_grad for t in model.parameters())
            weights=model.state_dict()
            for k,x in base.state_dict().items():
                assert torch.equal(weights[k],x),k
            shared=models["node"].state_dict()
            assert weights.keys()==shared.keys()
            assert all(torch.equal(x,shared[k]) for k,x in weights.items())
        assert len({sum(t.numel() for t in m.parameters()) for m in models.values()})==1
        if seed!=42:
            continue
        for arm,m in models.items():
            routing_check(m,arm)
        terrain=torch.rand(2,3,32,40)
        for days in (10,8,5,3,2,1):
            x=torch.rand(2,days,8,32,40)
            base.zero_grad(set_to_none=True)
            y=base(x,terrain)
            assert y.shape==(2,7,32,40) and torch.isfinite(y).all()
            up=torch.randn_like(y)
            y.backward(up)
            for arm,m in models.items():
                m.zero_grad(set_to_none=True)
                z=m(x,terrain)
                assert torch.equal(z,y), (arm,days)
                z.backward(up)
                params=dict(m.named_parameters())
                for k,t in base.named_parameters():
                    torch.testing.assert_close(params[k].grad,t.grad,rtol=0,atol=0)
        # One step restricted to the added weights. Verify the only immediate
        # change is to growth, then check all upstream gradient paths open.
        for arm,m in models.items():
            m.zero_grad(set_to_none=True)
            first=m(x,terrain)
            first[:,2:].square().mean().backward()
            with torch.no_grad():
                for t in m.transfer.parameters():
                    assert t.grad is not None and torch.isfinite(t.grad).all()
                    t.add_(t.grad,alpha=-.1)
            m.zero_grad(set_to_none=True)
            second=m(x,terrain)
            assert torch.equal(first[:,:2],second[:,:2])
            assert not torch.equal(first[:,2:],second[:,2:])
            second[:,2:].square().mean().backward()
            for k,t in m.named_parameters():
                assert t.grad is not None and torch.isfinite(t.grad).all(),(arm,k)
                if k.startswith(("transfer.","af.","ba.")):
                    assert t.grad.abs().sum()>0,(arm,k)
            # Isolate the new route from V8's existing AF/BA state pathway.
            p=torch.rand(2,2,32,40,requires_grad=True)
            latent=torch.randn(2,24,32,40,requires_grad=True)
            delta=m.transfer(latent,p,terrain)
            assert delta.shape==latent.shape and torch.isfinite(delta).all()
            dl,dp=torch.autograd.grad(delta.square().sum(),(latent,p))
            assert torch.isfinite(dl).all() and dl.abs().sum()>0
            assert torch.isfinite(dp).all() and (dp.abs().sum((0,2,3))>0).all()
            # A land-cover class is categorical. Its internal agreement
            # must survive renumbering, rotations and reflections. Exercise
            # the transfer block only, after its zero projection was updated.
            with torch.no_grad():
                land=terrain.clone()
                land[:,2]=torch.randint(0,4,land[:,2].shape).float()
                other=land.clone()
                other[:,2]=torch.tensor([7.,4.,0.,9.])[land[:,2].long()]
                output=m.transfer(latent,p,land)
                assert torch.equal(output,m.transfer(latent,p,other))
                assert not torch.equal(output,m.transfer(latent,p,terrain))
                for rot in range(4):
                    for flip in (False,True):
                        def move(t):
                            return torch.rot90(t.flip(-1) if flip else t,rot,(-2,-1))
                        out=m.transfer(move(latent),move(p),move(land))
                        torch.testing.assert_close(out,move(output),atol=1e-7,rtol=1e-4)


def check():
    assert __debug__ and list(ARMS)==["node","uniform","source","content","coupled"]
    threads=torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3001)
            op_checks()
            model_checks()
    finally:
        torch.set_num_threads(threads)
    print("V30 synthetic CPU checks passed: shell enumeration and gradients, D4, boundaries, "
          "15 matched initializations, six V8 forward/backward matches per arm and two-step transfer.")


if __name__=="__main__":
    check()
