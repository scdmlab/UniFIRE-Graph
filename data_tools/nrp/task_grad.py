"""Local derivative diagnostic at fixed V8 checkpoints. No optimizer or updates."""
import argparse
import hashlib
import json
import time
import torch
from torch.nn import functional as F
from fixed_state_cpu import DEST,DATA,SEEDS,DAYS,V8_DIR,HERE,V8,load,read,get
from loss_v2 import _dice,_arrival,objective


def stats(a,b):
    assert a.shape==b.shape
    a,b=a.detach().ravel().double(),b.detach().ravel().double()
    z=torch.stack([a@b,a.norm(),b.norm()])
    assert torch.isfinite(z).all()
    return z.tolist()


def inspect(model,x,t,y,valid,future,fv,epoch):
    nodes={}
    def store(name):
        def hook(module,args,result):
            assert name not in nodes
            if name=="shared":
                result=result.detach().requires_grad_(True)
            nodes[name]=args[0] if name=="state" else result
            return result
        return hook
    handles=[m.register_forward_hook(store(name)) for name,m in
             [("shared",model.decode1),("af",model.af),("ba",model.ba),("state",model.state)]]
    try:
        z=model(x,t)
    finally:
        for h in handles:
            h.remove()
    u,a,b,q=[nodes[k] for k in ("shared","af","ba","state")]
    assert all(w.requires_grad for w in (u,a,b,q))
    p=z.sigmoid()
    assert torch.equal(z[:,:2],torch.cat((a,b),1))
    assert torch.equal(q[:,:2],p[:,:2]) and torch.equal(q[:,2:],F.max_pool2d(p[:,:2],9,1,4))
    ce=(F.binary_cross_entropy_with_logits(z,y,reduction="none")*valid).sum((0,2,3))
    ch=(_dice(p,y,valid)+ce/valid.sum((0,2,3)).clamp_min(1))/2
    af,ba,ff=ch[0]/3,ch[1]/3,ch[2:].mean()/3
    reg=max(0.,min(1.,(epoch-2)/4))*_arrival(p,y,valid,future,fv)
    obj=objective(z,y,valid,future,fv,None,"bce_dice","arrival",epoch)
    torch.testing.assert_close(af+ba+ff+reg,obj,rtol=1e-6,atol=1e-7)
    grad=torch.autograd.grad
    ua,aa=grad(af,(u,a),retain_graph=True)
    ub,bb=grad(ba,(u,b),retain_graph=True)
    uf,fa,fb,gq=grad(ff,(u,a,b,q),retain_graph=True)
    ra,rb=grad(reg,(a,b),retain_graph=True)
    ca,cb=grad(q[:,:2],(a,b),gq[:,:2],retain_graph=True)
    na,nb=grad(q[:,2:],(a,b),gq[:,2:],retain_graph=True)
    # The FF loss has no other route to either classifier output.
    torch.testing.assert_close(fa,ca+na,rtol=2e-5,atol=1e-10)
    torch.testing.assert_close(fb,cb+nb,rtol=2e-5,atol=1e-10)
    da,db=grad(obj,(a,b))
    torch.testing.assert_close(da,aa+fa+ra,rtol=4e-5,atol=5e-10)
    torch.testing.assert_close(db,bb+fb+rb,rtol=4e-5,atol=5e-10)
    return dict(shared_af_ba=stats(ua,ub),shared_af_ff=stats(ua,uf),shared_ba_ff=stats(ub,uf),
                af_self_ff=stats(aa,fa),ba_self_ff=stats(bb,fb),
                af_self_near=stats(aa,na),ba_self_near=stats(bb,nb),
                af_center_near=stats(ca,na),ba_center_near=stats(cb,nb),
                af_self_arrival=stats(aa,ra),ba_self_arrival=stats(bb,rb))


def targets(labels):
    active,ba,valid=labels.bool().unbind(1)
    growth=ba[1:]&~ba[:-1]
    y=torch.cat([active[:1],ba[:1],growth])
    ok=torch.cat([valid[:1],valid[:1],valid[1:]&valid[:-1]])
    return tuple(v[None].float() for v in (y,ok,ba[1:],valid[1:]))


def test():
    torch.manual_seed(103)
    model=V8("message").eval().requires_grad_(False)
    for d in DAYS:
        x=torch.rand(1,d,8,32,40)
        t=torch.rand(1,3,32,40)
        labels=torch.rand(6,3,32,40)>.5
        labels[:,1]=labels[:,1].cummax(0).values
        assert not any(z.requires_grad for z in model.parameters())
        for epoch in (2,4,20):
            m=inspect(model,x,t,*targets(labels),epoch)
            assert len(m)==11
            assert all(max(abs(z[0])-z[1]*z[2],0)<1e-12 for z in m.values())
            for k in ("af","ba"):
                assert (m[k+"_self_arrival"][-1]==0)==(epoch==2)
                assert m[k+"_self_near"][-1]>0
        assert not model.state._forward_hooks and all(z.grad is None for z in model.parameters())
    print("Synthetic derivative identities passed at all lengths and three loss stages.",flush=True)


def run():
    f=DEST/"task_grad.json"
    assert not f.exists()
    plan=read(V8_DIR/"plan.json")
    assert hashlib.sha256((HERE/"loss_v2.py").read_bytes()).hexdigest()==plan["files"]["loss_v2.py"]
    train=read(DATA/"manifest.json")["train"]
    assert len(train)==40 and sum(map(len,train.values()))==419
    models={s:load(s) for s in SEEDS}
    for m,_,_ in models.values():
        m.requires_grad_(False)
    rows=[]
    tic=time.monotonic()
    for e,events in sorted(train.items()):
        im,t,y,a=map(torch.from_numpy,get(e,"image","static","label","anchors"))
        assert a.tolist()==events and events==sorted(set(events))
        i=events[(len(events)-1)//2]
        task=targets(y[i:i+6])
        support=(task[0]*task[1]).sum((0,2,3)).long().tolist()
        for d in DAYS:
            x=im[None,i+1-d:i+1].float().contiguous()
            assert x.shape==(1,d,8,256,256)
            for s,(model,refs,digest) in models.items():
                epoch=refs[d]["epoch"]
                metrics=inspect(model,x,t[None],*task,epoch)
                rows.append(dict(event=e,seed=s,days=d,anchor=i,epoch=epoch,digest=digest,
                                 positive=support,metrics=metrics))
        if len(rows)%90==0 or len(rows)==18:
            print(len(rows),"/720 fixed training-window gradients",round(time.monotonic()-tic,1),"s",flush=True)
    assert len(rows)==720 and all(z.grad is None for m,_,_ in models.values() for z in m.parameters())
    tmp=f.with_suffix(".json.tmp")
    tmp.write_bytes(json.dumps(rows,allow_nan=False).encode("utf8"))
    tmp.replace(f)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    assert __debug__
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    test()
    if not args.self_test:
        run()
