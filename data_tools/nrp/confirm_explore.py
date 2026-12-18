"""Only for stage 3. Does not change the registered models or their training."""
from contextlib import contextmanager
import types
import torch
from torch.nn import functional as F
import numpy as np
import universal_v33 as v33
from universal_v35 import Universal
from universal_v8 import neighbors
from queue_v2 import WORK

PRIOR=[2.,1.,1.,2.,-8.,-1.,-.5]


class Explore(Universal):
    def __init__(self, arm):
        super().__init__("center")
        self.arm=arm
        if arm!="valid":
            self.beta=torch.nn.Parameter(torch.tensor(PRIOR if arm=="learned_prior" else [0.]*7))
        # Reuse the complete V33 Daily forward with a private score function.
        fn=v33.Daily.forward
        local=types.FunctionType(fn.__code__,dict(fn.__globals__,weights=self.weights))
        self.daily.forward=types.MethodType(local,self.daily)

    def weights(self,z,s,land,last,mass,mean,kind):
        fields=torch.cat((z,s,land,last,mass,mean,torch.ones_like(z)),1)
        zn,sn,ln,fire,peak,density,valid=neighbors(fields).split(1,1)
        rise=z.unsqueeze(2)-zn
        slope=(s.unsqueeze(2)-sn).abs()
        diff=(land.unsqueeze(2)!=ln).float()
        if self.arm=="valid":
            cost=8*rise.abs()+slope+.5*diff
            score=2*fire+peak+density+2*rise-cost
            score=score+(neighbors(self.fraction)+.05).log()
        else:
            score=sum(b*f for b,f in zip(self.beta,(fire,peak,density,rise,rise.abs(),slope,diff)))
        return score.masked_fill(valid==0,-torch.inf).softmax(2)

    def forward(self,x,s):
        if self.arm=="valid":
            assert s.shape[1]==4
            self.fraction=F.avg_pool2d(s[:,3:4].float(),4)
            s=s[:,:3].contiguous()
        return super().forward(x,s)


def attach_mask(data):
    # Only the latest INPUT image's finite-observation flag. No AF/BA or future data.
    arrays={}
    masks=[]
    for e,i in data.rows:
        if e not in arrays:
            arrays[e]=np.load(WORK/"events"/e/"label.npy",mmap_mode="r")
        masks.append(arrays[e][i,2])
    mask=torch.as_tensor(np.stack(masks),device="cuda")[:,None]
    batch=data.batch
    def combined(ids):
        x,s,*tail=batch(ids)
        return (x,torch.cat((s,mask[ids].to(s.dtype)),1),*tail)
    data.batch=combined


@contextmanager
def exploration(worker,arm,fit,held):
    build,opt=worker.build,worker.optimizer
    def optimizer(v,k,m):
        if arm=="valid":
            return opt(v,k,m)
        groups=[dict(params=[x for x in m.parameters() if x is not m.beta]),
                dict(params=[m.beta],weight_decay=0.)]
        return torch.optim.AdamW(groups,lr=6e-4,weight_decay=.01)
    try:
        if arm=="valid":
            for ds in (fit,held):
                attach_mask(ds)
        worker.build=lambda *args: Explore(arm)
        worker.optimizer=optimizer
        yield
    finally:
        worker.build,worker.optimizer=build,opt


def rules(x,z):
    a,b=(z[:,:2].float().sigmoid()>.5).split(1,1)
    d,d5,n,n5=(x[:,-1,j:j+1].float() for j in (3,4,6,7))
    day=(14*(d-.78)).sigmoid()*(16*(d-d5-.28)).sigmoid()
    night=(19*(n-.25)).sigmoid()*(22*(n-n5-.11)).sigmoid()
    hot=1-(1-day)*(1-night)>.5
    def dilate(v,r):
        return F.max_pool2d(v.float(),2*r+1,1,r).bool()
    yield "T0",torch.zeros_like(z[:,2:],dtype=torch.bool)
    for tag,src in (("T1",a),("T3",hot)):
        for r in (1,2,3,5):
            yield f"{tag}_{r}",(dilate(src,r)&~b).expand(-1,5,-1,-1)
    for r in (1,2):
        rings=[dilate(a,k*r) for k in range(6)]
        yield f"T2_{r}",torch.cat([hi&~lo&~b for lo,hi in zip(rings,rings[1:])],1)


@torch.inference_mode()
def diagnostics(c,model,held,days):
    from window_worker import recent
    out={}
    for d in days:
        for x,s,y,v,_,__,names in c["batch_loader"](recent(held,d)):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=model(x,s)
            model.daily.send=False
            with torch.autocast("cuda",dtype=torch.bfloat16):
                off=model(x,s)
            model.daily.send=True
            def record(k,pred):
                g=out.setdefault(k,{}).setdefault(str(d),{})
                for e,q in zip(names,c["counts"](pred,y,v).cpu().numpy()):
                    g[e]=g.get(e,0)+q
            record("center",z)
            record("send_off",off)
            for tag,mask in rules(x,z):
                record(tag,torch.cat((z[:,:2].float(),2*mask.float()-1),1))
    return {k:{d:{e:q.tolist() for e,q in g.items()} for d,g in tab.items()} for k,tab in out.items()}
