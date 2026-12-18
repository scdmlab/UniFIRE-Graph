"""Two-distance, directed predicted-state graph attached to the V8 growth head."""
import torch
from torch import nn
from torch.nn import functional as F
from universal_v8 import Universal as V8
from evidence_v6 import evidence


ARMS=["node","uniform","source","content","coupled"]


def aggregate(q,v,peak,kind):
    """Receiver query q, sender value/key v, sender AF peak. No padded mass."""
    assert kind in ARMS and q.shape==v.shape and q.ndim==4
    b,c,h,w=q.shape
    assert peak.shape==(b,1,h,w)
    q,v,peak=q.float(),v.float(),peak.float()
    if kind=="node":
        return v,v
    def gather(x):
        return F.unfold(x,7,padding=3).view(b,x.size(1),49,h,w)
    # Use the actual offset order of unfold. Validity is independent of AF.
    r=torch.arange(-3,4,device=q.device).abs()
    d=torch.maximum(r[:,None],r[None,:]).reshape(1,1,49,1,1)
    valid=F.unfold(peak.new_ones((1,1,h,w)),7,padding=3).view(1,1,49,h,w)>0
    values=gather(v)
    score=peak.new_zeros((b,1,49,h,w))
    if kind in ("source","coupled"):
        score=score+gather((peak+.01).log())
    if kind in ("content","coupled"):
        # Normalize per patch, then gather, to avoid normalizing padding.
        keys=gather(F.normalize(v,dim=1,eps=1e-6))
        score=score+4*(keys*F.normalize(q,dim=1,eps=1e-6).unsqueeze(2)).sum(1,keepdim=True)
    def read(shell):
        mask=valid & shell
        # A shell can be empty for tiny input maps. In that case only, use self.
        mask=mask | ((d==0) & ~mask.any(2,keepdim=True))
        weights=score.masked_fill(~mask,-torch.inf).softmax(2)
        return (weights*values).sum(2)
    return read(d==1),read(d>=2)


class Transfer(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ARMS
        self.kind=kind
        self.project=nn.Conv2d(24+2+2+3,24,1)
        self.fuse=nn.Sequential(nn.Conv2d(48,24,1),nn.SiLU(),nn.Conv2d(24,24,1,bias=False))
        nn.init.zeros_(self.fuse[-1].weight)

    def forward(self,latent,p,terrain):
        peak=F.max_pool2d(p.float(),4)
        local=F.avg_pool2d(torch.cat((latent.float(),p.float(),terrain[:,:2].float()),1),4)
        # Count equal adjacent land classes inside each tile. Never average
        # category IDs or pick a preferred orientation when labels tie.
        tiles=terrain[:,2:3].unfold(2,4,4).unfold(3,4,4)
        same_h=(tiles[...,1:]==tiles[...,:-1]).sum((-1,-2))
        same_v=(tiles[...,1:,:]==tiles[...,:-1,:]).sum((-1,-2))
        agreement=(same_h+same_v).float()/24
        q,v=self.project(torch.cat((local,agreement,peak),1)).float().chunk(2,1)
        near,far=aggregate(q,v,peak[:,:1],self.kind)
        residual=self.fuse(torch.cat((q,v,near,far),1))
        return F.interpolate(residual.float(),size=latent.shape[-2:],mode="bilinear",align_corners=False)


class Universal(V8):
    def __init__(self,kind):
        super().__init__("message")
        self.transfer=Transfer(kind)

    def forward(self,image,terrain):
        b,t,c,h,w = image.shape
        assert t in (1,2,3,5,8,10) and c==8 and terrain.shape==(b,3,h,w)
        latest,peak,mean=image[:,-1],image.amax(1),image.mean(1)
        delta=latest-mean
        stack=image.flatten(1,2)
        if t<10:
            stack=F.pad(stack,(0,0,0,0,8*(10-t),0))
        h1=self.stem(torch.cat((stack,terrain,peak,mean),1))
        h2=self.half_scale(F.avg_pool2d(h1,2))
        h4=self.graph4(self.quarter(F.avg_pool2d(h2,2)),terrain) + self.daily(image,terrain)
        h8=self.graph8(self.eighth(F.avg_pool2d(h4,2)),terrain)
        d4=self.decode4(self._fuse(h8,h4))
        d2=self.decode2(self._fuse(d4,h2))
        shared=self.decode1(self._fuse(d2,h1))
        a,burn,f=evidence(image,terrain,"space")
        af=self.af(torch.cat((shared+self.heat(a),latest,delta),1))
        ba=self.ba(torch.cat((shared+self.scar(burn),peak,mean),1))
        p=torch.cat((af,ba),1).float().sigmoid()
        latent=self.front_features(torch.cat((shared,delta),1))
        base=latent + self.state(torch.cat((p,F.max_pool2d(p,9,1,4)),1)) + self.route(f)
        growth=self.front(base + self.transfer(latent,p,terrain).to(base.dtype))
        return torch.cat((af,ba,growth),1)
