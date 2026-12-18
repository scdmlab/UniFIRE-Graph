"""V8 Message with directed patch transport for historical scars and fresh activity."""
import torch
from torch import nn
from torch.nn import functional as F
from universal_v8 import Universal as Message, neighbors
from evidence_v6 import evidence


def route(value, q, k, source, dest, topo, kind):
    """Head 0 tracks history, head 1 tracks recent heat. Never wrap at tile edges.

    value is B x 2 x C x H x W. The two normalizations use the same directed
    logits L(source,target). Transport preserves the sum of each value channel.
    """
    if kind == "node":
        return value
    b, heads, channels, h, w = value.shape
    if kind == "uniform":
        return F.avg_pool2d(value.flatten(1,2), 3, 1, 1, count_include_pad=False).view_as(value)
    z,s,land = topo.split(1,1)
    zn,sn,ln,valid = neighbors(torch.cat((topo, torch.ones_like(z)), 1)).split(1,1)
    dz = zn-z.unsqueeze(2)
    cost = 8*dz.abs()+(sn-s.unsqueeze(2)).abs()+.5*(ln!=land.unsqueeze(2))

    def distribute(outgoing):
        # The center of the unfolded stencil is the sender iff outgoing.
        local, other = (k, q) if outgoing else (q, k)
        bias = dest if outgoing else source
        score = (local.unsqueeze(3)*neighbors(other.flatten(1,2)).view(b,heads,-1,9,h,w)).sum(2)*.5
        # Center-specific constants cancel in softmax.
        score = score + neighbors(bias) + (2 if outgoing else -2)*dz - cost
        weights = score.masked_fill(valid==0,-torch.inf).softmax(2).unsqueeze(2)
        if outgoing:
            sent = (value.unsqueeze(3)*weights).reshape(b,-1,h*w)
            return F.fold(sent,(h,w),3,padding=1).view_as(value)
        return (neighbors(value.flatten(1,2)).view(b,heads,channels,9,h,w)*weights).sum(3)

    if kind == "affinity":
        return distribute(False)
    if kind == "transport":
        return distribute(True)
    assert kind == "dual"
    return torch.cat((distribute(False)[:,:1],distribute(True)[:,1:]),1)


class PatchFlow(nn.Module):
    def __init__(self, kind):
        super().__init__()
        assert kind in ("node","uniform","affinity","transport","dual")
        self.kind = kind
        self.embed = nn.Sequential(nn.Conv2d(16,24,1),nn.SiLU(),nn.Conv2d(24,16,1))
        self.proj = nn.Sequential(nn.Conv2d(56,32,1),nn.GroupNorm(4,32),nn.SiLU(),
                                  nn.Conv2d(32,32,1))
        # Same local key/query/value paths and same initialization in every arm.
        self.mix = nn.Sequential(nn.Conv2d(50,32,1),nn.GroupNorm(4,32),nn.SiLU(),
                                 nn.Conv2d(32,72,1,bias=False))
        nn.init.zeros_(self.mix[-1].weight)

    def forward(self, x, terrain):
        b,t,_,height,width = x.shape
        h,w = height//4,width//4
        flat = x.flatten(0,1).float()
        d,d5,n,n5 = (flat[:,i:i+1] for i in (3,4,6,7))
        day = (14*(d-.78)).sigmoid()*(16*(d-d5-.28)).sigmoid()
        night = (19*(n-.25)).sigmoid()*(22*(n-n5-.11)).sigmoid()
        heat = 1-(1-day)*(1-night)
        peaks = F.max_pool2d(torch.cat((day,night,heat),1),4)
        mass = peaks[:,2:].reshape(b,t,1,h,w)
        prev = torch.cat((mass[:,:1],mass[:,:-1]),1)
        change = mass-prev
        # One day has zero temporal change, with all observed spatial cues retained.
        fields = torch.cat((F.avg_pool2d(flat,4),peaks,F.avg_pool2d(heat,4),
                            change.flatten(0,1),prev.flatten(0,1),
                            F.avg_pool2d(torch.cat((d-d5,n-n5),1),4)),1)
        seq = self.embed(fields).reshape(b,t,16,h,w).float()
        age = torch.arange(1-t,1,device=x.device,dtype=torch.float32)[None,:,None,None,None]
        history = (seq*(5*mass+.06*age).softmax(1)).sum(1)
        recent = (seq*(3*change.relu()+mass+1.25*age).softmax(1)).sum(1)
        topo = torch.cat((F.avg_pool2d(terrain[:,:2].float(),4),
                          F.interpolate(terrain[:,2:].float(),size=(h,w),mode="nearest")),1)
        peak,now = mass.amax(1),mass[:,-1]
        new = change[:,-1].relu()
        cues = torch.cat((peak,now,new,mass.mean(1),change[:,-1]),1)
        raw = self.proj(torch.cat((seq[:,-1],history,recent,topo,cues),1)).float()
        q,k,v = raw.split((8,8,16),1)
        source = torch.cat((3*peak,2*now+2*new),1)
        dest = torch.cat((peak,-1.5*peak+.5*now),1)
        strength = torch.cat((peak, .7*now+.3*new),1)
        payload = torch.cat((v.view(b,2,8,h,w)*(.1+strength.unsqueeze(2)),strength.unsqueeze(2)),2)
        received = route(payload,q.view(b,2,4,h,w),k.view(b,2,4,h,w),source,dest,topo,self.kind)
        return self.mix(torch.cat((raw,received.flatten(1,2)),1)).split((48,24),1)


class Universal(Message):
    def __init__(self,kind):
        super().__init__("message")
        self.flow = PatchFlow(kind)

    def forward(self,image,terrain):
        b,t,c,h,w = image.shape
        assert t in (1,2,3,5,8,10) and c==8 and terrain.shape==(b,3,h,w)
        latest,peak,mean = image[:,-1],image.amax(1),image.mean(1)
        delta = latest-mean
        stack = F.pad(image.flatten(1,2),(0,0,0,0,8*(10-t),0))
        context,propagation = self.flow(image,terrain)
        h1 = self.stem(torch.cat((stack,terrain,peak,mean),1))
        h2 = self.half_scale(F.avg_pool2d(h1,2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2,2)),terrain)+self.daily(image,terrain)+context
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4,2)),terrain)
        d4 = self.decode4(self._fuse(h8,h4))
        d2 = self.decode2(self._fuse(d4,h2))
        shared = self.decode1(self._fuse(d2,h1))
        a,burn,f = evidence(image,terrain,"space")
        af = self.af(torch.cat((shared+self.heat(a),latest,delta),1))
        ba = self.ba(torch.cat((shared+self.scar(burn),peak,mean),1))
        p = torch.cat((af,ba),1).float().sigmoid()
        latent = self.front_features(torch.cat((shared,delta),1))
        drive = F.interpolate(propagation,(h,w),mode="bilinear",align_corners=False)
        growth = self.front(latent+self.state(torch.cat((p,F.max_pool2d(p,9,1,4)),1))+self.route(f)+drive)
        return torch.cat((af,ba,growth),1)
