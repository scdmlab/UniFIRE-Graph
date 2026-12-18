"""V8 daily messages. Only switch the two terms in the edge score."""
import torch
from torch.nn import functional as F
from universal_v8 import Universal as V8, Daily as OriginalDaily, Space, neighbors


ARMS=["uniform","thermal","terrain"]


def weights(z,s,land,last,mass,mean,kind):
    a = torch.cat((z,s,land,last,mass,mean,torch.ones_like(z)),1)
    zn,sn,ln,fire,persistent,density,valid = neighbors(a).split(1,1)
    rise = z.unsqueeze(2)-zn
    cost = 8*rise.abs() + (s.unsqueeze(2)-sn).abs() + .5*(land.unsqueeze(2)!=ln)
    if kind=="message":
        score = 2*fire + persistent + density + 2*rise - cost
    elif kind=="thermal":
        score = 2*fire + persistent + density
    elif kind=="terrain":
        score = 2*rise - cost
    else:
        assert kind=="uniform"
        score = torch.zeros_like(valid)
    return score.masked_fill(valid==0,-torch.inf).softmax(2)


class Daily(OriginalDaily):
    def __init__(self,kind):
        assert kind in [*ARMS,"message","point"]
        super().__init__("point" if kind=="point" else "message")
        self.kind=kind

    def forward(self, x, terrain):
        b,t,c,h,w = x.shape
        flat = x.flatten(0,1)
        day,d5,night,n5 = (flat[:,i:i+1].float() for i in (3,4,6,7))
        dh = (14*(day-.78)).sigmoid() * (16*(day-d5-.28)).sigmoid()
        nh = (19*(night-.25)).sigmoid() * (22*(night-n5-.11)).sigmoid()
        heat = 1 - (1-dh)*(1-nh)
        fields = torch.cat((F.avg_pool2d(flat,4),F.max_pool2d(torch.cat((dh,nh),1),4),
                            F.avg_pool2d(heat,4)),1)
        seq = self.embed(fields).reshape(b,t,12,h//4,w//4)
        target = seq[:, -1]
        duration = F.max_pool2d(heat,4).reshape(b,t,1,h//4,w//4)
        mass = duration.amax(1)
        age = torch.arange(1-t,1,device=x.device,dtype=torch.float32)[None,:,None,None,None]
        memory = ((4*duration+.15*age).softmax(1)*seq.float()).sum(1)
        topo = F.avg_pool2d(terrain[:,:2].float(),4)
        land = F.interpolate(terrain[:,2:3].float(),size=mass.shape[-2:],mode="nearest")
        val = self.value(torch.cat((target,memory,seq.float().mean(1),topo,land),1))
        msg = val*self.gate(val).sigmoid()
        if self.send:
            z,s = topo.split(1,1)
            wts = weights(z,s,land,duration[:,-1],mass,duration.mean(1),self.kind)
            msg = (wts*neighbors(msg.float())).sum(2)
        return self.output(torch.cat((val,msg.to(val.dtype)),1))


class Universal(V8):
    def __init__(self,kind):
        Space.__init__(self,"space")
        self.daily=Daily(kind)
