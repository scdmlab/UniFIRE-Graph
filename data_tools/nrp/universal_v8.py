"""V6 Space plus a daily encoder and early patch messages. No forecast-date inputs."""
import torch
from torch import nn
from torch.nn import functional as F
from evidence_v6 import evidence
from universal_v6 import Universal as Space


def neighbors(t):
    return F.unfold(t,3,padding=1).view(*t.shape[:2],9,*t.shape[-2:])


class Daily(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.send = kind == "message"
        self.embed = nn.Sequential(nn.Conv2d(11,16,1),nn.SiLU(),nn.Conv2d(16,12,1))
        self.value = nn.Sequential(nn.Conv2d(39,16,1),nn.SiLU())
        self.gate = nn.Conv2d(16,16,1)
        self.output = nn.Sequential(nn.Conv2d(32,32,1),nn.GroupNorm(4,32),nn.SiLU(),
                                    nn.Conv2d(32,48,1,bias=False))
        nn.init.zeros_(self.output[-1].weight)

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
            # Seven observed fields define one directed, boundary-aware graph.
            z,s = topo.split(1,1)
            a = torch.cat((z,s,land,duration[:,-1],mass,duration.mean(1),torch.ones_like(z)),1)
            zn,sn,ln,fire,persistent,density,valid = neighbors(a).split(1,1)
            rise = z.unsqueeze(2)-zn
            cost = 8*rise.abs() + (s.unsqueeze(2)-sn).abs() + .5*(land.unsqueeze(2)!=ln)
            weight = (2*fire + persistent + density + 2*rise - cost).masked_fill(valid==0,-torch.inf)
            msg = (weight.softmax(2)*neighbors(msg.float())).sum(2)
        return self.output(torch.cat((val,msg.to(val.dtype)),1))


class Universal(Space):
    def __init__(self,kind):
        assert kind in ("point","message")
        super().__init__("space")
        self.daily = Daily(kind)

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
        growth=self.front(latent + self.state(torch.cat((p,F.max_pool2d(p,9,1,4)),1)) + self.route(f))
        return torch.cat((af,ba,growth),1)
