"""Daily spatial graphs for local thermal context within the observed window.

Edge families estimate normal background and hot sources separately.
All three modes keep the per-pixel temporal summaries and the same layers.
"""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2, _conv


def _box(x,k):
    x=F.avg_pool2d(x,(1,k),stride=1,padding=(0,k//2),count_include_pad=False)
    return F.avg_pool2d(x,(k,1),stride=1,padding=(k//2,0),count_include_pad=False)


def node_features(x,mode):
    """Spatial hot-source and cool-background edge families at each date."""
    day,ref,night,nref=x[:,:,3],x[:,:,4],x[:,:,6],x[:,:,7]
    thermal=torch.cat([day,night],1)
    split=torch.cat([day-ref,night-nref],1)
    # Shared pointwise thermal contrasts and temporal reference.
    bright=torch.cat([day-.54,night-.18],1)
    deviation=torch.cat([day-day.mean(1,keepdim=True),night-night.mean(1,keepdim=True)],1)
    diff=split.clamp(-1,1)
    heat=(bright*4+diff*5-1).sigmoid()
    # Incoming edges favor cool pixels for background estimation and hot
    # pixels for activity. Self-only uses identical weights and a 1x1 support.
    k={"self":1,"near":9,"regional":31}[mode]
    def aggregate(values,width):
        return values if width==1 else _box(values,width)
    cool=(1-heat).square()
    mass,weighted=aggregate(torch.cat([cool,thermal*cool],1),k).chunk(2,1)
    # Each pixel's own ten-day average supplies a shared background prior.
    # This remains informative when every neighbor is hot.
    spatial=(thermal*mass-weighted+.2*deviation)/(mass+.2)
    total,weight=aggregate(torch.cat([heat.square(),heat],1),min(5,k)).chunk(2,1)
    context=total/(weight+.01)
    contrast=(spatial*3).clamp(-2,2)
    # Observations end at the forecast cutoff. No supplied fire masks.
    features=torch.stack([v for s in (bright,diff,context,contrast,deviation)
                          for v in s.chunk(2,dim=1)],dim=2)
    return features


class Refinement(GraphV2):
    """Contextual messages at native resolution before coarse image encoding."""
    def __init__(self,mode):
        if mode not in ("self","near","regional"):
            raise ValueError(mode)
        super().__init__("v2_plain")
        self.mode=mode
        self.observation=nn.Sequential(nn.Conv2d(10,12,1),nn.SiLU(),nn.Conv2d(12,8,1))
        self.local=nn.Conv2d(24,24,1,bias=False)
        self.fire_detail=_conv(24+8,16)
        self.fire_out=nn.Conv2d(16,1,1,bias=False)
        self.burn_detail=_conv(24+16,16)
        self.burn_out=nn.Conv2d(16,1,1,bias=False)
        self.condition=nn.Conv2d(24+4,24,1,bias=False)

    def forward(self,image,terrain):
        b,t,_,h,w=image.shape
        a=node_features(image,self.mode)
        daily=self.observation(a.flatten(0,1)).unflatten(0,(b,t))
        now=daily[:,-1]
        # Identical pooling in all modes isolates the contribution of the
        # spatial contextual graph from a per-pixel temporal readout.
        history=torch.cat([daily.amax(1),daily.mean(1)],dim=1)
        nodes=torch.cat([now,history],dim=1)
        latest=image[:,-1]
        peak,mean=image.amax(1),image.mean(1)
        delta=latest-mean
        x=torch.cat((image.flatten(1,2),terrain,peak,mean),dim=1)
        h1=self.stem(x)+self.local(nodes)
        h2=self.half_scale(F.avg_pool2d(h1,2))
        h4=self.graph4(self.quarter(F.avg_pool2d(h2,2)),terrain)
        h8=self.graph8(self.eighth(F.avg_pool2d(h4,2)),terrain)
        d4=self.decode4(self._fuse(h8,h4))
        d2=self.decode2(self._fuse(d4,h2))
        shared=self.decode1(self._fuse(d2,h1))
        active=self.af(torch.cat([shared,latest,delta],1))
        active=active+self.fire_out(self.fire_detail(torch.cat([shared,now],1)))
        burn=self.ba(torch.cat([shared,peak,mean],1))
        burn=burn+self.burn_out(self.burn_detail(torch.cat([shared,history],1)))
        current=torch.cat([active,burn],1).float().sigmoid()
        ctx=torch.cat([nodes,current,F.max_pool2d(current,9,1,4)],1)
        front=self.front(self.front_features(torch.cat([shared,delta],1))+self.condition(ctx))
        return torch.cat([active,burn,front],1)
