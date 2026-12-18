"""Protected D1 and a factorial test of terrain and predicted burn penalties."""
import torch
from torch import nn
from torch.nn import functional as F
from universal_v8 import Universal as Message
from universal_v15 import rollout


def propagate(source,patches,topo,burned,kind):
    if kind in ("node","uniform"):
        return rollout(source,patches,topo,burned,kind)
    assert kind in ("distance","terrain","burn","static")
    # Only switch off the corresponding weight term in the graph. Local
    # features, source, boundary handling and all learned projections match.
    if kind in ("distance","burn"):
        topo=torch.zeros_like(topo)
    if kind in ("distance","terrain"):
        burned=torch.zeros_like(burned)
    # A singleton time dimension means no heading. The spatial distance kernel
    # and the outgoing normalization are common to all four factorial arms.
    return rollout(source,patches[:,-1:],topo,burned,"motion")


class Readout(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.mix=nn.Sequential(nn.Conv2d(43,24,1),nn.SiLU(),nn.Conv2d(24,24,1,bias=False))
        nn.init.zeros_(self.mix[-1].weight)

    def forward(self,image,terrain,base,latent):
        d,d5,n,n5=(image[:,-4:,i].float() for i in (3,4,6,7))
        day=(14*(d-.78)).sigmoid()*(16*(d-d5-.28)).sigmoid()
        night=(19*(n-.25)).sigmoid()*(22*(n-n5-.11)).sigmoid()
        heat=1-(1-day)*(1-night)
        now=heat[:,-1:]
        prior=heat[:,-2:-1] if heat.shape[1]>1 else now
        patches=F.max_pool2d(heat,4)
        p=base.float().sigmoid()
        source=.75*F.max_pool2d(p[:,:1],4)+.25*patches[:,-1:]
        burned=F.avg_pool2d(p[:,1:2],4)
        topo=torch.cat((F.avg_pool2d(terrain[:,:2].float(),4),
                        F.interpolate(terrain[:,2:].float(),size=source.shape[-2:],mode="nearest")),1)
        growth=propagate(source,patches,topo,burned,self.kind)
        context=F.interpolate(torch.cat((source,growth),1),size=now.shape[-2:],mode="nearest")
        features=torch.cat((F.group_norm(latent.float(),4),p,terrain.float(),now,prior,now-prior,
                            torch.log1p(8*context)),1)
        return self.mix(features)


class Universal(nn.Module):
    def __init__(self,kind,state=None):
        super().__init__()
        self.base=Message("message")
        if state is not None:
            self.base.load_state_dict(state,strict=True)
        self.base.requires_grad_(False)
        self.residual=Readout(kind)

    def forward(self,image,terrain):
        self.base.eval()
        saved=[]
        handle=self.base.front.register_forward_pre_hook(lambda mod,args:saved.append(args[0]))
        try:
            with torch.no_grad():
                base=self.base(image,terrain)
        finally:
            handle.remove()
        latent,=saved
        correction=self.residual(image,terrain,base,latent)
        forecast=self.base.front(latent+correction.to(latent.dtype))
        return torch.cat((base[:,:3],forecast[:,1:]),1)
