"""Pixel graph reachability with predicted burn capacity. All sources are forecasts."""
import torch
from torch import nn
from torch.nn import functional as F
from universal_v8 import Universal as Message


RADII=(1,4,15)


def aggregate(sources,capacity,kind):
    """Propagate each source independently, allowing walks of zero to k hops."""
    assert sources.ndim==4 and capacity.shape==sources[:,:1].shape
    assert kind in ("node","uniform","pool","terminal","path")
    if kind=="node":
        return torch.cat([sources]*len(RADII),1)
    messages=[]
    if kind=="path":
        h=sources
        for step in range(1,RADII[-1]+1):
            h=torch.maximum(h,torch.minimum(capacity,F.max_pool2d(h,3,1,1)))
            if step in RADII:
                messages.append(h)
    else:
        for r in RADII:
            k=2*r+1
            if kind=="uniform":
                q=F.avg_pool2d(sources,(1,k),1,(0,r),count_include_pad=False)
                h=F.avg_pool2d(q,(k,1),1,(r,0),count_include_pad=False)
            else:
                q=F.max_pool2d(sources,(1,k),1,(0,r))
                h=F.max_pool2d(q,(k,1),1,(r,0))
                if kind=="terminal":
                    h=torch.maximum(sources,torch.minimum(capacity,h))
            messages.append(h)
    return torch.cat(messages,1)


class Universal(nn.Module):
    def __init__(self,kind,state=None):
        super().__init__()
        self.base=Message("message")
        if state is not None:
            self.base.load_state_dict(state,strict=True)
        self.base.requires_grad_(False)
        self.kind=kind
        self.residual=nn.Sequential(nn.Conv2d(24+7+3+6,24,1),nn.SiLU(),
                                    nn.Conv2d(24,24,1,bias=False))
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self,image,terrain):
        self.base.eval()
        saved=[]
        handle=self.base.front.register_forward_pre_hook(lambda layer,args:saved.append(args[0]))
        try:
            with torch.no_grad():
                z=self.base(image,terrain)
        finally:
            handle.remove()
        latent,=saved
        p=z.float().sigmoid()
        evidence=aggregate(p[:,:2],1-p[:,1:2],self.kind)
        x=torch.cat((F.group_norm(latent.float(),4),p,terrain.float(),evidence),1)
        delta=self.residual(x)
        growth=self.base.front(latent+delta.to(latent.dtype))
        return torch.cat((z[:,:3],growth[:,1:]),1)
