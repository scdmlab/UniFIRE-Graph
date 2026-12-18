"""Factorial forecast occupancy and destination survival, without future observations."""
import torch
from torch import nn
from torch.nn import functional as F
from universal_v8 import Universal as Message, neighbors


def occupancy(p):
    """Before Dk use only BA(t) and the frozen V8 increments for leads <k.
    Compute remaining support per pixel, then spatially pool on aligned patches.
    """
    remain=(1-p[:,1:2])*(1-p[:,2:6]).cumprod(1)
    return F.avg_pool2d(torch.cat((p[:,1:2],1-remain),1),4)


def propagate(source,occ,kind):
    # The forecast time index below refers to the V8 readout, never a new image.
    if kind=="node":
        return source.expand(-1,5,-1,-1)
    assert kind in ("uniform","burn","update","absorb","both")
    b,_,h,w=source.shape
    flow=source
    if kind!="uniform":
        index=torch.arange(-1,2,dtype=torch.float32,device=source.device)
        distance=(index[:,None].square()+index[None,:].square()).reshape(1,9,1,1)
        valid=neighbors(torch.ones_like(source)).squeeze(1)>0
        state=occ if kind in ("update","both") else occ[:,:1]
        logits=-.9*distance.unsqueeze(1)-1.5*neighbors(state)
        edges=logits.masked_fill(~valid.unsqueeze(1),-torch.inf).softmax(2)
    maps=[]
    for day in range(5):
        if kind=="uniform":
            flow=F.avg_pool2d(flow,3,1,1,count_include_pad=False)
        else:
            j=day if edges.shape[1]==5 else 0
            sent=flow*edges[:,j]
            flow=F.fold(sent.reshape(b,9,h*w),(h,w),kernel_size=3,padding=1)
            if kind in ("absorb","both"):
                # Lose signal landing in a burned patch instead of artificially
                # reallocating it to nearby patches; a fully burned patch blocks it.
                flow=flow*(1-state[:,j:j+1])
        maps.append(flow)
    return torch.cat(maps,1)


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
        growth=propagate(source,occupancy(p),self.kind)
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
