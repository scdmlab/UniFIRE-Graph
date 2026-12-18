"""A controlled day/night spatial reference graph for current active fire."""
import torch
from torch import nn
from torch.nn import functional as F
from universal_v8 import Universal as Message


ARMS=("node","uniform","cold","similar","matched","swap")


def thermal(latest):
    i4=latest[:,(3,6)].float()
    i5=latest[:,(4,7)].float()
    d,n=i4.split(1,1)
    dd,nd=(i4-i5).split(1,1)
    day=(14*(d-.78)).sigmoid()*(16*(dd-.28)).sigmoid()
    night=(19*(n-.25)).sigmoid()*(22*(nd-.11)).sigmoid()
    return i4,i5,torch.cat((day,night),1)


def reference(i4,i5,heat,kind,radius):
    """Aggregate I4 and I4-I5 over valid noncentral senders, by acquisition.

    The I5 similarity term depends on both endpoints. Heat only changes
    the outgoing influence of the sender. Padding has zero weight.
    """
    assert kind in ARMS and radius>0
    if kind=="node":
        return torch.cat((i4,i4-i5),1)
    b,_,h,w=i4.shape
    # Each entry is ordered as the two day/night values, never interleaved
    # spatially. Split the eight neighbors off before normalizing.
    inputs=torch.cat((i4,i5,heat,torch.ones_like(i4[:,:1])),1)
    cells=F.unfold(inputs,3,padding=radius,dilation=radius).view(b,7,9,h,w)
    cells=torch.cat((cells[:,:,:4],cells[:,:,5:]),2)
    src,other,cue,valid=cells.split((2,2,2,1),1)
    weights=valid.expand_as(src)
    if kind in ("cold","matched","swap"):
        if kind=="swap":
            cue=cue.flip(1)
        weights=weights*(.01+(1-cue).square())
    if kind in ("similar","matched","swap"):
        # Bounded cost keeps normalized weights finite in extreme contrast.
        weight_dist=(10*(other-i5.unsqueeze(2)).abs()).clamp_max(12)
        weights=weights*torch.exp(-weight_dist)
    denom=weights.sum(2)
    total=torch.cat(((weights*src).sum(2),(weights*(src-other)).sum(2)),1)
    mass=denom.repeat(1,2,1,1)
    return torch.where(mass>0,total/mass.clamp_min(1.e-12),torch.cat((i4,i4-i5),1))


class Readout(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ARMS
        self.kind=kind
        self.mix=nn.Sequential(nn.Conv2d(52,24,1),nn.SiLU(),nn.Conv2d(24,24,1,bias=False))
        nn.init.zeros_(self.mix[-1].weight)

    def forward(self,latest,base,latent):
        i4,i5,heat=thermal(latest)
        context=[reference(i4,i5,heat,self.kind,r) for r in (1,3)]
        state=F.group_norm(latent[:,:24].float(),4)
        features=torch.cat((state,latent[:,24:].float(),base[:,:2].float().sigmoid(),
                            heat,*context),1)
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
        handle=self.base.af.register_forward_pre_hook(lambda mod,args:saved.append(args[0]))
        try:
            with torch.no_grad():
                base=self.base(image,terrain)
        finally:
            handle.remove()
        latent,=saved
        change=self.residual(image[:,-1],base,latent)
        # Gradients traverse the frozen AF classifier only. The original AF
        # feeding V8's front head is deliberately protected in this ablation.
        corrected=latent[:,:24]+change.to(latent.dtype)
        af=self.base.af(torch.cat((corrected,latent[:,24:]),1))
        return torch.cat((af,base[:,1:]),1)
