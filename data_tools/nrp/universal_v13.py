"""A single frozen V8 Message with a trainable pixel graph for logit corrections."""
import torch
from torch import nn
from torch.nn import functional as F
from universal_v8 import Universal as Message


def mean(fields, width):
    r = width//2
    x = F.avg_pool2d(fields,(1,width),1,(0,r),count_include_pad=False)
    return F.avg_pool2d(x,(width,1),1,(r,0),count_include_pad=False)


class Correction(nn.Module):
    """Two source classes per neighborhood: warm source and local background.

    For a receiver i the positive edge score of j is sum_h q_hi k_hj.
    Factor the sum over j to avoid a dense full-resolution adjacency tensor.
    Normalize across valid neighbors, including the center. Matched controls
    use the same projections and feed their gates to the local path as well.
    """
    def __init__(self,kind):
        super().__init__()
        assert kind in ("node","uniform","adaptive")
        self.kind=kind
        self.encode=nn.Sequential(nn.Conv2d(49,32,1),nn.SiLU(),nn.Conv2d(32,20,1))
        self.read=nn.Sequential(nn.Conv2d(52,32,1),nn.SiLU(),nn.Conv2d(32,7,1))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,image,terrain,base):
        b,t,c,h,w=image.shape
        last=image[:,-1].float()
        p=base.float().sigmoid()
        d,d5,n,n5=(image[:,:,i].float() for i in (3,4,6,7))
        day=(14*(d-.78)).sigmoid()*(16*(d-d5-.28)).sigmoid()
        night=(19*(n-.25)).sigmoid()*(22*(n-n5-.11)).sigmoid()
        heat=1-(1-day)*(1-night)
        now=heat[:,-1:]
        past=heat[:,:-1].amax(1,keepdim=True) if t>1 else now
        cues=torch.cat((day[:,-1:],night[:,-1:],now,past,now-past,
                        heat.mean(1,keepdim=True),d[:,-1:]-d5[:,-1:],n[:,-1:]-n5[:,-1:]),1)
        feats=torch.cat((last,image.amax(1),last-image.mean(1),terrain.float(),cues,
                         p,base.float().clamp(-8,8)/4),1)
        latent=self.encode(feats).float()
        q,k,learned=latent.split((4,4,12),1)
        value=torch.cat((learned,p[:,:2],now,past),1)
        if self.kind=="node":
            near=wide=value
        elif self.kind=="uniform":
            near,wide=mean(value,3),mean(value,11)
        else:
            messages=[]
            for j,(width,fire) in enumerate(((3,now),(11,p[:,:1]))):
                # Separate keys and queries at each radius. A small floor keeps
                # valid incoming edges even in homogeneous or cold regions.
                prior=torch.cat((fire,1-fire),1)
                keys=(.02+prior)*(.05+k[:,2*j:2*j+2].sigmoid())
                query=q[:,2*j:2*j+2].softmax(1)
                data=torch.cat((value,torch.ones_like(now)),1)
                totals=mean((keys.unsqueeze(2)*data.unsqueeze(1)).flatten(1,2),width)
                agg=(query.unsqueeze(2)*totals.view(b,2,17,h,w)).sum(1)
                messages.append(agg[:,:16]/agg[:,16:].clamp_min(1e-6))
            near,wide=messages
        # Identity at initialization. Bounded adjustments keep confident
        # background pixels stable while allowing ambiguous margins to move.
        raw=self.read(torch.cat((latent,near,wide),1)).float()
        return base.float()+3*torch.tanh(raw/3)


class Universal(nn.Module):
    def __init__(self,kind,state=None):
        super().__init__()
        self.base=Message("message")
        if state is not None:
            self.base.load_state_dict(state,strict=True)
        self.base.requires_grad_(False)
        self.residual=Correction(kind)

    def forward(self,image,terrain):
        self.base.eval()
        with torch.no_grad():
            pred=self.base(image,terrain)
        return self.residual(image,terrain,pred)
