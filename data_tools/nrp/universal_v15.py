"""Causal transport of recent thermal displacements for V8's five growth maps."""
import torch
from torch import nn
from torch.nn import functional as F
from universal_v8 import Universal as Message, neighbors


def headings(heat):
    """Estimate a distribution over nine observed patch displacements at each node.

    Each source i on day t receives evidence from i-k on day t-1 for heading k.
    New heat at i and fading heat at i-k strengthen that directed transition.
    A zero-displacement prior absorbs ambiguous or missing temporal evidence.
    """
    b,t,h,w = heat.shape
    stay = heat.new_zeros(b,9,h,w)
    stay[:,4] = 1.
    if t == 1:
        return stay
    prev,now = heat[:,:-1],heat[:,1:]
    # Unfold enumerates i+k, so reverse the stencil to obtain i-k.
    origin = neighbors(prev * (1.-now)).flip(2)
    rise = (now-prev).relu()
    age = torch.arange(2-t,1,device=heat.device,dtype=torch.float32)
    evidence = (origin * (rise * (.6**(-age))[None,:,None,None]).unsqueeze(2)).sum(1)
    votes = evidence + .15*stay
    return votes/votes.sum(1,keepdim=True)


def edge_weights(topo,burned):
    """P(destination offset | heading, source). Off-grid edges carry no mass."""
    z,s,land = topo.split(1,1)
    zn,sn,ln,bn,ok = neighbors(torch.cat((topo,burned,torch.ones_like(z)),1)).split(1,1)
    rise = zn-z.unsqueeze(2)
    cost = 8*rise.abs()+(sn-s.unsqueeze(2)).abs()+.5*(ln!=land.unsqueeze(2))
    support = 2*rise-cost-1.5*bn
    axis = torch.arange(-1,2,device=z.device,dtype=torch.float32)
    directions = torch.stack(torch.meshgrid(axis,axis,indexing="ij"),-1).reshape(9,2)
    # Soft preference for continuing the observed displacement. Zero heading
    # retains isotropic distance decay plus terrain and burned-area effects.
    distance = (directions[:,None]-directions[None,:]).square().sum(-1)
    scores = support - .9*distance[None,:,:,None,None]
    return scores.masked_fill(ok==0,-torch.inf).softmax(2)


def rollout(source,heat,topo,burned,kind):
    """Five causal hops without observing any post-cutoff image or label."""
    b,_,h,w = source.shape
    if kind == "node":
        return source.expand(-1,5,-1,-1)
    if kind == "motion":
        mass = source*headings(heat)
        edge = edge_weights(topo,burned)
    else:
        assert kind == "uniform"
        mass = source
    days = []
    for _ in range(5):
        if kind == "uniform":
            mass = F.avg_pool2d(mass,3,1,1,count_include_pad=False)
        else:
            # Keep each heading through subsequent hops, including when the
            # trajectory leaves the region already observed to be active.
            sent = (mass.unsqueeze(2)*edge).reshape(b,81,h*w)
            mass = F.fold(sent,(h,w),kernel_size=3,padding=1)
        days.append(mass.sum(1,keepdim=True))
    return torch.cat(days,1)


class Front(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ("node","uniform","motion")
        self.kind = kind
        self.read = nn.Sequential(nn.Conv2d(28,24,1),nn.SiLU(),nn.Conv2d(24,5,1))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,image,terrain,base):
        # Use the same thermal cues as V8, over up to four most recent days.
        d,d5,n,n5 = (image[:,-4:,i].float() for i in (3,4,6,7))
        day = (14*(d-.78)).sigmoid()*(16*(d-d5-.28)).sigmoid()
        night = (19*(n-.25)).sigmoid()*(22*(n-n5-.11)).sigmoid()
        heat = 1.-(1.-day)*(1.-night)
        now = heat[:,-1:]
        prior = heat[:,-2:-1] if heat.shape[1]>1 else now
        patches = F.max_pool2d(heat,4)
        p = base.sigmoid()
        source = .75*F.max_pool2d(p[:,:1],4)+.25*patches[:,-1:]
        burned = F.avg_pool2d(p[:,1:2],4)
        topo = torch.cat((F.avg_pool2d(terrain[:,:2].float(),4),
                          F.interpolate(terrain[:,2:].float(),size=source.shape[-2:],mode="nearest")),1)
        growth = rollout(source,patches,topo,burned,self.kind)
        context = F.interpolate(torch.cat((source,growth),1),size=now.shape[-2:],mode="nearest")
        fields = torch.cat((p,base[:,2:].clamp(-8,8)/4,terrain.float(),now,prior,now-prior,
                            heat.amax(1,keepdim=True),heat.mean(1,keepdim=True),
                            day[:,-1:],night[:,-1:],context),1)
        return 3*torch.tanh(self.read(fields).float()/3)


class Universal(nn.Module):
    def __init__(self,kind,state=None):
        super().__init__()
        self.base = Message("message")
        if state is not None:
            self.base.load_state_dict(state,strict=True)
        self.base.requires_grad_(False)
        self.residual = Front(kind)

    def forward(self,image,terrain):
        self.base.eval()
        with torch.no_grad():
            base = self.base(image,terrain).float()
        growth = base[:,2:]+self.residual(image,terrain,base)
        return torch.cat((base[:,:2],growth),1)
