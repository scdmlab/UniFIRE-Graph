"""Duration-gated patch transport to correct only cumulative burn extent."""
import torch
from torch import nn
from torch.nn import functional as F
from universal_v8 import Universal as Message
from universal_v12 import PatchFlow


class Scar(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.graph=PatchFlow(kind)
        # Fuse the two streams into a shared low-resolution burn feature map.
        nn.init.kaiming_uniform_(self.graph.mix[-1].weight,a=5**.5)
        self.reduce=nn.Conv2d(72,16,1,bias=False)
        self.read=nn.Sequential(nn.Conv2d(52,24,1),nn.SiLU(),nn.Conv2d(24,1,1))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,image,terrain,base):
        t=image.shape[1]
        h=self.reduce(torch.cat(self.graph(image,terrain),1))
        patch=F.interpolate(h,image.shape[-2:],mode="bilinear",align_corners=False)
        d,d5,n,n5=(image[:,:,i].float() for i in (3,4,6,7))
        dh=(14*(d-.78)).sigmoid()*(16*(d-d5-.28)).sigmoid()
        nh=(19*(n-.25)).sigmoid()*(22*(n-n5-.11)).sigmoid()
        heat=1-(1-dh)*(1-nh)
        event=(image*(5*heat).softmax(1).unsqueeze(2)).sum(1)
        last=image[:,-1].float()
        features=torch.cat((patch,last,event,last-image[:,0].float(),terrain.float(),
                            base[:,:2].float().sigmoid(),base[:,1:2].float().clamp(-8,8)/4,
                            dh.amax(1,keepdim=True),nh.amax(1,keepdim=True),
                            heat.mean(1,keepdim=True),heat[:,-1:],heat.amax(1,keepdim=True),
                            heat[:,0:1]),1)
        return ((t-1)/(t+2))*3*torch.tanh(self.read(features).float()/3)


class Universal(nn.Module):
    def __init__(self,kind,state=None):
        super().__init__()
        self.base=Message("message")
        if state is not None:
            self.base.load_state_dict(state,strict=True)
        self.base.requires_grad_(False)
        self.residual=Scar(kind)

    def forward(self,image,terrain):
        self.base.eval()
        with torch.no_grad():
            base=self.base(image,terrain).float()
        ba=base[:,1:2]+self.residual(image,terrain,base)
        return torch.cat((base[:,:1],ba,base[:,2:]),1)
