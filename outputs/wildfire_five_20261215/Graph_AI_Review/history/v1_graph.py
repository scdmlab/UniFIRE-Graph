"""Historical model definitions extracted from the project notebook, cell 3 (zero-based)."""
import torch
from torch import nn
from torch.nn import functional as F
T,K=10,5
MODELS=("graph","no_graph","unet","convlstm","swinunetr")

def block(inputs,outputs):
    return nn.Sequential(nn.Conv2d(inputs,outputs,3,padding=1,bias=False),nn.GroupNorm(4,outputs),nn.GELU(),
                         nn.Conv2d(outputs,outputs,3,padding=1,bias=False),nn.GroupNorm(4,outputs),nn.GELU())

class ConvMemory(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.gates=nn.Conv2d(2*c,4*c,3,padding=1)
    def forward(self,seq):
        h=torch.zeros_like(seq[:,0])
        cell=torch.zeros_like(h)
        for frame in seq.unbind(1):
            i,f,o,g=self.gates(torch.cat((frame,h),1)).chunk(4,1)
            cell=f.sigmoid()*cell+i.sigmoid()*g.tanh()
            h=o.sigmoid()*cell.tanh()
        return h

class TerrainGraph(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.message=nn.Conv2d(c,c,1,bias=False)
        self.mix=nn.Conv2d(c*2,c,1)
    def forward(self,h,elevation):
        # Four directed spatial neighbors per interior patch. Padding has no edges.
        z=F.adaptive_avg_pool2d(elevation,h.shape[-2:])
        p=F.pad(self.message(h),(1,1,1,1))
        terrain=F.pad(z,(1,1,1,1))
        exists=F.pad(torch.ones_like(z),(1,1,1,1))
        total=torch.zeros_like(h)
        degree=torch.zeros_like(z)
        H,W=h.shape[-2:]
        for r,c in ((0,1),(2,1),(1,0),(1,2)):
            window=(slice(None),slice(None),slice(r,r+H),slice(c,c+W))
            w=exists[window]*torch.exp(-8*(terrain[window]-z).abs())
            total=total+p[window]*w
            degree=degree+w
        return h+self.mix(torch.cat((h,total/degree.clamp_min(1e-6)),1))

class Unified(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in MODELS:
            raise ValueError(f"Unsupported model: {kind}")
        self.kind=kind
        if kind=="swinunetr":
            from monai.networks.nets import SwinUNETR
            self.swin=SwinUNETR(in_channels=8*T+3,out_channels=2+K,spatial_dims=2,feature_size=24)
            return
        inputs=8*T+3 if kind=="unet" else 11
        self.low=block(inputs,16)
        self.mid=block(16,32)
        self.deep=block(32,48)
        if kind in ("graph","no_graph","convlstm"):
            self.time=ConvMemory(48)
        if kind=="graph":
            self.graph=TerrainGraph(48)
        self.use_skips=kind!="convlstm"
        self.up1=block(48+(32 if self.use_skips else 0),32)
        self.up2=block(32+(16 if self.use_skips else 0),16)
        self.heads=nn.ModuleList(nn.Conv2d(16,c,1) for c in (1,1,K))
    def forward(self,image,terrain):
        B,L,C,H,W=image.shape
        if self.kind in ("swinunetr","unet"):
            x=torch.cat((image.flatten(1,2),terrain),1)
            if self.kind=="swinunetr":
                return self.swin(x)
        else:
            x=torch.cat((image,terrain[:,None].expand(-1,L,-1,-1,-1)),2).flatten(0,1)
        low=self.low(x)
        mid=self.mid(F.avg_pool2d(low,2))
        deep=self.deep(F.avg_pool2d(mid,4))
        if self.kind!="unet":
            if self.kind=="graph":
                deep=self.graph(deep,terrain[:,:1].repeat_interleave(L,0))
            seq=deep.unflatten(0,(B,L))
            deep=self.time(seq)
            low=low.unflatten(0,(B,L))[:,-1]
            mid=mid.unflatten(0,(B,L))[:,-1]
        for layer,skip in ((self.up1,mid),(self.up2,low)):
            deep=F.interpolate(deep,size=skip.shape[-2:],mode="bilinear",align_corners=False)
            deep=layer(torch.cat((deep,skip),1) if self.use_skips else deep)
        return torch.cat([head(deep) for head in self.heads],1)
