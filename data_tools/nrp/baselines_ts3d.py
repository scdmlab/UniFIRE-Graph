"""TS-SatFire 3D backbones adapted to a single, variable-length seven-map readout.

Reference: Zhao, Gerard & Ban (2025), Tables 3 and 5. Original implementations:
https://github.com/zhaoyutim/TS-SatFire/tree/da7573219967edfe17e317310b66fd8a913f4a2e/spatial_models
Use MONAI building blocks. The paper specifies spatial-only downsampling;
we consistently keep the time axis, including Swin's merge on even histories.
"""
import torch
from torch import nn

STRIDE=(1,2,2)
CH=(64,128,256,512,1024)
KINDS=("unet3d","attunet3d","unetr3d","swin3d")


def basic(i,o):
    from monai.networks.blocks.unetr_block import UnetrBasicBlock
    return UnetrBasicBlock(3,i,o,kernel_size=3,stride=1,norm_name="batch",res_block=True)


def up(i,o,kernel=3):
    from monai.networks.blocks.unetr_block import UnetrUpBlock
    return UnetrUpBlock(3,i,o,kernel_size=kernel,upsample_kernel_size=STRIDE,norm_name="batch",res_block=True)


class TimeUNETR(nn.Module):
    """ViT on 1x16x16 patches with absolute embeddings aligned at the cutoff."""
    def __init__(self, size=256):
        super().__init__()
        from monai.networks.nets.vit import ViT
        from monai.networks.blocks.unetr_block import UnetrPrUpBlock
        self.vit=ViT(in_channels=11,img_size=(10,size,size),patch_size=(1,16,16),
                     hidden_size=384,mlp_dim=1536,num_layers=12,num_heads=12,
                     classification=False,proj_type="conv",qkv_bias=False)
        for block in self.vit.blocks:
            if not getattr(block,"with_cross_attention",False):
                for unused in ("cross_attn","norm_cross_attn"):
                    if hasattr(block,unused):
                        setattr(block,unused,nn.Identity())
            block.attn.use_flash_attention=True
        self.first=basic(11,36)
        self.skip=nn.ModuleList(UnetrPrUpBlock(3,384,channels,num_layer=depth,kernel_size=3,
                                  stride=1,upsample_kernel_size=STRIDE,norm_name="batch",
                                  conv_block=True,res_block=True)
                                for channels,depth in ((72,2),(144,1),(288,0)))
        self.decode=nn.ModuleList([up(384,288),up(288,144),up(144,72,(1,3,3)),up(72,36)])
        self.out=nn.Conv3d(36,7,1)

    def forward(self,x):
        b,_,t,h,w=x.shape
        pe=self.vit.patch_embedding
        z=pe.patch_embeddings(x).flatten(2).transpose(1,2)
        z=pe.dropout(z+pe.position_embeddings[:,-z.size(1):])
        def volume(tokens):
            return tokens.transpose(1,2).reshape(b,384,t,h//16,w//16)
        skips=[self.first(x)]
        for i,block in enumerate(self.vit.blocks):
            z=block(z)
            if i in (3,6,9):
                skips.append(self.skip[i//3-1](volume(z)))
        y=volume(self.vit.norm(z))
        for decode,skip in zip(self.decode,reversed(skips)):
            y=decode(y,skip)
        return self.out(y)


class SpatialMerge(nn.Module):
    """Swin spatial patch merge, operating independently at each observed time."""
    def __init__(self,dim,norm_layer,spatial_dims):
        super().__init__()
        assert spatial_dims==3
        self.norm=norm_layer(4*dim)
        self.proj=nn.Linear(4*dim,2*dim,bias=False)

    def forward(self,x):
        patches=[x[:,:,dy::2,dx::2] for dx in range(2) for dy in range(2)]
        return self.proj(self.norm(torch.cat(patches,-1)))


class TimeSwin(nn.Module):
    """One shared relative position table. Each call sees a Tx4x4 window."""
    def __init__(self):
        super().__init__()
        from monai.networks.nets.swin_unetr import SwinTransformer
        self.swin=SwinTransformer(in_chans=11,embed_dim=36,patch_size=STRIDE,
                                 window_size=(10,4,4),depths=(2,2,2,2),
                                 num_heads=(3,3,3,3),downsample=SpatialMerge,spatial_dims=3)
        self.first=basic(11,36)
        self.skip=nn.ModuleList(basic(c,c) for c in (36,72,144))
        self.bottleneck=basic(576,576)
        self.decode=nn.ModuleList([up(576,288),up(288,144),up(144,72),up(72,36),up(36,36)])
        self.out=nn.Conv3d(36,7,1)

    def forward(self,x):
        levels=self.swin(x,normalize=True)
        skips=[self.first(x)]+[m(z) for m,z in zip(self.skip,levels[:3])]+[levels[3]]
        y=self.bottleneck(levels[4])
        for decode,skip in zip(self.decode,reversed(skips)):
            y=decode(y,skip)
        return self.out(y)


class Unified3D(nn.Module):
    def __init__(self,kind,*,size=256):
        super().__init__()
        from monai.networks.nets import UNet,AttentionUnet
        if kind in ("unet3d","attunet3d"):
            cls=UNet if kind=="unet3d" else AttentionUnet
            self.net=cls(spatial_dims=3,in_channels=11,out_channels=7,channels=CH,strides=(STRIDE,)*4)
        elif kind=="unetr3d":
            self.net=TimeUNETR(size)
        elif kind=="swin3d":
            self.net=TimeSwin()
        else:
            raise ValueError(kind)
        self.kind=kind

    def forward(self,image,terrain):
        b,t,c,h,w=image.shape
        if t not in (1,2,3,5,8,10) or c!=8 or terrain.shape!=(b,3,h,w):
            raise ValueError("Unexpected observed frames or terrain")
        stack=torch.cat([image,terrain[:,None].expand(-1,t,-1,-1,-1)],2)
        z=self.net(stack.transpose(1,2))
        assert z.shape==(b,7,t,h,w)
        return torch.cat([z[:,:2,-1],z[:,2:].mean(2)],1)


def build(kind,c):
    assert (c["K"],c["T"])==(5,10)
    return Unified3D(kind)

