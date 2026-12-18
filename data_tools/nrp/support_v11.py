"""Calibrate the source-limited horizon update using a fixed validation grid."""
import torch
from torch.nn import functional as F
from universal_v9 import Universal as Focus


# (minimum logit penalty, additional penalty for weak source support).
GRID = {"raw":(0.,0.),"moderate":(.25,1.5),"steady":(.5,1.5),
        "strong":(.75,1.5),"steep":(.25,3.),"wide":(.5,3.),"local":(0.,4.5)}


def adjust(z, mode):
    if mode=="raw":
        return z.float()
    floor, gain = GRID[mode]
    af = z[:,:1].float().sigmoid()
    support = F.avg_pool2d(af,9,1,4,count_include_pad=False)
    scale = af.new_tensor([0., .25, .5, .75, 1.]).reshape(1,5,1,1)
    cost = floor + gain*torch.exp(-16*support)
    return torch.cat((z[:,:2].float(), z[:,2:].float()-scale*cost),1)


class Universal(Focus):
    def __init__(self,kind):
        super().__init__("focus")
        assert kind in GRID
        self.correction=kind

    def forward(self,image,terrain):
        return adjust(super().forward(image,terrain),self.correction)

