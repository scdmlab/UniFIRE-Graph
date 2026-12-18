"""Fixed post-training adjustments to V9 Focus. No labels, no test-event metadata."""
import torch
from torch.nn import functional as F
from universal_v9 import Universal as Focus


def adjust(z, mode):
    # D1 keeps its direct head. Increase caution with forecast distance on D2-D5.
    if mode == "raw":
        return z.float()
    af, ba, g = z.float().sigmoid().split((1,1,5),1)
    scale = g.new_tensor([0., .25, .5, .75, 1.]).reshape(1,5,1,1)
    def pool(a, w):
        return F.avg_pool2d(a,w,1,w//2,count_include_pad=False)
    if mode == "offset":
        cost = .5
    elif mode == "source":
        cost = 1.5 * torch.exp(-16*pool(af,9))
    elif mode == "consensus":
        # Exclude the target pixel itself. Uniform regions with >=50% support are unchanged.
        counts = F.avg_pool2d(torch.ones_like(af),5,1,2,divisor_override=1)-1
        support = (F.avg_pool2d(g,5,1,2,divisor_override=1)-g)/counts
        cost = 2*(1-2*support).relu()
    elif mode == "arrival":
        # Burned probability before the particular forecast day.
        cost = 1.25*(1-(1-ba)*torch.cat((torch.ones_like(ba),(1-g[:,:-1]).cumprod(1)),1))
    elif mode == "activity":
        # A local active neighborhood may support expansion, isolated predictions are discounted.
        cost = 1.5 - 2*torch.tanh(12*pool(af,17))
    else:
        raise ValueError(mode)
    return torch.cat((z[:,:2].float(), z[:,2:].float()-scale*cost),1)


class Universal(Focus):
    def __init__(self, kind):
        super().__init__("focus")
        self.correction=kind

    def forward(self,image,terrain):
        return adjust(super().forward(image,terrain), self.correction)

