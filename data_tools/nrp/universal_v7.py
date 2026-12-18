"""Shared V6 Space backbone plus an optional, initially zero BA/front correction."""
import torch
from torch import nn

from universal_v6 import Universal as Space
from refine_v7 import Refine


class Universal(nn.Module):
    def __init__(self, kind, initial=None):
        super().__init__()
        if kind not in ("extend", "align", "local", "scar", "range", "fused"):
            raise ValueError(kind)
        self.core = Space("space")
        if initial is not None:
            self.core.load_state_dict(initial, strict=True)
        self.refine = None if kind in ("extend", "align") else Refine(kind)

    def forward(self, image, terrain):
        base = self.core(image, terrain)
        if self.refine is None:
            return base
        update = self.refine(image, terrain, base)
        return torch.cat((base[:, :1], base[:, 1:].float() + update.float()), 1)


def background_agreement(logits, short_logits, target, valid):
    """Training only. Penalize excess BA activity on verified background.

    The 8-day reference is stop-gradient. The 10-day predictions can still
    recover older burn scars: no positive or unobserved target is penalized.
    """
    short = short_logits[:, 1].detach().float().sigmoid()
    long = logits[:, 1].float().sigmoid()
    mask, truth = valid[:, 1].float(), target[:, 1].float()
    support = mask * (1 - truth) * (short < .25)
    excess = (long - short - .03).relu().square()
    scale = (mask * (truth + long.detach())).sum().clamp_min(32.)
    return (excess * support).sum() / scale
