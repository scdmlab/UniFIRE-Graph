"""Paired SwinUNETR-3D models for the no-arrival comparison.

Seed torch before each call to build(c, kind). Each model is initialized
independently. Only the selected output rows survive in a specialist.
Use five_models.train_loss("6_review", kind, ...) and score only those rows.
"""
import torch
from torch import nn
from torch.nn import functional as F

import baselines_ts3d


KINDS = ("noarrival", "af", "ba", "front")
PARAMS = {"noarrival": 33_143_647, "af": 33_143_425, "ba": 33_143_425, "front": 33_143_573}
_ROWS = {"af": (0, 1), "ba": (1, 2), "front": (2, 7)}


class _Specialist(nn.Module):
    def __init__(self, net, kind):
        super().__init__()
        self.kind = kind
        self.net = net
        self.lo, self.hi = _ROWS[kind]
        full = self.net.out
        if full.weight.shape != (7, 36, 1, 1, 1) or full.bias is None:
            raise ValueError("Expected the original seven-channel TimeSwin readout")
        # Keep the seeded initialization of each task, including BA row 1.
        # Constructing the smaller CPU head must not advance the training RNG.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            head = nn.Conv3d(36, self.hi - self.lo, 1, dtype=full.weight.dtype, device="cpu")
            head.weight.copy_(full.weight[self.lo:self.hi])
            head.bias.copy_(full.bias[self.lo:self.hi])
        self.net.out = head

    def forward(self, image, terrain):
        b, t, c, h, w = image.shape
        if t not in (1, 2, 3, 5, 8, 10) or c != 8 or terrain.shape != (b, 3, h, w):
            raise ValueError("Unexpected observed frames or terrain")
        stack = torch.cat((image, terrain[:, None].expand(-1, t, -1, -1, -1)), dim=2)
        z = self.net(stack.transpose(1, 2))
        if z.shape != (b, self.hi - self.lo, t, h, w):
            raise ValueError("Unexpected specialist output shape")
        active = z.mean(2) if self.kind == "front" else z[:, :, -1]
        return F.pad(active, (0, 0, 0, 0, self.lo, 7 - self.hi))


def build(c, kind):
    """Create an untrained CPU model with exactly seven returned logit maps."""
    if kind not in KINDS:
        raise ValueError(f"Unknown SwinUNETR-3D arm {kind!r}")
    model = baselines_ts3d.build("swin3d", c)
    if kind == "noarrival":
        model.kind = kind
        return model
    return _Specialist(model.net, kind)
