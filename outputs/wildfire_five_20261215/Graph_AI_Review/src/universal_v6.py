"""Shared encoder with task-specific evidence; no length-dependent parameters."""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2
from evidence_v6 import evidence


class Universal(GraphV2):
    def __init__(self, kind):
        if kind not in ("plain", "self", "time", "space", "joint"):
            raise ValueError(kind)
        super().__init__("v2_plain")
        self.mode = kind
        if kind != "plain":
            self.heat = nn.Conv2d(8, 24, 1, bias=False)
            self.scar = nn.Conv2d(8, 24, 1, bias=False)
            self.route = nn.Conv2d(8, 24, 1, bias=False)
            self.state = nn.Conv2d(4, 24, 3, padding=1, bias=False)

    def forward(self, image, terrain):
        n, days, bands, h, w = image.shape
        assert days in (10, 8, 5, 3, 2, 1) and bands == 8 and terrain.shape == (n, 3, h, w)
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        delta = latest - mean
        stack = image.flatten(1, 2)
        if days < 10:
            stack = F.pad(stack, (0, 0, 0, 0, (10 - days) * 8, 0))
        h1 = self.stem(torch.cat((stack, terrain, peak, mean), 1))
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        active = burned = shared
        if self.mode != "plain":
            a, b, f = evidence(image, terrain, self.mode)
            active = shared + self.heat(a)
            burned = shared + self.scar(b)
        af = self.af(torch.cat((active, latest, delta), 1))
        ba = self.ba(torch.cat((burned, peak, mean), 1))
        latent = self.front_features(torch.cat((shared, delta), 1))
        if self.mode != "plain":
            # Fully differentiable links. Only spatial/joint nodes can see
            # nearby predicted sources. Temporal and self use local state.
            p = torch.cat((af, ba), 1).float().sigmoid()
            near = F.max_pool2d(p, 9, 1, 4) if self.mode in ("space","joint") else p
            latent = latent + self.state(torch.cat((p, near), 1)) + self.route(f)
        return torch.cat((af, ba, self.front(latent)), 1)
