"""Propagate predictions forward one day at a time on a terrain graph.

The direct head remains available at every horizon. Only the source set of
the extra messages changes between arms. There is no teacher forcing.
"""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2


def neighbors(x, radius):
    if not radius:
        return x.unsqueeze(2)
    b, c, h, w = x.shape
    return F.unfold(x, 2 * radius + 1, padding=radius).reshape(b, c, -1, h, w)


def affinity(terrain, radius):
    """Directed patch edges, with a valid center at every receiver."""
    z = F.avg_pool2d(terrain[:, :1].float(), 8, 8)
    cover = F.interpolate(terrain[:, 2:3].float(), size=z.shape[-2:], mode="nearest")
    src = neighbors(torch.cat((z, cover, torch.ones_like(z)), 1), radius)
    rise = z.unsqueeze(2) - src[:, :1]
    barrier = (cover.unsqueeze(2) != src[:, 1:2]).float()
    d = torch.arange(-radius, radius + 1, device=z.device, dtype=z.dtype)
    distance = (d[:, None].square() + d[None, :].square()).sqrt().flatten()
    logits = 3 * rise - 5 * rise.abs() - .5 * barrier - .6 * distance[None, None, :, None, None]
    return logits.masked_fill(src[:, 2:3] == 0, -torch.inf).softmax(2)


def receive(previous, weights, radius):
    """Two messages capture diffuse and concentrated activity in each patch."""
    x = torch.cat((F.avg_pool2d(previous, 8, 8), F.max_pool2d(previous, 8, 8)), 1)
    incoming = (weights * neighbors(x, radius)).sum(2)
    return F.interpolate(incoming, size=previous.shape[-2:], mode="bilinear", align_corners=False)


class AdvanceGraph(GraphV2):
    def __init__(self, mode):
        super().__init__("v2_plain")
        self.radius = {"self": 0, "near": 1, "far": 2}[mode]
        self.link = nn.Conv2d(4, 24, 3, padding=1, bias=False)
        self.context = nn.Conv2d(24, 4, 1, bias=False)
        self.update = nn.Sequential(nn.Conv2d(12, 12, 1), nn.SiLU(), nn.Conv2d(12, 1, 1))
        # Begin with the direct predictor, then learn the strength and sign
        # of corrections at each receiver without a hard spread constraint.
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

    def rollout(self, logits, current, shared, terrain):
        weights = affinity(terrain, self.radius)
        ctx = self.context(shared)
        # The current heads and D1 are left untouched. D2 receives predicted
        # D1 growth, D3 receives D2, and so on, with gradients through time.
        results = [logits[:, :1].float()]
        active, burned = current.split(1, 1)
        for step, direct in enumerate(logits[:, 1:].split(1, 1), 2):
            prev = results[-1].sigmoid()
            burned = burned + (1 - burned) * prev
            msg = receive(prev, weights, self.radius)
            lead = torch.full_like(prev, step / 5)
            # Include incoming pressure and pressure on still-unburned cells.
            x = torch.cat((ctx, direct.float().sigmoid(), active, prev, burned,
                           msg, msg[:, 1:] * (1 - burned), lead), 1)
            results.append(direct.float() + self.update(x).float())
        return torch.cat(results, 1)

    def forward(self, image, terrain):
        if image.shape[1:3] != (10, 8) or terrain.shape != (len(image), 3, *image.shape[-2:]):
            raise ValueError("Expected ten days and aligned static terrain")
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        delta = latest - mean
        x = torch.cat((image.flatten(1, 2), terrain, peak, mean), 1)
        h1 = self.stem(x)
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, delta), 1))
        ba = self.ba(torch.cat((shared, peak, mean), 1))
        current = torch.cat((af, ba), 1).float().sigmoid()
        signals = torch.cat((current, F.max_pool2d(current, 9, 1, 4)), 1)
        features = self.front_features(torch.cat((shared, delta), 1))
        direct = self.front(features + self.link(signals))
        return torch.cat((af, ba, self.rollout(direct, current, shared, terrain)), 1)
