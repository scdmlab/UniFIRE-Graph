"""One weather-free model per seed, evaluated with any of six history lengths."""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2, _conv
from relay_v5 import Relay


class Universal(nn.Module):
    def __init__(self, kind, initial=None):
        super().__init__()
        if kind not in ("plain", "self", "detail", "flow", "relay"):
            raise ValueError(kind)
        self.core = GraphV2("v2_plain")
        if initial is not None:
            self.core.load_state_dict(initial, strict=True)
        self.core.requires_grad_(False)
        # One shared continuous correction for missing history. No per-L weights.
        self.missing = nn.Sequential(_conv(24 + 8 * 3 + 3 + 1, 16), nn.Conv2d(16, 24, 1))
        nn.init.zeros_(self.missing[-1].weight)
        nn.init.zeros_(self.missing[-1].bias)
        for branch in (self.core.ba, self.core.front_features, self.core.front):
            branch.requires_grad_(True)
        self.edge = None if kind == "plain" else Relay(kind)

    def forward(self, image, terrain):
        n, days, bands, h, w = image.shape
        assert days in (10, 8, 5, 3, 2, 1) and bands == 8 and terrain.shape == (n, 3, h, w)
        m = self.core
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        change = latest - mean
        stack = image.flatten(1, 2)
        if days < 10:
            stack = F.pad(stack, (0, 0, 0, 0, (10 - days) * 8, 0))
        h1 = m.stem(torch.cat((stack, terrain, peak, mean), 1))
        if days < 10:
            gap = 1.0 - days / 10
            inputs = torch.cat((h1, latest, peak, mean, terrain,
                                image.new_full((n, 1, h, w), gap)), 1)
            h1 = h1 + (gap ** 0.5) * self.missing(inputs)
        h2 = m.half_scale(F.avg_pool2d(h1, 2))
        h4 = m.graph4(m.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = m.graph8(m.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = m.decode4(m._fuse(h8, h4))
        d2 = m.decode2(m._fuse(d4, h2))
        shared = m.decode1(m._fuse(d2, h1))
        af = m.af(torch.cat((shared, latest, change), 1))
        ba = m.ba(torch.cat((shared, peak, mean), 1))
        growth = m.front(m.front_features(torch.cat((shared, change), 1)))
        base = torch.cat((af, ba, growth), 1)
        if self.edge is None:
            return base
        delta = self.edge(shared, image, terrain, base)
        return torch.cat((af, base[:, 1:] + delta), 1)
