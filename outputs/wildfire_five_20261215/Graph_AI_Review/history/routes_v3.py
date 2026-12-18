"""Task-specific graph relations on a shared weather-free backbone.

The self arm retains local thermal features and the complete image sequence.
The time arm adds the short-history AF and long-history BA relations.
The full arm additionally broadcasts scene activity to growth alone.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2
from lag_v3 import heat, history
from scale_v3 import aggregate, tiles


class TaskRoutes(GraphV2):
    def __init__(self, mode):
        if mode not in ("self", "time", "full"):
            raise ValueError(mode)
        super().__init__("v2_plain")
        self.mode = mode
        self.activity = nn.Conv2d(16, 24, 1, bias=False)
        self.scars = nn.Conv2d(8, 24, 1, bias=False)
        self.link = nn.Conv2d(4, 24, 3, padding=1, bias=False)
        self.calibrate = nn.Sequential(nn.Conv2d(16, 24, 1), nn.SiLU(), nn.Conv2d(24, 10, 1))
        nn.init.zeros_(self.calibrate[-1].bias)

    def forward(self, image, terrain):
        if image.shape[1:3] != (10, 8) or terrain.shape != (len(image), 3, *image.shape[-2:]):
            raise ValueError("Expected ten observed days and three aligned terrain layers")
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

        # Direct the 3-day repeat-heat message to AF and the 10-day
        # heat-weighted spectrum to BA. The growth loss can update both.
        spectrum, repeat = history(image, 0 if self.mode == "self" else 3)
        scar = latest if self.mode == "self" else spectrum
        af = self.af(torch.cat((shared + self.activity(repeat), latest, delta), 1))
        ba = self.ba(torch.cat((shared + self.scars(scar), peak, mean), 1))
        current = torch.cat((af, ba), 1).float().sigmoid()
        state = torch.cat((current, F.max_pool2d(current, 9, 1, 4)), 1)
        latent = self.front_features(torch.cat((shared, delta), 1))
        growth = self.front(latent + self.link(state))

        # The scene relation does not directly recalibrate AF or BA.
        stats = tiles(heat(image.float()))
        incoming = aggregate(stats, "hub" if self.mode == "full" else "self")
        density = torch.log1p(65536 * incoming) / math.log1p(65536)
        fields = self.calibrate(torch.cat((stats, density), 1)).float()
        bias, gain = F.interpolate(fields, size=image.shape[-2:], mode="bilinear",
                                   align_corners=False).chunk(2, 1)
        growth = growth.float() * (1 + .5 * gain.tanh()) + bias
        return torch.cat((af, ba, growth), 1)
