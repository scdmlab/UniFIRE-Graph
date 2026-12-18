"""Hierarchical thermal graph for scene-dependent growth and burned area.

The per-tile signals are identical in each arm. Only the message route changes
from independent tiles to a local grid or a single scene hub. Neither a fire
identifier nor a future observation is supplied to the network.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2


def heat_map(x):
    d, d5, n, n5 = (x[:, :, j] for j in (3, 4, 6, 7))
    day = (14 * (d - .78)).sigmoid() * (16 * (d - d5 - .28)).sigmoid()
    night = (19 * (n - .25)).sigmoid() * (22 * (n - n5 - .11)).sigmoid()
    return 1 - (1 - day) * (1 - night)


def tiles(h):
    hot = ((h - .4) * 5).clamp(0, 1)
    past = hot[:, :-2].amax(1, keepdim=True)
    recent = hot[:, -2:].amax(1, keepdim=True)
    stats = torch.cat((hot[:, -1:], hot[:, -2:-1], recent * (1 - past),
                       recent * past, past, hot.amax(1, keepdim=True),
                       hot.mean(1, keepdim=True),
                       hot[:, -4:-2].amax(1, keepdim=True)), dim=1)
    return F.avg_pool2d(stats, 16, 16)


def aggregate(x, mode):
    if mode == "self":
        return x
    if mode == "grid":
        return F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
    if mode == "hub":
        # All tiles send to their scene hub. Its degree-normalized message
        # is broadcast to receivers in that scene alone.
        return x.mean((-1, -2), keepdim=True).expand_as(x)
    raise ValueError(mode)


class ScaleGraph(GraphV2):
    def __init__(self, mode):
        super().__init__("v2_plain")
        if mode not in ("self", "grid", "hub"):
            raise ValueError(mode)
        self.mode = mode
        self.history = nn.Conv2d(8, 24, 1, bias=False)
        self.link = nn.Conv2d(4, 24, 3, padding=1, bias=False)
        # Each tile keeps its own raw density alongside the log-density
        # message. Separate output adjustments for BA and all five horizons.
        self.adjust = nn.Sequential(nn.Conv2d(16, 24, 1), nn.SiLU(),
                                    nn.Conv2d(24, 12, 1))
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, image, terrain):
        if image.shape[1:3] != (10, 8) or terrain.shape != (len(image), 3, *image.shape[-2:]):
            raise ValueError("Expected 10 observed days with aligned terrain")
        heat = heat_map(image.float())
        summary = tiles(heat)
        received = aggregate(summary, self.mode)
        message = torch.log1p(65536 * received) / math.log1p(65536)
        coarse = self.adjust(torch.cat((summary, message), 1)).float()
        bias, gain = F.interpolate(coarse, size=image.shape[-2:], mode="bilinear",
                                   align_corners=False).chunk(2, 1)
        def adjust(z, lo, hi):
            return z.float() * (1 + .5 * gain[:, lo:hi].tanh()) + bias[:, lo:hi]

        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        change = latest - mean
        age = torch.linspace(-1., 0., 10, device=image.device)[None, :, None, None]
        spectrum = (image * (heat * 6 + age).softmax(1)[:, :, None]).sum(1)
        x = torch.cat((image.flatten(1, 2), terrain, peak, mean), 1)
        h1 = self.stem(x) + self.history(spectrum)
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, change), 1))
        ba = adjust(self.ba(torch.cat((shared, peak, mean), 1)), 0, 1)
        current = torch.cat((af, ba), 1).float().sigmoid()
        context = torch.cat((current, F.max_pool2d(current, 9, 1, 4)), 1)
        features = self.front_features(torch.cat((shared, change), 1))
        growth = adjust(self.front(features + self.link(context)), 1, 6)
        return torch.cat((af, ba, growth), 1)
