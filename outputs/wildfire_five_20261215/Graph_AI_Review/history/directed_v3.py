"""Spectral history and directional fire-front graphs for TS-SatFire.

All arms retain the complete VIIRS window, the static terrain layers and
the same learned network. 'self' keeps only loops in the new operators,
'time' activates spectral-history edges, and 'space' also activates
directed patch edges on the growth path. No future or target inputs.
"""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2


def _index(x, y):
    return ((x - y) / (x + y).clamp_min(.05)).clamp(-1, 1)


def history(x, temporal):
    """Three directed edge types from observed days to the issue date.

    Incoming messages represent heat, a green reference and a recent
    surface observation. A reference is relative to this ten-day window,
    which need not contain an unburned view. The edge-score coefficients
    are fixed heuristics for normalized VIIRS, not calibrated probabilities.
    """
    red, nir, swir, day, d5, m11, night, n5 = x.unbind(2)
    ndvi, nbr = _index(nir, red), _index(nir, m11)
    dh = (14 * (day - .78)).sigmoid() * (16 * (day - d5 - .28)).sigmoid()
    nh = (19 * (night - .25)).sigmoid() * (22 * (night - n5 - .11)).sigmoid()
    heat = 1 - (1 - dh) * (1 - nh)
    # Pointwise history summaries remain available even without edges.
    local = [heat[:, -1], heat[:, :-2].amax(1), heat[:, -2:].amax(1), heat.mean(1)]

    if temporal:
        age = torch.linspace(1., 0., x.size(1), device=x.device)[None, :, None, None]
        # Downweight missing, very bright and cold observations for surface
        # estimates only. Hot observations have their own incoming edges.
        quality = -8 * (red - .15).relu() - 4 * (-d5).relu() - 2 * heat
        quality = quality.masked_fill((nir == 0) & (red == 0), -20.)
        hot = (7 * heat - age).softmax(1)
        green = (quality + 3 * ndvi + 2 * nbr + age).softmax(1)
        late = (quality - 5 * age).softmax(1)
    else:
        hot = green = late = None

    def read(weights, *fields):
        if weights is None:
            return [v[:, -1] for v in fields]
        return [(v * weights).sum(1) for v in fields]

    sources = (read(hot, heat, day - d5, night - n5, m11)
               + read(green, ndvi, nbr, _index(nir, swir))
               + read(late, nir, red, swir, m11, d5))
    return torch.stack(local + sources, 1)


def _neighbors(x, spacing=1):
    b, c, h, w = x.shape
    return F.unfold(x, 3, dilation=spacing, padding=spacing).reshape(b, c, 9, h, w)


def outward(fields, elevation, scale, spatial):
    """A directed two-hop stencil at each of two spatial resolutions.

    For receiver i and sender j = i - d, inspect earlier heat at i - 2d.
    A chain of older heat, current activity, then unburned surface supports
    movement along d. Only the growth branch uses these spatial messages.
    """
    nodes = F.max_pool2d(fields, scale, scale)
    if spatial:
        z = F.avg_pool2d(elevation, scale, scale)
        src = _neighbors(torch.cat((nodes, z, torch.ones_like(z)), 1))
        behind = _neighbors(nodes[:, 2:3], spacing=2)
        active, burned, old, recent, source_z, valid = src.split(1, dim=1)
        fuel = 1 - nodes[:, 1:2, None]
        rise = z[:, :, None] - source_z
        pressure = active * (1 + behind) + recent * (1 - old)
        score = 2 * active + 1.5 * fuel * pressure + 2 * rise - 4 * rise.abs()
        edges = score.masked_fill(valid == 0, -torch.inf).softmax(2)
        nodes = (edges * src[:, :4]).sum(2)
    return F.interpolate(nodes, size=fields.shape[-2:], mode="bilinear", align_corners=False)


class DirectedNet(GraphV2):
    """Shared encoder with per-date input aggregation and growth-only transport."""
    def __init__(self, mode="space"):
        if mode not in ("self", "time", "space"):
            raise ValueError(mode)
        super().__init__("v2_plain")
        self.mode = mode
        self.encode = nn.Conv2d(16, 24, 1, bias=False)
        self.scar = nn.Conv2d(16, 24, 1, bias=False)
        self.condition = nn.Conv2d(4 + 16 + 8, 24, 3, padding=1, bias=False)

    def forward(self, image, terrain):
        if image.ndim != 5 or image.shape[1:3] != (10, 8):
            raise ValueError("Expected ten observed 8-band frames")
        if terrain.shape != (image.size(0), 3, *image.shape[-2:]):
            raise ValueError("Expected three aligned static terrain bands")
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        change = latest - mean
        signal = history(image.float(), self.mode != "self")
        x = torch.cat((image.flatten(1, 2), terrain, peak, mean), 1)
        h1 = self.stem(x) + self.encode(signal)
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, change), 1))
        ba = self.ba(torch.cat((shared + self.scar(signal), peak, mean), 1))
        current = torch.cat((af, ba), 1).float().sigmoid()
        fields = torch.cat((current, signal[:, 1:3]), 1)
        moves = [outward(fields, terrain[:, :1], k, self.mode == "space") for k in (2, 8)]
        context = torch.cat((current, F.max_pool2d(current, 9, 1, 4), signal, *moves), 1)
        latent = self.front_features(torch.cat((shared, change), 1))
        growth = self.front(latent + self.condition(context))
        return torch.cat((af, ba, growth), 1)
