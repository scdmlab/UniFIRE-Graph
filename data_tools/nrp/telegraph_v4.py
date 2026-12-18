"""Compare local and nonlocal content-matched region graphs on the V2 encoder.

The bottleneck sends two messages per region. Mean features describe regional
context, and channel maxima retain localized responses. Each has independent
edge scores. All three arms share the same trainable projections and gate.
"""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2


def _candidates(h, w, mode, device):
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device),
                          indexing="ij")
    pos = torch.stack([y.flatten(), x.flatten()], dim=-1)
    radius = (pos[:, None] - pos[None, :]).abs().amax(-1)
    if mode == "near":
        return radius == 1
    # Every receiver has a distant candidate, even on a 4x4 smoke-test grid.
    return radius >= min(3, max(h, w) // 2)


def _aggregate(nodes, terrain, size, mode):
    # nodes shape [batch, 2, regions, channels]. Spatial links never cross
    # examples. Per-head cosine affinity is differentiable on selected edges.
    if mode == "self" or nodes.shape[2] == 1:
        return nodes
    with torch.autocast(device_type=nodes.device.type, enabled=False):
        values = nodes.float()
        descriptor = F.normalize(values - values.mean(-1, keepdim=True), dim=-1, eps=1e-5)
        logits = 8.0 * (descriptor @ descriptor.transpose(-1, -2))
        altitude, slope = F.adaptive_avg_pool2d(terrain[:, :2].float(), size).flatten(2).unbind(1)
        cover = F.interpolate(terrain[:, 2:3].float(), size, mode="nearest").flatten(2)[:, 0]
        penalty = (6.0 * (altitude[:, :, None] - altitude[:, None, :]).abs()
                   + (slope[:, :, None] - slope[:, None, :]).abs()
                   + 0.75 * (cover[:, :, None] != cover[:, None, :]))
        candidates = _candidates(*size, mode, nodes.device)
        logits = (logits - penalty[:, None]).masked_fill(~candidates, -torch.inf)
        # Border regions can have fewer than eight valid local neighbors.
        # Invalid entries then remain -inf, contributing exactly zero mass.
        score, index = logits.topk(min(8, nodes.size(2)), dim=-1)
        edges = torch.zeros_like(logits).scatter(-1, index, score.softmax(-1))
        return (edges @ values).to(nodes.dtype)


class TeleGraph(GraphV2):
    """Eight observed days, three task heads, mode in {self, near, far}."""

    def __init__(self, mode):
        if mode not in ("self", "near", "far"):
            raise ValueError(mode)
        super().__init__("v2_plain")
        self.mode = mode
        self.readout = nn.Conv2d(128, 64, 1, bias=False)
        self.receive = nn.Conv2d(64, 64, 1)
        self.strength = nn.Parameter(torch.full((1, 64, 1, 1), 0.05))

    def _region_update(self, features, terrain):
        b, c, h, w = features.shape
        size = (min(16, h), min(16, w))
        mean = F.adaptive_avg_pool2d(features, size)
        peak = F.adaptive_max_pool2d(features, size)
        nodes = torch.stack([mean, peak], 1).flatten(3).transpose(-1, -2)
        incoming = _aggregate(nodes, terrain, size, self.mode)
        paired = incoming.transpose(-1, -2).reshape(b, c * 2, *size)
        residual = self.readout(paired) * self.receive(mean).sigmoid()
        residual = F.interpolate(residual, (h, w), mode="bilinear", align_corners=False)
        return features + self.strength.to(features.dtype) * residual

    def forward(self, image, terrain):
        if image.ndim != 5 or image.shape[1:3] != (10, 8):
            raise ValueError("Expected a ten-frame cache with eight VIIRS channels")
        if terrain.shape != (image.size(0), 3, *image.shape[-2:]):
            raise ValueError("Expected three aligned terrain channels")
        image = image[:, -8:]
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        change = latest - mean
        stack = F.pad(image.flatten(1, 2), (0, 0, 0, 0, 16, 0))
        h1 = self.stem(torch.cat((stack, terrain, peak, mean), 1))
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        h8 = self._region_update(h8, terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, change), 1))
        ba = self.ba(torch.cat((shared, peak, mean), 1))
        growth = self.front(self.front_features(torch.cat((shared, change), 1)))
        return torch.cat((af, ba, growth), 1)
