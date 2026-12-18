"""Learning spatial messages between pixels on the 10 observed VIIRS days.

The self, short and wide models differ only in the neighborhood operator.
In particular the self-only control retains all convolutions, terrain, thermal
features, preliminary logits, sender/receiver projections and residual heads.
"""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2, _conv


MODES = ("self", "short", "wide")


def _mean(x, k):
    return F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)


def _anomalies(image):
    """Contrast the two daily I4 bands with the surrounding scene.

    Two one-dimensional averages implement a 17-by-17 background window.
    All modes get the same contrasts and short- and long-term statistics.
    """
    x = torch.cat((image[:, :, 3], image[:, :, 6]), dim=1).float()
    bg = F.avg_pool2d(x, (1, 17), stride=1, padding=(0, 8), count_include_pad=False)
    bg = F.avg_pool2d(bg, (17, 1), stride=1, padding=(8, 0), count_include_pad=False)
    day, night = (x - bg).chunk(2, 1)
    strongest = torch.maximum(day, night)
    now = _mean(strongest[:, -1:], 3)
    peak = _mean(strongest.amax(1, keepdim=True), 3)
    return torch.cat((day[:, -1:], night[:, -1:], day.amax(1, keepdim=True),
                      night.amax(1, keepdim=True), day.mean(1, keepdim=True),
                      night.mean(1, keepdim=True), strongest[:, :-3].amax(1, keepdim=True),
                      strongest[:, -3:].amax(1, keepdim=True), now, peak), dim=1)


class PixelMessages(nn.Module):
    """Factorized positive edge attention over two square neighborhoods.

    For head h and radius r, the directed edge from j to i has weight
        A(i,j,h) = sum_s query(i,h,s) * key(j,h,s), j in N_r(i).
    Each node receives a weighted mean with a small zero-message prior.
    Pooling the key/value products before reducing over the receiver query
    avoids materializing a dense adjacency matrix. The wide branch pools
    source pixels by 8x8 tiles and covers a 5x5 neighborhood of those tiles.
    """

    def __init__(self, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.project = nn.Conv2d(24 + 10 + 3 + 2, 16, 1)

    def neighborhoods(self, payload):
        if self.mode == "self":
            return payload, payload
        near = _mean(payload, 3)
        if self.mode == "short":
            return near, _mean(payload, 7)
        tiles = F.avg_pool2d(payload, 8, 8)
        wide = _mean(tiles, 5)
        return near, F.interpolate(wide, size=payload.shape[-2:], mode="nearest")

    def forward(self, shared, thermal, terrain, current):
        b, _, h, w = shared.shape
        raw = self.project(torch.cat((shared, thermal, terrain, current), 1))
        q, k, value = raw.float().split((4, 4, 8), dim=1)
        # Head 0 attends to current activity, head 1 to evidence of past fire.
        # Two learned affinity components per head let the receiver mix
        # activity-conditioned and unrestricted context.
        q = q.reshape(b, 2, 2, h, w).softmax(2)
        k = k.reshape(b, 2, 2, h, w)
        active = k[:, :, 0].sigmoid() * (.02 + current)
        keys = torch.stack((active, k[:, :, 1].sigmoid()), dim=2)
        value = value.reshape(b, 2, 4, h, w)
        payload = torch.cat((value, current[:, :, None]), dim=2)
        payload = torch.cat((payload, torch.ones_like(current[:, :, None])), dim=2)
        payload = (keys.unsqueeze(3) * payload.unsqueeze(2)).flatten(1, 3)

        def receive(fields):
            weighted = (q.unsqueeze(3) * fields.reshape(b, 2, 2, 6, h, w)).sum(2)
            return (weighted[:, :, :5] / (weighted[:, :, 5:] + .03)).flatten(1, 2)

        return torch.cat([receive(x) for x in self.neighborhoods(payload)], dim=1)


class FluxNet(GraphV2):
    """Shared multiscale encoder followed by a full-resolution pixel graph."""

    def __init__(self, mode="wide"):
        super().__init__("v2_plain")
        self.mode = mode
        self.thermal = nn.Conv2d(10, 24, 1, bias=False)
        self.messages = PixelMessages(mode)
        self.refine = nn.Sequential(_conv(24 + 20 + 2 + 10, 16), nn.Conv2d(16, 2, 1))
        self.link = nn.Conv2d(20 + 4, 24, 1, bias=False)

    def forward(self, image, terrain):
        if image.ndim != 5 or image.shape[1:3] != (10, 8):
            raise ValueError("Expected ten observed 8-channel VIIRS frames")
        if terrain.shape != (image.size(0), 3, *image.shape[-2:]):
            raise ValueError("Expected three aligned terrain channels")
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        change = latest - mean
        thermal = _anomalies(image)
        x = torch.cat((image.flatten(1, 2), terrain, peak, mean), 1)
        h1 = self.stem(x) + self.thermal(thermal)
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, change), 1))
        ba = self.ba(torch.cat((shared, peak, mean), 1))
        provisional = torch.cat((af, ba), dim=1)
        current = provisional.float().sigmoid()
        msg = self.messages(shared, thermal, terrain, current)
        corrected = provisional + self.refine(torch.cat((shared, msg, current, thermal), 1))
        p = corrected.float().sigmoid()
        growth = self.front_features(torch.cat((shared, change), 1))
        local = F.max_pool2d(p, 9, 1, 4)
        growth = self.front(growth + self.link(torch.cat((msg, p, local), 1)))
        return torch.cat((corrected, growth), dim=1)
