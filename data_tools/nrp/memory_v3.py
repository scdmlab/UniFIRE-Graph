"""Use the active-fire classifier as a shared encoder of historical observations.

All variants see the same ten days, unweighted time summaries, local thermal
contrast and current AF/BA predictions. The experiment switches only the
incoming edges of two temporal attention heads.
"""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2, _conv


def observations(image):
    """Explicit heat cues, in addition to the full reflectance and thermal stack."""
    b, t, c, h, w = image.shape
    x = image.reshape(b*t, c, h, w).float()
    hot = x[:, (3, 6)]
    contrast = hot - x[:, (4, 7)]
    bg = F.avg_pool2d(hot, (17, 1), 1, (8, 0), count_include_pad=False)
    bg = F.avg_pool2d(bg, (1, 17), 1, (0, 8), count_include_pad=False)
    return torch.cat((x, contrast, hot-bg), dim=1)


def gather(daily, score, mode):
    """Aggregate evidence with either loops or directed past-to-present edges.

    The first head attends to inferred active fire. The second seeks a cooler
    observation after that activity. Both heads use values from dates <= t.
    The present-day token always remains available to both heads.
    """
    n = daily.size(1)
    if mode == "self":
        return torch.cat((daily[:, -1], daily[:, -1]), 1)
    age = torch.linspace(1., 0., n, device=daily.device).view(1, n, 1, 1, 1)
    activity = score.float().sigmoid()
    # Relative confidence avoids assuming that early logits are calibrated.
    first = (7 * activity - age).softmax(dim=1)
    if mode == "recent":
        second = (5 * activity - 6 * age).softmax(dim=1)
    elif mode == "after":
        earlier = F.pad(first.cumsum(1)[:, :-1], (0, 0, 0, 0, 0, 0, 1, 0))
        second = (3 * earlier - 4 * activity - age).softmax(dim=1)
    else:
        raise ValueError(mode)
    return torch.cat(((daily * first).sum(1), (daily * second).sum(1)), dim=1)


class MemoryGraph(GraphV2):
    def __init__(self, mode):
        if mode not in ("self", "recent", "after"):
            raise ValueError(mode)
        super().__init__("v2_plain")
        self.mode = mode
        self.daily = nn.Sequential(_conv(12, 8), _conv(8, 8))
        self.heat = nn.Conv2d(8, 1, 1, bias=False)
        self.history = nn.Conv2d(16, 24, 1, bias=False)
        self.readout = nn.Conv2d(16, 24, 1, bias=False)
        self.path = nn.Conv2d(20, 24, 3, padding=1, bias=False)

    def forward(self, image, terrain):
        b, t = image.shape[:2]
        if image.shape[1:3] != (10, 8) or terrain.shape != (b, 3, *image.shape[-2:]):
            raise ValueError("Expected ten 8-channel frames and three static channels")
        # Training supplies supervision at the issue date only. Historical
        # logits come from the same learned image encoder and never use labels.
        encoded = self.daily(observations(image))
        logits = self.heat(encoded).unflatten(0, (b, t))
        daily = encoded.unflatten(0, (b, t))
        local = torch.cat((daily.mean(1), daily.amax(1)), dim=1)
        read = gather(daily, logits, self.mode)
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        delta = latest - mean
        x = torch.cat((image.flatten(1, 2), terrain, peak, mean), dim=1)
        h1 = self.stem(x) + self.history(local)
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, delta), 1)) + logits[:, -1]
        ba = self.ba(torch.cat((shared + self.readout(read), peak, mean), 1))
        current = torch.cat((af, ba), dim=1).float().sigmoid()
        context = torch.cat((current, F.max_pool2d(current, 9, 1, 4), read), dim=1)
        latent = self.front_features(torch.cat((shared, delta), 1))
        growth = self.front(latent + self.path(context))
        return torch.cat((af, ba, growth), dim=1)
