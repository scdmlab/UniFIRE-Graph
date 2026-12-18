"""Variable-history adapters for the frozen V4 task and region graphs.

The loader supplies exactly L consecutive frames ending at the original anchor.
Only the flattened convolutional stack has empty slots for unavailable days.
"""
import torch
from torch.nn import functional as F

from tasknet_v4 import TaskNet
from telegraph_v4 import TeleGraph
from edge_v4 import EdgeGraph


def _days(days):
    if days not in (10, 8, 5, 3, 2, 1):
        raise ValueError(f"Unsupported VIIRS history length {days}")
    return int(days)


def _head_inputs(net, image, terrain, region_update=None, edge_update=None):
    if image.ndim != 5 or image.shape[1:3] != (net.days, 8):
        raise ValueError(f"Expected exactly {net.days} VIIRS frames with eight bands")
    if terrain.shape != (image.size(0), 3, *image.shape[-2:]):
        raise ValueError("Expected three aligned terrain layers")
    latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
    change = latest - mean
    stack = image.flatten(1, 2)
    if net.days < 10:
        stack = F.pad(stack, (0, 0, 0, 0, 8 * (10 - net.days), 0))
    h1 = net.stem(torch.cat((stack, terrain, peak, mean), 1))
    h2 = net.half_scale(F.avg_pool2d(h1, 2))
    update = edge_update if edge_update is not None else lambda layer, x, t: layer(x, t)
    h4 = update(net.graph4, net.quarter(F.avg_pool2d(h2, 2)), terrain)
    h8 = update(net.graph8, net.eighth(F.avg_pool2d(h4, 2)), terrain)
    if region_update is not None:
        h8 = region_update(h8, terrain)
    d4 = net.decode4(net._fuse(h8, h4))
    d2 = net.decode2(net._fuse(d4, h2))
    shared = net.decode1(net._fuse(d2, h1))
    return (torch.cat((shared, latest, change), 1),
            torch.cat((shared, peak, mean), 1),
            torch.cat((shared, change), 1))


class TaskDays(TaskNet):
    def __init__(self, mode, days):
        super().__init__(mode)
        self.days = _days(days)

    def forward(self, image, terrain):
        af, ba, growth = _head_inputs(self, image, terrain)
        active, burned = self.af[0](af), self.ba[0](ba)
        daily = self.front[0](self.front_features(growth))
        logits = torch.cat((self.af[1](active), self.ba[1](burned), self.front[1](daily)), 1)
        return self.exchange(logits, active, burned, daily)


class TeleDays(TeleGraph):
    def __init__(self, mode, days):
        super().__init__(mode)
        self.days = _days(days)

    def forward(self, image, terrain):
        af, ba, growth = _head_inputs(self, image, terrain, self._region_update)
        return torch.cat((self.af(af), self.ba(ba), self.front(self.front_features(growth))), 1)


class EdgeDays(EdgeGraph):
    def __init__(self, mode, days):
        super().__init__(mode)
        self.days = _days(days)

    def forward(self, image, terrain):
        af, ba, growth = _head_inputs(self, image, terrain, edge_update=self.update)
        return torch.cat((self.af(af), self.ba(ba), self.front(self.front_features(growth))), 1)
