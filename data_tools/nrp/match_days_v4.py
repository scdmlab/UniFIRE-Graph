"""V4 patch correspondence on the last L observed dates from a cropped cache."""
import torch
from torch.nn import functional as F

from matchgraph_v4 import MatchGraph


class MatchDays(MatchGraph):
    """Keep the frozen eight-day model's initialization and lag convention."""

    def __init__(self, mode, days):
        if days not in (1, 2, 3, 5, 8, 10):
            raise ValueError(f"Unsupported history length {days}")
        super().__init__(mode)
        self.days = days
        self.register_buffer("age", torch.arange(days - 1., 0., -1.).view(1, days - 1, 1, 1, 1))

    def receive(self, nodes, heat):
        # With no earlier observations, every route has exactly one self-loop.
        if self.days == 1:
            return nodes[:, -1]
        return super().receive(nodes, heat)

    def forward(self, image, terrain):
        if image.ndim != 5 or image.shape[1:3] != (self.days, 8):
            raise ValueError(f"Expected [B,{self.days},8,H,W] input")
        if terrain.shape != (image.size(0), 3, *image.shape[-2:]):
            raise ValueError("Expected three aligned terrain channels")
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        change = latest - mean
        # Only the stem sees zero placeholders. All matching and statistics
        # operate directly on the selected observations, without padding.
        stack = image.flatten(1, 2)
        if self.days < 10:
            stack = F.pad(stack, (0, 0, 0, 0, 8 * (10 - self.days), 0))
        h1 = self.stem(torch.cat((stack, terrain, peak, mean), 1))
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h4 = h4 + self.correspondence(image)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, change), 1))
        ba = self.ba(torch.cat((shared, peak, mean), 1))
        growth = self.front(self.front_features(torch.cat((shared, change), 1)))
        return torch.cat((af, ba, growth), 1)
