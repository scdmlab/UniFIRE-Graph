"""Only HistoryV2, extracted from the archived window_worker.py for edge_v4."""
import torch
from torch.nn import functional as F
from graph_v2 import GraphV2

class HistoryV2(GraphV2):
    """Only the most recent L observations enter any temporal calculation."""
    def __init__(self, days, arm):
        if days not in (1, 2, 3, 5, 8, 10) or arm not in ("plain", "graph"):
            raise ValueError((days, arm))
        super().__init__("v2_" + arm)
        self.days = days

    def forward(self, image, terrain):
        if image.ndim != 5 or image.shape[1:3] != (self.days, 8):
            raise ValueError("Window length or band count mismatch")
        if terrain.shape != (image.shape[0], 3, *image.shape[-2:]):
            raise ValueError("Unaligned terrain")
        latest = image[:, -1]
        peak, mean = image.amax(1), image.mean(1)
        change = latest - mean
        # Missing day slots are constant zero ONLY in the stack fed to the
        # first convolution. Keep all relative lag positions and initial
        # weights identical to the 10-day model for the same seed.
        stack = image.flatten(1, 2)
        if self.days < 10:
            stack = F.pad(stack, (0, 0, 0, 0, (10 - self.days) * 8, 0))
        h1 = self.stem(torch.cat((stack, terrain, peak, mean), 1))
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, change), 1))
        ba = self.ba(torch.cat((shared, peak, mean), 1))
        growth = self.front(self.front_features(torch.cat((shared, change), 1)))
        return torch.cat((af, ba, growth), 1)
