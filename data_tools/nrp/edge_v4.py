"""Dynamic, signed spatial graph filters with an exact 8-day Plain control."""
import torch
from torch.nn import functional as F
from window_worker import HistoryV2


class EdgeGraph(HistoryV2):
    """A feature- and terrain-weighted graph Laplacian at two resolutions."""
    def __init__(self, mode):
        super().__init__(8, "plain")
        if mode not in ("self", "smooth", "detail"):
            raise ValueError(mode)
        self.mode = mode

    def update(self, block, x, terrain):
        if self.mode == "self":
            return block(x, terrain)
        h, w = x.shape[-2:]
        m = block.values(x) * block.gate(x).sigmoid()
        # The graph changes with the current encoded image. No second
        # trainable transform and no gradient through edge selection.
        with torch.no_grad():
            y = F.normalize(x.float(), dim=1)
            z = F.adaptive_avg_pool2d(terrain[:, :2].float(), (h, w))
            land = F.interpolate(terrain[:, 2:3].float(), size=(h, w), mode="nearest")
            def adjacent(t):
                return F.unfold(t, 3, padding=1).view(len(x), t.size(1), 9, h, w)
            valid = adjacent(torch.ones_like(land))
            valid[:, :, 4] = 0
            cos = (y.unsqueeze(2) * adjacent(y)).sum(1, keepdim=True)
            dz, ds = (z.unsqueeze(2) - adjacent(z)).abs().split(1, 1)
            cross = (land.unsqueeze(2) != adjacent(land)).float()
            weight = valid * torch.exp(3*(cos-1) - 8*dz - ds - .5*cross)
            # Diffuse within regions or emphasize contrasts across boundaries.
            if self.mode == "detail":
                weight = valid - weight
            weight = weight / (1.0 + weight.sum(2, keepdim=True))
        residual = (weight * (adjacent(m.float()) - m.float().unsqueeze(2))).sum(2)
        updated = m + (0.5 if self.mode == "smooth" else -0.5)*residual.to(m.dtype)
        return x + block.mix(torch.cat((x, updated), 1))

    def forward(self, image, terrain):
        if self.mode == "self":
            return super().forward(image, terrain)
        if image.shape[1:3] != (8, 8):
            raise ValueError("8 days of 8 VIIRS bands required")
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        change = latest - mean
        stack = F.pad(image.flatten(1, 2), (0, 0, 0, 0, 16, 0))
        h1 = self.stem(torch.cat((stack, terrain, peak, mean), 1))
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.update(self.graph4, self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.update(self.graph8, self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        f = self.decode1(self._fuse(d2, h1))
        return torch.cat((self.af(torch.cat((f, latest, change), 1)),
                          self.ba(torch.cat((f, peak, mean), 1)),
                          self.front(self.front_features(torch.cat((f, change), 1)))), 1)
