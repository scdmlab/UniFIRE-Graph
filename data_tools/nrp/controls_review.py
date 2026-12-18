"""Matched spatial operators and independent single-task V6 Space controls.

All models take the same input as universal_v6.Universal("space"). Each
single-task call to build creates an independent network. Its seven-channel
output has literal zero logits in the unused slots. Slice the active slots
for loss, checkpoint selection and reporting, since logit >= 0 is positive.
"""

import torch
from torch import nn
from torch.nn import functional as F

from evidence_v6 import evidence
from universal_v6 import Universal


class ReviewControl(Universal):
    def __init__(self, kind):
        if kind not in ("pool", "conv", "af", "ba", "front"):
            raise ValueError(f"Unsupported V6 control {kind!r}")
        # Build in exactly the V6 Space order before dropping unused heads.
        super().__init__("space")
        self.kind = kind
        if kind in ("af", "ba"):
            del self.front_features, self.front, self.route, self.state
            if kind == "af":
                del self.ba, self.scar
            else:
                del self.af, self.heat
        if kind == "conv":
            # A per-channel trainable correction to the box filter. No bias,
            # no new cross-channel mixing. At initialization conv equals pool.
            self.depthwise = nn.Conv2d(15, 15, 3, padding=1, groups=15, bias=False)
            nn.init.zeros_(self.depthwise.weight)

    def _ordinary_evidence(self, image, terrain):
        """Replace adaptive 3x3 aggregation with ordinary spatial filters.

        Keep V6's observed inputs, 4x4 patch history, signs, coefficients
        and task projections. Setting neighbor reliability to one removes
        heat-dependent weighting and terrain gating. The BA high-pass is
        already a fixed box-filter operation in V6, so pool leaves it intact.
        The 9x9 max pool on predicted AF/BA is common to both controls and V6.
        """
        active, scar, spread = evidence(image, terrain, "self")
        day_night, contrast, hot, repeat = active.split((2, 2, 1, 3), dim=1)
        memory, sources = spread.split(4, dim=1)
        thermal = image[:, -1, (3, 6)].float()
        fields = torch.cat((thermal, hot, scar, sources), dim=1)
        local = F.avg_pool2d(fields, 3, stride=1, padding=1, count_include_pad=False)
        if self.kind == "conv":
            local = local + self.depthwise(fields)
        background, support, spectrum, incoming = local.split((2, 1, 8, 4), dim=1)
        contrast = contrast + (thermal - background) / 1.1
        support = (support + 0.05 * hot) / 1.05
        scar = scar + 0.5 * (scar - spectrum)
        sources = sources + 0.5 * (incoming - sources)
        return (torch.cat((day_night, contrast, support, repeat), 1),
                scar, torch.cat((memory, sources), 1))

    def forward(self, image, terrain):
        if self.kind == "front":
            # Internal two-channel state is trained through FFPM only. Never
            # supply ground truth or load another specialist's predictions.
            growth = super().forward(image, terrain)[:, 2:]
            return F.pad(growth, (0, 0, 0, 0, 2, 0))

        n, days, bands, h, w = image.shape
        if days not in (1, 2, 3, 5, 8, 10) or bands != 8 or terrain.shape != (n, 3, h, w):
            raise ValueError("Expected V6 VIIRS frames and three aligned terrain channels")
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        delta = latest - mean
        stack = image.flatten(1, 2)
        if days < 10:
            stack = F.pad(stack, (0, 0, 0, 0, (10 - days) * 8, 0))
        h1 = self.stem(torch.cat((stack, terrain, peak, mean), 1))
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))

        if self.kind in ("af", "ba"):
            a, b, _ = evidence(image, terrain, "space")
            if self.kind == "af":
                af = self.af(torch.cat((shared + self.heat(a), latest, delta), 1))
                return F.pad(af, (0, 0, 0, 0, 0, 6))
            ba = self.ba(torch.cat((shared + self.scar(b), peak, mean), 1))
            return F.pad(ba, (0, 0, 0, 0, 1, 5))

        a, b, f = self._ordinary_evidence(image, terrain)
        af = self.af(torch.cat((shared + self.heat(a), latest, delta), 1))
        ba = self.ba(torch.cat((shared + self.scar(b), peak, mean), 1))
        p = torch.cat((af, ba), 1).float().sigmoid()
        near = F.max_pool2d(p, 9, 1, 4)
        latent = self.front_features(torch.cat((shared, delta), 1))
        latent = latent + self.state(torch.cat((p, near), 1)) + self.route(f)
        return torch.cat((af, ba, self.front(latent)), 1)


def build(kind):
    """Create a fresh pool, conv, af, ba or front control with the current RNG seed."""
    return ReviewControl(kind)
