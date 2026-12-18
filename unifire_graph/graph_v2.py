"""Weather-free graph U-Net variants for the TS-SatFire 10-day / 5-day protocol.

All variants take only the ten VIIRS frames and three static terrain channels.
They return logits for current AF, current BA, and five daily *increments*.
No labels or future imagery enter the model, including during recurrent training.
"""

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("v2_plain", "v2_graph", "v2_coupled", "v2_rollout")


def _conv(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(4, outputs),
        nn.GELU(),
    )


def _block(inputs, outputs):
    return nn.Sequential(_conv(inputs, outputs), _conv(outputs, outputs))


def _classifier(inputs, outputs):
    layer = nn.Conv2d(inputs, outputs, 1)
    # Start on the background side of the threshold for sparse fire masks.
    nn.init.constant_(layer.bias, -2.0)
    return layer


class TerrainResidual(nn.Module):
    """Mix local and gated neighbor features at a fixed patch resolution.

    The no-graph ablation keeps all the same trainable transformations and
    replaces the normalized neighbor aggregate with each patch's own message.
    """

    def __init__(self, channels, use_graph):
        super().__init__()
        self.use_graph = use_graph
        self.values = nn.Conv2d(channels, channels, 1, bias=False)
        self.gate = nn.Conv2d(channels, channels, 1)
        self.mix = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, bias=False),
            nn.GroupNorm(4, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )

    @staticmethod
    def aggregate(messages, terrain):
        h, w = messages.shape[-2:]
        # Elevation and slope are normalized continuous variables. Preserve
        # categorical land cover codes by nearest-neighbor sampling.
        z, slope = F.adaptive_avg_pool2d(terrain[:, :2].float(), (h, w)).split(1, 1)
        land = F.interpolate(terrain[:, 2:3].float(), size=(h, w), mode="nearest")
        fields = F.pad(torch.cat((z, slope, land, torch.ones_like(z)), 1), (1, 1, 1, 1))
        padded = F.pad(messages, (1, 1, 1, 1))
        summed = torch.zeros_like(messages)
        degree = torch.zeros_like(z)
        for i, j in ((0, 1), (2, 1), (1, 0), (1, 2)):
            window = (..., slice(i, i + h), slice(j, j + w))
            zn, sn, ln, present = fields[window].split(1, 1)
            distance = 8 * (zn - z).abs() + (sn - slope).abs() + 0.5 * (ln != land)
            weight = present * torch.exp(-distance)
            summed = summed + weight * padded[window]
            degree = degree + weight
        return (summed / degree.clamp_min(1e-8)).to(messages.dtype)

    def forward(self, x, terrain):
        msg = self.values(x) * self.gate(x).sigmoid()
        if self.use_graph:
            msg = self.aggregate(msg, terrain)
        return x + self.mix(torch.cat((x, msg), dim=1))


class GraphV2(nn.Module):
    """Shared multiscale encoder and three task-specific prediction branches."""

    def __init__(self, kind="v2_graph"):
        super().__init__()
        if kind not in VARIANTS:
            raise ValueError(f"Unknown GraphV2 variant {kind!r}")
        self.kind = kind
        use_graph = kind != "v2_plain"
        # The complete temporal stack reaches the high-resolution skips.
        self.stem = _block(10 * 8 + 3 + 2 * 8, 24)
        self.half_scale = _block(24, 32)
        self.quarter = _block(32, 48)
        self.eighth = _block(48, 64)
        self.graph4 = TerrainResidual(48, use_graph)
        self.graph8 = TerrainResidual(64, use_graph)
        self.decode4 = _block(64 + 48, 48)
        self.decode2 = _block(48 + 32, 32)
        self.decode1 = _block(32 + 24, 24)
        self.af = nn.Sequential(_block(24 + 16, 16), _classifier(16, 1))
        self.ba = nn.Sequential(_block(24 + 16, 16), _classifier(16, 1))
        self.front_features = _conv(24 + 8, 24)
        self.front = nn.Sequential(_conv(24, 24), _classifier(24, 5))
        # Instantiate added modules last so matched seeds give identical
        # initial weights for the shared network in every ablation.
        if kind in ("v2_coupled", "v2_rollout"):
            self.link = nn.Conv2d(4, 24, 3, padding=1, bias=False)
        if kind == "v2_rollout":
            self.correction = nn.Sequential(
                nn.Conv2d(5, 8, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(8, 1, 1, bias=False),
            )

    @staticmethod
    def _fuse(x, skip):
        up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((up, skip), dim=1)

    def _rollout(self, direct, current_ba):
        # Keep D1 and the direct D2-D5 path. Allow a shared local update to
        # adjust each later day using only earlier predicted states.
        daily = direct.split(1, dim=1)
        outputs = [daily[0]]
        state = current_ba.float()
        for forecast in daily[1:]:
            previous = outputs[-1].float().sigmoid()
            state = state + (1 - state) * previous
            evidence = torch.cat(
                (forecast.float().sigmoid(), previous, F.max_pool2d(previous, 9, 1, 4),
                 state, F.max_pool2d(state, 9, 1, 4)),
                dim=1,
            )
            outputs.append(forecast + self.correction(evidence))
        return torch.cat(outputs, dim=1)

    def forward(self, image, terrain):
        if image.ndim != 5 or image.shape[1:3] != (10, 8):
            raise ValueError("Expected [batch,10,8,height,width] VIIRS input")
        if terrain.shape != (image.shape[0], 3, *image.shape[-2:]):
            raise ValueError("Expected aligned [batch,3,height,width] terrain")
        latest = image[:, -1]
        peak = image.amax(dim=1)
        mean = image.mean(dim=1)
        change = latest - mean
        x = torch.cat((image.flatten(1, 2), terrain, peak, mean), dim=1)
        h1 = self.stem(x)
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, change), dim=1))
        ba = self.ba(torch.cat((shared, peak, mean), dim=1))
        features = self.front_features(torch.cat((shared, change), dim=1))
        if self.kind in ("v2_coupled", "v2_rollout"):
            current = torch.cat((af, ba), dim=1).float().sigmoid()
            context = torch.cat((current, F.max_pool2d(current, 9, 1, 4)), dim=1)
            features = features + self.link(context)
        growth = self.front(features)
        if self.kind == "v2_rollout":
            growth = self._rollout(growth, current[:, 1:2])
        return torch.cat((af, ba, growth), dim=1)
