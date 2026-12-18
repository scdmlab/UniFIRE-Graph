"""Single-pass BA and daily fire-front residuals on the V6 logits."""

import torch
from torch import nn
from torch.nn import functional as F


def _neighbors(x):
    return F.unfold(x, 3, padding=1).view(*x.shape[:2], 9, *x.shape[-2:])


def _graph(terrain, active, burned, do_scar, do_range):
    """Shared 4x4 patch geometry. All edges stay within the observed tile."""
    topo = F.avg_pool2d(terrain[:, :2].float(), 4, ceil_mode=True)
    cover = F.interpolate(terrain[:, 2:3].float(), topo.shape[-2:], mode="nearest")
    a = F.max_pool2d(active, 4, ceil_mode=True)
    b = F.avg_pool2d(burned, 4, ceil_mode=True)
    fields = torch.cat((topo, cover, a, b, torch.ones_like(a)), 1)
    zs, ss, cs, fire, scar, valid = _neighbors(fields).split(1, 1)
    rise = topo[:, :1, None] - zs
    cost = 8 * rise.abs() + (topo[:, 1:, None] - ss).abs() + .5 * (cover[:, :, None] != cs)
    score = (-cost).masked_fill(valid == 0, -torch.inf)

    def up(x):
        return F.interpolate(x, active.shape[-2:], mode="bilinear", align_corners=False)

    prior = up((score.softmax(2) * scar).sum(2)) if do_scar else burned
    if not do_range:
        return prior, active, burned

    # Direct messages from active or burned patches toward less burned
    # receivers. Recursion extends the range without using future imagery.
    outward = (scar - b.unsqueeze(2)).clamp_min(0)
    edge = (score + 2 * rise + 2 * fire + 2 * outward).softmax(2)
    first = (edge * torch.cat((fire, scar), 1)).sum(2)
    second = (edge * _neighbors(first)).sum(2)
    third = (edge * _neighbors(second)).sum(2)
    daily = torch.stack((first, (first + second) / 2, second,
                         (second + third) / 2, third), 2)
    af, ba = up(daily.flatten(1, 2)).chunk(2, 1)
    return prior, af, ba


def _scar_features(image, active, burned, prior, use_graph):
    # Normalized VIIRS day/night I4 and I4-I5 heat evidence, as in V6.
    d, d5, n, n5 = (image[:, :, i].float() for i in (3, 4, 6, 7))
    day = (14 * (d - .78)).sigmoid() * (16 * (d - d5 - .28)).sigmoid()
    night = (19 * (n - .25)).sigmoid() * (22 * (n - n5 - .11)).sigmoid()
    heat = 1 - (1 - day) * (1 - night)
    length = image.size(1)
    k = {1: 1, 2: 1, 3: 2, 5: 4, 8: 6, 10: 8}[length]
    recent = heat[:, -k:].amax(1, keepdim=True)
    peak = heat.amax(1, keepdim=True)
    weak = (1 - active) * (1 - recent)
    # Local control measures BA without nearby corroboration. Graph arms
    # discount this warning if similar terrain also carries BA evidence.
    warning = burned * weak
    if use_graph:
        warning = warning * (1 - prior)
        if length > k:
            # Compare earlier reflectance with the recent window. This is a
            # local anomaly cue, with no second pass through the encoder.
            ref = image[:, :, :2].float()
            shift = (ref[:, :-k].mean(1) - ref[:, -k:].mean(1)).abs().mean(1, keepdim=True)
            warning = warning * (1 + (3 * shift).clamp_max(1)) * (1 - .5 * peak)
    support = (1 - burned) * prior * peak
    return torch.cat((burned, active, heat[:, -1:], recent, peak,
                      burned * (1 - burned), warning, support), 1)


class Refine(nn.Module):
    """Return six additive logits for BA and D1-D5. AF is left to the caller."""

    def __init__(self, mode):
        super().__init__()
        if mode not in ("local", "scar", "range", "fused"):
            raise ValueError(mode)
        self.mode = mode
        self.ba = nn.Sequential(nn.Conv2d(8, 12, 1), nn.SiLU(), nn.Conv2d(12, 1, 1))
        # Independent daily readouts, each seeing six values at the receiver.
        self.front = nn.Sequential(nn.Conv2d(30, 40, 1, groups=5), nn.SiLU(),
                                   nn.Conv2d(40, 5, 1, groups=5))
        for head in (self.ba, self.front):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, image, terrain, base):
        active, burned, growth = base.float().sigmoid().split((1, 1, 5), 1)
        use_scar = self.mode in ("scar", "fused")
        use_range = self.mode in ("range", "fused")
        prior, af, ba = burned, active, burned
        if use_scar or use_range:
            prior, af, ba = _graph(terrain, active, burned, use_scar, use_range)
        scar = _scar_features(image, active, burned, prior, use_scar)

        # Soften incoming evidence on already burned pixels. Previous days
        # here are the original V6 predictions, never ground truth.
        previous = growth.cumsum(1) - growth
        eligible = (1 - burned) * torch.exp(-previous)
        features = torch.stack((growth, previous, active.expand_as(growth),
                                burned.expand_as(growth), eligible * af, eligible * ba), 2)
        dtype = self.ba[0].weight.dtype
        return torch.cat((self.ba(scar.to(dtype)),
                          self.front(features.flatten(1, 2).to(dtype))), 1)
