"""Parameter-free, task-specific readouts from observed VIIRS and terrain."""

import torch
from torch.nn import functional as F


def _mean(x):
    # A self-loop plus all valid adjacent nodes, without wrap or padding mass.
    return F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)


def _patch_time(heat, use_time):
    """V3 patch nodes with at most three strictly earlier dates per receiver."""
    h = F.max_pool2d(heat, 4, ceil_mode=True)
    prev = h
    if use_time:
        # Each window ends one day before its receiver. Day one has only self.
        prior = F.pad(h[:, None, :-1], (0, 0, 0, 0, 2, 0), value=-1.)
        received = F.max_pool3d(prior, (3, 1, 1), stride=1).squeeze(1)
        prev = torch.cat((h[:, :1], received), 1)
    repeat = h * (4 * (prev - 1)).exp()
    fresh, fading = h * (1 - prev), prev * (1 - h)
    # Even a self-only node retains the common full-window summaries.
    recent = lambda x: x[:, -3:].mean(1, keepdim=True)
    patch = torch.cat((repeat[:, -1:], recent(repeat), repeat.amax(1, keepdim=True),
                       h[:, -1:], recent(h), h.mean(1, keepdim=True), h.amax(1, keepdim=True),
                       fresh[:, -1:], fading[:, -1:], recent(fresh), recent(fading)), 1)
    return F.interpolate(patch, heat.shape[-2:], mode="bilinear", align_corners=False)


def evidence(image, terrain, mode):
    """Return three [B,8,H,W] tensors in AF, BA, spread order.

    Every arm keeps the same pixel observations and 4x4 patch statistics.
    Time changes the sending dates. Space changes the pixel neighborhood.
    A single date disables temporal edges for both time and joint.
    """
    if mode not in ("self", "time", "space", "joint"):
        raise ValueError(mode)
    if image.ndim != 5 or image.size(2) != 8 or image.size(1) not in (1, 2, 3, 5, 8, 10):
        raise ValueError("Expected [B,L,8,H,W] for L in (1,2,3,5,8,10)")
    if terrain.shape != (image.size(0), 3, *image.shape[-2:]):
        raise ValueError("Expected three aligned terrain layers")
    use_time = image.size(1) > 1 and mode in ("time", "joint")
    use_space = mode in ("space", "joint")

    # Normalized day/night I4 and I4-I5 soft heat cues used in lag_v3.
    d, d5, n, n5 = (image[:, :, j].float() for j in (3, 4, 6, 7))
    day = (14 * (d - .78)).sigmoid() * (16 * (d - d5 - .28)).sigmoid()
    night = (19 * (n - .25)).sigmoid() * (22 * (n - n5 - .11)).sigmoid()
    heat = 1 - (1 - day) * (1 - night)
    repeat, spread = _patch_time(heat, use_time).split((3, 8), 1)
    scar = image[:, -1].float()
    if use_time:
        age = torch.linspace(-1., 0., image.size(1), device=image.device)
        weight = (6 * heat + age[None, :, None, None]).softmax(1)
        scar = (image * weight.unsqueeze(2)).sum(1)

    hot = heat[:, -1:]
    support = hot
    contrast = torch.cat((d[:, -1:] - d5[:, -1:], n[:, -1:] - n5[:, -1:]), 1)
    if use_space:
        # Hot senders supply support, cool senders estimate local background.
        thermal = torch.cat((d[:, -1:], n[:, -1:]), 1)
        cool = (1 - hot).square()
        stats = _mean(torch.cat((hot, hot.square(), cool, cool * thermal), 1))
        mass, power, cold, background = stats.split((1, 1, 1, 2), 1)
        support = (power + .05 * hot) / (mass + .05)
        contrast = contrast + (cold * thermal - background) / (cold + .1)

        # Signed boundary detail for BA. Terrain differences reduce exchange
        # of source evidence for the front. Retain all four local heat summaries.
        scar = scar + .5 * (scar - _mean(scar))
        topo = terrain[:, :2].float()
        dz, ds = (topo - _mean(topo)).abs().split(1, 1)
        gate = .5 * torch.exp(-8 * dz - ds)
        state, sources = spread.split(4, 1)
        spread = torch.cat((state, sources + gate * (_mean(sources) - sources)), 1)
    af = torch.cat((day[:, -1:], night[:, -1:], contrast, support, repeat), 1)
    return af, scar, spread
