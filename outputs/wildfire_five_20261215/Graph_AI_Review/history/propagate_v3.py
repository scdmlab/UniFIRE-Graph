"""Weather-free thermal message passing on the TS-SatFire observation window.

Use PropagationNet('self'), PropagationNet('temporal') or PropagationNet('spread').
Each has identical learned weights at matched initialization. Only the source
of the messages changes. All image channels available to the graph are also
supplied directly to the control model.
"""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2


MODES = ("self", "temporal", "spread")


def _heat(x):
    """Soft heat evidence from normalized VIIRS I4, I5, day and night.

    The dual gate discounts cold cloud pixels with a large apparent contrast.
    The constants are heuristic operating points in (kelvin-280)/60 units,
    informed by the training imagery. These scores are not AF ground truth.
    """
    day, d5, night, n5 = x[:, :, 3], x[:, :, 4], x[:, :, 6], x[:, :, 7]
    hot_day = torch.sigmoid(14 * (day - .78)) * torch.sigmoid(16 * (day - d5 - .28))
    hot_night = torch.sigmoid(19 * (night - .25)) * torch.sigmoid(22 * (night - n5 - .11))
    return 1 - (1 - hot_day) * (1 - hot_night)


def _transport(state, terrain, scale):
    """Aggregate directed messages from 3x3 patch neighborhoods at one scale.

    Each source sends its history, recent heat and current activity. A recently
    heated source is given more weight when its receiving patch had less
    historical activity. Sending uphill versus downhill can differ. The
    self-loop and explicit local bypass retain sharp evidence at the receiver.
    """
    shape = state.shape[-2:]
    heat = F.max_pool2d(state, scale, scale)
    h, w = heat.shape[-2:]
    elev = F.avg_pool2d(terrain[:, :1], scale, scale)
    cover = F.interpolate(terrain[:, 2:3], (h, w), mode="nearest")
    fields = torch.cat((heat, elev, cover, torch.ones_like(elev)), 1)
    # Axis 2 indexes the nine possible source patches at each receiver.
    src = F.unfold(fields, 3, padding=1).view(fields.size(0), 7, 9, h, w)
    sent = src[:, :4]
    rise = elev[:, :, None] - src[:, 4:5]
    barrier = (cover[:, :, None] != src[:, 5:6]).float()
    old_dst = heat[:, 0:1, None]
    recent_src = sent[:, 2:3]
    outward = recent_src * (sent[:, 0:1] - old_dst).clamp_min(0)
    logits = 2.0 * recent_src + 1.5 * outward + 3 * rise - 5 * rise.abs() - .35 * barrier
    affinity = logits.masked_fill(src[:, 6:7] == 0, -torch.inf).softmax(2)
    received = (sent * affinity).sum(2)
    return F.interpolate(received, size=shape, mode="bilinear", align_corners=False)


def messages(image, terrain, mode):
    """Return the temporal readout, local evidence and two spatial readouts.

    Temporal nodes summarize same-pixel observations up to the cutoff. The
    control uses only the latest source in its readout and the center patch
    in its two spatial readouts. All modes retain the same ten-day inputs,
    unweighted temporal summaries and resolutions.
    """
    if mode not in MODES:
        raise ValueError(mode)
    heat = _heat(image)
    # Common summaries, capturing the order of evidence seen at a location.
    state = torch.cat((heat[:, :-3].amax(1, keepdim=True),
                       heat.mean(1, keepdim=True),
                       heat[:, -3:].amax(1, keepdim=True),
                       heat[:, -1:]), 1)
    latest = image[:, -1]
    if mode == "self":
        memory = latest
    else:
        # Incoming attention to day t from day s <= t. Heat selects a
        # representative spectrum, while weak evidence favors recent days.
        recency = torch.linspace(-1., 0., heat.size(1), device=heat.device)
        weights = (6 * heat + recency[None, :, None, None]).softmax(1)
        memory = (weights[:, :, None] * image).sum(1)
    spatial = []
    for scale in (2, 8):
        if mode == "spread":
            spatial.append(_transport(state, terrain, scale))
        else:
            center = F.max_pool2d(state, scale, scale)
            spatial.append(F.interpolate(center, size=state.shape[-2:],
                                         mode="bilinear", align_corners=False))
    return torch.cat((memory, state, *spatial), 1)


class PropagationNet(GraphV2):
    """Shared U-Net with a thermal graph and soft AF/BA conditioning.

    All learned message projections, AF/BA-to-growth links and self-only
    residual blocks are present in all three modes. Graph computation occurs
    upstream of the stem and again in the growth branch, independently of
    training labels. No recurrent prediction is fed the true preceding mask.
    """
    def __init__(self, mode="spread"):
        if mode not in MODES:
            raise ValueError(f"Unsupported graph mode: {mode!r}")
        super().__init__("v2_plain")
        self.mode = mode
        self.thermal = nn.Conv2d(20, 24, 1, bias=False)
        self.link = nn.Conv2d(4 + 20, 24, 3, padding=1, bias=False)

    def forward(self, image, terrain):
        if image.ndim != 5 or image.shape[1:3] != (10, 8):
            raise ValueError("Expected [B,10,8,H,W] observations")
        if terrain.shape != (image.size(0), 3, *image.shape[-2:]):
            raise ValueError("Expected aligned [B,3,H,W] terrain")
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        change = latest - mean
        with torch.autocast(device_type=image.device.type, enabled=False):
            evidence = messages(image.float(), terrain.float(), self.mode)
        inputs = torch.cat((image.flatten(1, 2), terrain, peak, mean), 1)
        h1 = self.stem(inputs) + self.thermal(evidence)
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, change), 1))
        ba = self.ba(torch.cat((shared, peak, mean), 1))
        growth = self.front_features(torch.cat((shared, change), 1))
        current = torch.cat((af, ba), 1).float().sigmoid()
        context = torch.cat((current, F.max_pool2d(current, 9, 1, 4), evidence), 1)
        growth = self.front(growth + self.link(context))
        return torch.cat((af, ba, growth), 1)
