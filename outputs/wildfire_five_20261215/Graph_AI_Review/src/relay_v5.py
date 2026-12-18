"""Matched patch-graph adapters for BA and the five daily fire increments."""

import torch
from torch import nn
from torch.nn import functional as F


def _history(image):
    """Current heat and three local summaries of strictly earlier VIIRS dates."""
    day, d5, night, n5 = (image[:, :, i].float() for i in (3, 4, 6, 7))
    # Same soft I4 / I4-I5 evidence as propagate_v3, evaluated before pooling.
    d = (14 * (day - .78)).sigmoid() * (16 * (day - d5 - .28)).sigmoid()
    n = (19 * (night - .25)).sigmoid() * (22 * (night - n5 - .11)).sigmoid()
    heat = F.max_pool2d(1 - (1 - d) * (1 - n), 4, ceil_mode=True)
    today = heat[:, -1:]
    if heat.size(1) == 1:
        return today, torch.zeros_like(today).expand(-1, 3, -1, -1)
    past = heat[:, :-1]
    age = torch.arange(past.size(1), 0, -1, device=image.device, dtype=torch.float32)
    recent = (past * (-.5 * age).softmax(0)[None, :, None, None]).sum(1, keepdim=True)
    return today, torch.cat((recent, past.mean(1, keepdim=True), past.amax(1, keepdim=True)), 1)


def _neighbors(x):
    b, c, h, w = x.shape
    return F.unfold(x, 3, padding=1).view(b, c, 9, h, w)


class Relay(nn.Module):
    """Return additive [BA,D1,...,D5] logits. The caller retains the AF logit.

    All arms see identical local features. Detail sharpens today's patch
    boundaries. Flow sends past heat to neighboring issue-date patches.
    Relay enables both routes in a single pointwise readout.
    """

    def __init__(self, mode):
        super().__init__()
        if mode not in ("self", "detail", "flow", "relay"):
            raise ValueError(mode)
        self.mode = mode
        self.local = nn.Conv2d(24 + 7, 16, 1)
        self.node = nn.Conv2d(24 + 7, 8, 1)
        self.receive = nn.Conv2d(8 + 1 + 3, 16, 1, bias=False)
        self.out = nn.Conv2d(16, 6, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _route(self, node, today, past, terrain, ba, has_past):
        detail = self.mode in ("detail", "relay")
        flow = has_past and self.mode in ("flow", "relay")
        if not (detail or flow):
            return node, past
        z, slope = F.avg_pool2d(terrain[:, :2].float(), 4, ceil_mode=True).split(1, 1)
        cover = F.interpolate(terrain[:, 2:3].float(), z.shape[-2:], mode="nearest")
        fields = torch.cat((z, slope, cover, ba, past, torch.ones_like(z)), 1)
        zs, ss, cs, bs, history, valid = _neighbors(fields).split((1, 1, 1, 1, 3, 1), 1)
        rise = z.unsqueeze(2) - zs
        cost = 8 * rise.abs() + (slope.unsqueeze(2) - ss).abs() + .5 * (cover.unsqueeze(2) != cs)
        if detail:
            contrast = (ba.unsqueeze(2) - bs).abs()
            weight = valid * (1 - torch.exp(-cost - 3 * contrast))
            weight = weight / (1 + weight.sum(2, keepdim=True))
            delta = node.unsqueeze(2) - _neighbors(node)
            node = node + .75 * (weight * delta).sum(2)
        if flow:
            # A colocated source competes with eight displaced sources.
            # The fixed age weights in _history factor out the time dimension.
            score = 3 * history[:, :1] + 2 * rise - cost
            weight = score.masked_fill(valid == 0, -torch.inf).softmax(2)
            incoming = (weight * history).sum(2)
            # Keep local history even on cold patches, and some neighbor
            # evidence when a single hot pixel saturates today's patch.
            past = past + (.75 - .5 * today) * (incoming - past)
        return node, past

    def forward(self, shared, image, terrain, base):
        if image.ndim != 5 or image.size(2) != 8 or image.size(1) not in (1, 2, 3, 5, 8, 10):
            raise ValueError("Expected [B,L,8,H,W] with L in (1,2,3,5,8,10)")
        prob = base.float().sigmoid()
        features = torch.cat((shared, prob), 1).to(self.local.weight.dtype)
        node = self.node(F.avg_pool2d(features, 4, ceil_mode=True))
        today, past = _history(image)
        ba = F.avg_pool2d(prob[:, 1:2], 4, ceil_mode=True)
        node, past = self._route(node.float(), today, past, terrain, ba, image.size(1) > 1)
        context = self.receive(torch.cat((node, today, past), 1).to(self.receive.weight.dtype))
        context = F.interpolate(context, shared.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(F.gelu(self.local(features) + context))
