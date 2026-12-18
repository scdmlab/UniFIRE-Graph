"""Directed, image-dependent patch matching from the observed past to today.

Self, lag and flow share the same eight-day Plain backbone, patch encoder,
message projection and task heads. Edges reach only the issue-date nodes.
The estimated offsets are feature correspondences, not measured fire speeds.
"""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2, _conv


class MatchGraph(GraphV2):
    def __init__(self, mode):
        if mode not in ("self", "lag", "flow"):
            raise ValueError(mode)
        super().__init__("v2_plain")
        self.mode = mode
        # Pooled reflectance and thermal bands plus subpatch temperature
        # maxima and I4-I5 contrasts for the day and night observations.
        self.patch = _conv(12, 8)
        self.update = nn.Sequential(_conv(24, 16), nn.Conv2d(16, 48, 1, bias=False))
        self.scale = nn.Parameter(torch.full((1, 48, 1, 1), .15))
        # F.unfold enumerates source locations in row-major order. Store
        # receiver minus source, in patch units, in the first two channels.
        pos = torch.zeros(9, 8)
        pos[:, 0] = torch.tensor([1., 0., -1.]).repeat(3)
        pos[:, 1] = torch.tensor([1., 0., -1.]).repeat_interleave(3)
        self.register_buffer("offset", pos.view(1, 1, 9, 8, 1, 1))
        self.register_buffer("age", torch.arange(7., 0., -1.).view(1, 7, 1, 1, 1))

    def receive(self, nodes, heat):
        """Receive a joint softmax over valid earlier matches and one self-loop."""
        current = nodes[:, -1]
        if self.mode == "self":
            return current
        b, t, c, h, w = nodes.shape
        src = nodes[:, :-1]
        past_heat = heat[:, :-1]
        if self.mode == "flow":
            # Displaced patches compete with the colocated patch. Never wrap
            # across image boundaries or use other patches on the issue date.
            parts = torch.cat((src, past_heat[:, :, None],
                               torch.ones_like(past_heat[:, :, None])), dim=2)
            pooled = F.unfold(parts.flatten(0, 1), 3, padding=1)
            pooled = pooled.view(b, t - 1, c + 2, 9, h, w).transpose(2, 3)
            source, strength, valid = pooled[:, :, :, :c], pooled[:, :, :, c], pooled[:, :, :, c+1]
            offset = self.offset
        else:
            source = src[:, :, None]
            strength = past_heat[:, :, None]
            valid = torch.ones_like(strength)
            offset = self.offset[:, :, 4:5]

        # A shared descriptor produces a learned cosine affinity. A thermal
        # cue favors plausible matches of sparse hot patches across dates.
        q = F.normalize(current, dim=1, eps=1e-5)
        k = F.normalize(source, dim=3, eps=1e-5)
        sim = (q[:, None, None] * k).sum(3)
        activity = strength * heat[:, -1:, None]
        score = 5. * (sim - 1.) + 2. * activity - .35 * self.age
        score = score - .6 * offset.square().sum(3)
        score = score.masked_fill(valid == 0, -torch.inf).flatten(1, 2)
        weights = torch.cat((torch.zeros_like(score[:, :1]), score), dim=1).softmax(1)
        # Add a fixed relative position encoding scaled by sender activity
        # and inverse time lag. No extra direction-only weights in any arm.
        value = source + offset * (strength / self.age)[:, :, :, None]
        message = (weights[:, 1:, None] * value.flatten(1, 2)).sum(1)
        return weights[:, :1] * current + message

    def correspondence(self, x):
        b, t, _, h, w = x.shape
        days = x.flatten(0, 1).float()
        hot = days[:, (3, 6)]
        contrast = hot - days[:, (4, 7)]
        peaks = F.max_pool2d(torch.cat((hot, contrast), 1), 4, 4)
        inputs = torch.cat((F.avg_pool2d(days, 4, 4), peaks), 1)
        nodes = self.patch(inputs).view(b, t, 8, h // 4, w // 4).float()
        # For normalized temperatures, compare the day and night peaks
        # against different backgrounds. This is a soft cue, not a label.
        d, n, dc, nc = peaks.unbind(1)
        day = (12 * (d - .78)).sigmoid() * (14 * (dc - .28)).sigmoid()
        night = (18 * (n - .25)).sigmoid() * (20 * (nc - .11)).sigmoid()
        heat = (1 - (1 - day) * (1 - night)).view(b, t, h // 4, w // 4)
        with torch.autocast(device_type=x.device.type, enabled=False):
            message = self.receive(nodes, heat)
        # Both the latest and mean descriptor are available to every arm.
        info = torch.cat((nodes[:, -1], nodes.mean(1), message), dim=1)
        delta = self.update(info)
        return self.scale.to(delta.dtype) * delta

    def forward(self, image, terrain):
        if image.ndim != 5 or image.shape[1:3] != (10, 8):
            raise ValueError("Expected [B,10,8,H,W] input")
        if terrain.shape != (image.size(0), 3, *image.shape[-2:]):
            raise ValueError("Expected three aligned terrain channels")
        x = image[:, -8:]
        latest, peak, mean = x[:, -1], x.amax(1), x.mean(1)
        change = latest - mean
        stack = F.pad(x.flatten(1, 2), (0, 0, 0, 0, 16, 0))
        h1 = self.stem(torch.cat((stack, terrain, peak, mean), 1))
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h4 = h4 + self.correspondence(x)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, change), 1))
        ba = self.ba(torch.cat((shared, peak, mean), 1))
        growth = self.front(self.front_features(torch.cat((shared, change), 1)))
        return torch.cat((af, ba, growth), 1)
