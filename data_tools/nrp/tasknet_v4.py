"""Task graphs on the eight most recent VIIRS observations.

Each 4 x 4 patch has seven output nodes: current AF, current BA and five
direct growth forecasts. Edges exchange hidden evidence from the same input
window. They never consume labels, future observations or earlier model runs.
"""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2


class TaskNet(GraphV2):
    def __init__(self, mode):
        if mode not in ("self", "pair", "chain"):
            raise ValueError(mode)
        super().__init__("v2_plain")
        self.mode = mode
        # Eight features per node: six latent channels and two probability
        # statistics. Each forecast horizon has its own learned projection.
        self.af_code = nn.Conv2d(16, 6, 1)
        self.ba_code = nn.Conv2d(16, 6, 1)
        self.day_code = nn.Conv2d(24, 5 * 6, 1)
        # Columns of the directed graph are typed input ports. In self mode
        # all ports still participate but read only their own receiver.
        own = torch.arange(7)
        sources = torch.stack((own, own, own), dim=1)
        if mode != "self":
            sources[:, 0] = 0  # AF to BA and all growth nodes
            sources[:, 1] = 1  # BA to AF and all growth nodes
        if mode == "chain":
            sources[3:, 2] = own[2:-1]  # D1 -> D2, ..., D4 -> D5
        self.register_buffer("sources", sources.flatten(), persistent=False)
        # Groups prevent implicit mixing of unrelated task nodes. Each of
        # the three edge gates depends on its receiver and incoming evidence.
        self.gates = nn.Conv2d(7 * 32, 7 * 3, 1, groups=7)
        self.readout = nn.Sequential(
            nn.Conv2d(7 * 32, 7 * 16, 1, groups=7),
            nn.SiLU(),
            nn.Conv2d(7 * 16, 7 * 2, 1, groups=7),
        )
        # Begin close to the plain predictor with live message gradients.
        nn.init.normal_(self.readout[-1].weight, std=0.025)
        nn.init.zeros_(self.readout[-1].bias)

    def exchange(self, logits, active, burned, daily):
        pooled = [project(F.avg_pool2d(feat, 4, 4)) for project, feat in
                  ((self.af_code, active), (self.ba_code, burned), (self.day_code, daily))]
        codes = torch.cat(pooled, 1).unflatten(1, (7, 6))
        prob = logits.float().sigmoid()
        stats = torch.stack((F.avg_pool2d(prob, 4, 4), F.max_pool2d(prob, 4, 4)), 2)
        nodes = torch.cat((codes, stats.to(codes.dtype)), 2)
        # One synchronous graph step. Every sender uses its direct state,
        # so there is no teacher forcing or recursive logit feedback.
        incoming = nodes.index_select(1, self.sources).unflatten(1, (7, 3))
        evidence = torch.cat((nodes, incoming.flatten(2, 3)), 2).flatten(1, 2)
        weights = self.gates(evidence).sigmoid().unflatten(1, (7, 3)).unsqueeze(3)
        fused = torch.cat((nodes, (incoming * weights).flatten(2, 3)), 2)
        adjust = self.readout(fused.flatten(1, 2)).float()
        adjust = F.interpolate(adjust, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        gain, shift = adjust.unflatten(1, (7, 2)).unbind(2)
        return (1 + 0.35 * gain.tanh()) * logits.float() + 1.5 * shift.tanh()

    def forward(self, image, terrain):
        if image.ndim != 5 or image.shape[1:3] != (10, 8):
            raise ValueError("Expected a ten-day cache with eight VIIRS bands")
        if terrain.shape != (image.size(0), 3, *image.shape[-2:]):
            raise ValueError("Expected three aligned terrain layers")
        image = image[:, -8:]
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        change = latest - mean
        stack = F.pad(image.flatten(1, 2), (0, 0, 0, 0, 16, 0))
        h1 = self.stem(torch.cat((stack, terrain, peak, mean), dim=1))
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        active = self.af[0](torch.cat((shared, latest, change), 1))
        burned = self.ba[0](torch.cat((shared, peak, mean), 1))
        daily = self.front[0](self.front_features(torch.cat((shared, change), 1)))
        logits = torch.cat((self.af[1](active), self.ba[1](burned), self.front[1](daily)), 1)
        return self.exchange(logits, active, burned, daily)
