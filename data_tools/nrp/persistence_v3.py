"""Test whether multi-day spatial support distinguishes persistent scars from isolated heat."""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2


def heat_evidence(image):
    # Same normalized VIIRS heat proxy used in the first round.
    d, d5, n, n5 = (image[:, :, j] for j in (3, 4, 6, 7))
    day = (14 * (d - .78)).sigmoid() * (16 * (d - d5 - .28)).sigmoid()
    night = (19 * (n - .25)).sigmoid() * (22 * (n - n5 - .11)).sigmoid()
    return 1 - (1 - day) * (1 - night)


def support(heat, mode):
    """Incoming hot neighbors per day, excluding self before combining evidence.

    Each spatial edge contributes the source's soft thresholded heat. Count
    evidence is saturated at four supporting pixels. A receiver keeps its own
    signal even where neighbors are missing. No wraparound at patch edges.
    """
    hot = ((heat - .4) * 5).clamp(0, 1)
    if mode == "self":
        return hot
    k = {"local": 3, "cluster": 9}[mode]
    others = F.avg_pool2d(hot, k, 1, k//2, divisor_override=1) - hot
    return hot + (1 - hot) * (.25 * others).clamp(0, 1)


def summaries(x):
    # Per-pixel heat, mean daily support, strength of support beyond the
    # strongest day, and recent versus earlier activity.
    total = x.sum(1, keepdim=True)
    return torch.cat((x[:, -1:], x.amax(1, keepdim=True), total/10,
                      (total - x.amax(1, keepdim=True)).clamp(0, 1),
                      x[:, :-3].mean(1, keepdim=True), x[:, -3:].mean(1, keepdim=True)), 1)


class PersistenceGraph(GraphV2):
    def __init__(self, mode):
        super().__init__("v2_plain")
        if mode not in ("self", "local", "cluster"):
            raise ValueError(mode)
        self.mode = mode
        self.activity = nn.Conv2d(6, 24, 1, bias=False)
        self.scar = nn.Conv2d(20, 24, 1, bias=False)
        self.growth = nn.Conv2d(24, 24, 3, padding=1, bias=False)

    def forward(self, image, terrain):
        if image.shape[1:3] != (10, 8) or terrain.shape != (len(image), 3, *image.shape[-2:]):
            raise ValueError("Expected ten 8-channel frames and aligned static terrain")
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        change = latest - mean
        heat = heat_evidence(image.float())
        local = summaries(heat)
        evidence = support(heat, self.mode)
        # A node's spectrum gets more weight when its own heat coincides with
        # activity in the neighborhood on other dates. Only past and present
        # imagery from the observation window is used.
        repeat = (evidence.sum(1, keepdim=True) - evidence).clamp(0, 1)
        age = torch.linspace(-1., 0., 10, device=image.device)[None, :, None, None]
        attention = (heat * (4 + 3 * repeat) + age).softmax(1)
        spectrum = (attention[:, :, None] * image).sum(1)
        read = torch.cat((local, summaries(evidence), spectrum), 1)
        x = torch.cat((image.flatten(1, 2), terrain, peak, mean), 1)
        h1 = self.stem(x) + self.activity(local)
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        active = self.af(torch.cat((shared, latest, change), 1))
        burned = self.ba(torch.cat((shared + self.scar(read), peak, mean), 1))
        current = torch.cat((active, burned), 1).float().sigmoid()
        context = torch.cat((current, F.max_pool2d(current, 9, 1, 4), read), 1)
        latent = self.front_features(torch.cat((shared, change), 1))
        return torch.cat((active, burned, self.front(latent + self.growth(context))), 1)
