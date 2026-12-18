"""A causal graph between observations of the same four-pixel patch.

Use historical evidence for future front prediction without iterating on
predicted masks. All arms see the entire temporal stack. The only difference
is which observed dates may send messages to each receiving date.
"""
import torch
from torch import nn
from torch.nn import functional as F

from graph_v2 import GraphV2


def heat(x):
    d, d5, n, n5 = (x[:, :, j] for j in (3, 4, 6, 7))
    day = (14 * (d - .78)).sigmoid() * (16 * (d - d5 - .28)).sigmoid()
    night = (19 * (n - .25)).sigmoid() * (22 * (n - n5 - .11)).sigmoid()
    return 1 - (1 - day) * (1 - night)


def incoming(h, lag):
    """Receive the strongest prior heat over each node's incoming edges.

    The first date has only a self-loop. Later dates use as many valid past
    observations as available, never a wrapped or future observation.
    """
    if not lag:
        return h
    past = F.pad(h[:, :-1], (0, 0, 0, 0, lag, 0), mode="constant", value=-1.)
    maximum = past.unfold(1, lag, 1).amax(-1)
    return torch.cat((h[:, :1], maximum[:, 1:]), 1)


def history(image, lag):
    raw = heat(image.float())
    h = F.max_pool2d(raw, 4, 4)
    previous = incoming(h, lag)
    # Repeated heat, first appearance and fading are separate messages.
    repeated = h * (4 * (previous - 1)).exp()
    fresh = h * (1 - previous)
    fading = previous * (1 - h)
    features = torch.cat([v for field in (h, repeated, fresh, fading)
                          for v in (field[:, -1:], field[:, -3:].mean(1, keepdim=True),
                                    field.mean(1, keepdim=True), field.amax(1, keepdim=True))], 1)
    signals = F.interpolate(features, size=image.shape[-2:], mode="bilinear",
                            align_corners=False)
    # Common temporal summary. This is available even in the self-loop arm.
    age = torch.linspace(-1., 0., raw.shape[1], device=image.device)[None, :, None, None]
    spectrum = (image * (6 * raw + age).softmax(1)[:, :, None]).sum(1)
    return spectrum, signals


class LagGraph(GraphV2):
    def __init__(self, mode):
        super().__init__("v2_plain")
        self.lag = {"self": 0, "one": 1, "three": 3}[mode]
        self.embed = nn.Conv2d(8, 24, 1, bias=False)
        self.scar = nn.Conv2d(16, 24, 1, bias=False)
        self.context = nn.Conv2d(20, 24, 3, padding=1, bias=False)
        self.offset = nn.Sequential(nn.Conv2d(20, 12, 1), nn.SiLU(), nn.Conv2d(12, 5, 1))

    def forward(self, image, terrain):
        if image.shape[1:3] != (10, 8) or terrain.shape != (len(image), 3, *image.shape[-2:]):
            raise ValueError("Expected ten observed dates and aligned static terrain")
        spectrum, signals = history(image, self.lag)
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        change = latest - mean
        x = torch.cat((image.flatten(1, 2), terrain, peak, mean), 1)
        h1 = self.stem(x) + self.embed(spectrum)
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, change), 1))
        ba = self.ba(torch.cat((shared + self.scar(signals), peak, mean), 1))
        current = torch.cat((af, ba), 1).float().sigmoid()
        evidence = torch.cat((current, F.max_pool2d(current, 9, 1, 4), signals), 1)
        features = self.front_features(torch.cat((shared, change), 1))
        growth = self.front(features + self.context(evidence)) + self.offset(evidence)
        return torch.cat((af, ba, growth), 1)
