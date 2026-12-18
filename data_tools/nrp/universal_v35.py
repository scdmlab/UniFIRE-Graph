"""Center state and matched daily-message controls. No state hooks."""
import torch
from torch.nn import functional as F
from evidence_v6 import evidence
from universal_v27 import select_state
from universal_v33 import Universal as V33

EDGES = ("message", "point", "uniform", "terrain", "thermal")


def state_input(p, mode, stop_ba):
    near = F.max_pool2d(p, 9, 1, 4) if mode == "both" else p
    x = select_state(torch.cat((p, near), 1), mode)
    if stop_ba:
        a, b, ma, mb = x.split(1, 1)
        x = torch.cat((a, b.detach(), ma, mb.detach()), 1)
    return x


class Universal(V33):
    def __init__(self, kind="center", *, state="center", edge=None,
                 evidence=None, stop_ba=None):
        if kind not in (*EDGES, "center", "self_point", "self_message",
                        "stop_ba", "noarrival", "af", "ba", "front"):
            raise ValueError(kind)
        edge = edge or (kind if kind in EDGES else "point" if kind == "self_point" else "message")
        super().__init__(edge)
        self.mode = evidence or ("self" if kind.startswith("self_") else "space")
        self.stop_ba = kind == "stop_ba" if stop_ba is None else stop_ba
        assert state in ("center", "both") and self.mode in ("self", "space")
        assert edge in EDGES
        self.state_mode, self.task = state, kind
        if kind in ("af", "ba"):
            del self.front_features, self.front, self.route, self.state
            if kind == "af":
                del self.ba, self.scar
            else:
                del self.af, self.heat

    def forward(self, image, terrain):
        n, t, c, h, w = image.shape
        assert t in (1, 2, 3, 5, 8, 10) and c == 8 and terrain.shape == (n, 3, h, w)
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        delta = latest - mean
        stack = image.flatten(1, 2)
        if t < 10:
            stack = F.pad(stack, (0, 0, 0, 0, 8*(10-t), 0))
        h1 = self.stem(torch.cat((stack, terrain, peak, mean), 1))
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain) + self.daily(image, terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        a, burn, f = evidence(image, terrain, self.mode)
        if self.task != "ba":
            af = self.af(torch.cat((shared + self.heat(a), latest, delta), 1))
            if self.task == "af":
                return F.pad(af, (0, 0, 0, 0, 0, 6))
        ba = self.ba(torch.cat((shared + self.scar(burn), peak, mean), 1))
        if self.task == "ba":
            return F.pad(ba, (0, 0, 0, 0, 1, 5))
        p = torch.cat((af, ba), 1).float().sigmoid()
        latent = self.front_features(torch.cat((shared, delta), 1))
        growth = self.front(latent + self.state(state_input(p, self.state_mode, self.stop_ba)) + self.route(f))
        if self.task == "front":
            return F.pad(growth, (0, 0, 0, 0, 2, 0))
        return torch.cat((af, ba, growth), 1)
