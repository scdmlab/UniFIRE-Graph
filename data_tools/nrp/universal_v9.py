"""Two task-specific residuals on V8 Message. The shared map and BA path stay fixed."""
import torch
from torch import nn
from torch.nn import functional as F
from universal_v8 import Universal as V8
from evidence_v6 import evidence
from loss_v2 import _dice


def heat_cues(x):
    d, d5, n, n5 = (x[:, :, i].float() for i in (3, 4, 6, 7))
    dh = (14*(d-.78)).sigmoid() * (16*(d-d5-.28)).sigmoid()
    nh = (19*(n-.25)).sigmoid() * (22*(n-n5-.11)).sigmoid()
    heat = 1 - (1-dh)*(1-nh)
    hot = heat[:, -1:]
    if x.shape[1] > 1:
        new = (hot - heat[:, -4:-1].amax(1, keepdim=True)).relu()
    else:
        new = torch.zeros_like(hot)
    return hot, new, torch.cat((dh[:, -1:], nh[:, -1:]), 1)


def local_detail(x, active, hot, new, cues):
    # A hot target cannot contribute to its own estimate of the background.
    last = x[:, -1].float()
    ir = last[:, (3, 6)]
    diff = ir - last[:, (4, 7)]
    data = torch.cat((ir, diff), 1)
    cold = (1-hot).square()
    v = torch.cat((cold, cold*data, cold*data.square()), 1)
    sm = F.avg_pool2d(v, 5, 1, 2, divisor_override=1) - v
    mass, total, power = sm.split((1, 4, 4), 1)
    bg = total / mass.clamp_min(.1)
    variance = (power / mass.clamp_min(.1) - bg.square()).clamp_min(0)
    z = ((data-bg) * torch.rsqrt(variance+.02)).clamp(-6, 6)
    z = torch.where(mass >= 1., z, torch.zeros_like(z))
    prior = x[:, :-1, (3, 6)].float().mean(1) if x.size(1) > 1 else ir
    # 4 raw + 4 standardized + 2 temporal + 2 cues + hot + new + logit + mass
    return torch.cat((data, z, ir-prior, cues, hot, new,
                      active.float().clamp(-10, 10)/5, mass/24), 1)


def rings(x):
    # Separable box sums. Count physical pixels only, including at the corners.
    v = torch.cat((x, torch.ones_like(x[:, :1])), 1)
    out, inside = [], v
    for width in (3, 7, 15, 31):
        pad = width//2
        area = F.avg_pool2d(v, (1, width), 1, (0, pad), divisor_override=1)
        area = F.avg_pool2d(area, (width, 1), 1, (pad, 0), divisor_override=1)
        outer = area-inside
        out.append(outer[:, :-1] / outer[:, -1:].clamp_min(1))
        inside = area
    return torch.cat(out, 1)


def growth_inputs(terrain, active, ba, hot, new, direct):
    # Front evidence is conditioned on today's state, never on future observations.
    src = torch.cat((active, new, ba), 1)
    near = rings(src)
    return torch.cat((near, active, new, hot, ba, 1-ba, terrain.float(),
                      direct.float().sigmoid()), 1)


def residual(n, width, outputs):
    net = nn.Sequential(nn.Conv2d(n, width, 1), nn.SiLU(), nn.Conv2d(width, outputs, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class Universal(V8):
    def __init__(self, kind, state=None):
        assert kind in ("tune", "detail", "reach", "both", "focus")
        super().__init__("message")
        if state is not None:
            self.load_state_dict(state, strict=True)
        self.requires_grad_(False)
        for m in (self.heat, self.af, self.state, self.route, self.front_features, self.front):
            m.requires_grad_(True)
        # Instantiate both before ablation, keeping random initializations paired.
        detail, reach = residual(16, 16, 1), residual(25, 24, 5)
        self.detail = detail if kind in ("detail", "both", "focus") else None
        self.reach = reach if kind in ("reach", "both", "focus") else None

    def forward(self, image, terrain):
        assert image.shape[1] in (1, 2, 3, 5, 8, 10) and image.shape[2] == 8
        latest, peak, mean = image[:, -1], image.amax(1), image.mean(1)
        delta = latest-mean
        stack = F.pad(image.flatten(1, 2), (0, 0, 0, 0, 8*(10-image.shape[1]), 0))
        with torch.no_grad():
            h1 = self.stem(torch.cat((stack, terrain, peak, mean), 1))
            h2 = self.half_scale(F.avg_pool2d(h1, 2))
            h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain) + self.daily(image, terrain)
            h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
            d4 = self.decode4(self._fuse(h8, h4))
            d2 = self.decode2(self._fuse(d4, h2))
            shared = self.decode1(self._fuse(d2, h1))
            a, burn, f = evidence(image, terrain, "space")
            ba = self.ba(torch.cat((shared+self.scar(burn), peak, mean), 1))
        af = self.af(torch.cat((shared+self.heat(a), latest, delta), 1))
        if self.detail is not None or self.reach is not None:
            hot, new, cues = heat_cues(image)
        if self.detail is not None:
            af = af + self.detail(local_detail(image, af, hot, new, cues))
        p = torch.cat((af, ba), 1).float().sigmoid()
        latent = self.front_features(torch.cat((shared, delta), 1))
        growth = self.front(latent + self.state(torch.cat((p, F.max_pool2d(p, 9, 1, 4)), 1)) + self.route(f))
        if self.reach is not None:
            feats = growth_inputs(terrain, p[:, :1], p[:, 1:], hot, new, growth)
            growth = growth + self.reach(feats)
        return torch.cat((af, ba, growth), 1)


def focus_loss(logits, y, valid):
    """Add per-positive-window AF and coarse D2-D5 supervision during training only."""
    p = logits.float().sigmoid()
    af = _dice(p[:, :1], y[:, :1], valid[:, :1], (2, 3))
    pos = (valid[:, :1]*y[:, :1]).sum((2, 3)) > 0
    small = (af*pos).sum() / pos.sum().clamp_min(1)
    v = valid[:, 3:].float()
    coarse = 0.
    for k in (4, 8):
        coarse = coarse + _dice(F.max_pool2d(p[:, 3:]*v, k),
                                F.max_pool2d(y[:, 3:]*v, k), F.max_pool2d(v, k)).mean()
    return .06*small + .025*coarse

