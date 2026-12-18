"""Original training arms, initialized only from this study's fixed final epochs.

The worker seeds torch before build(), verifies the parent's identity, seed,
fold, epoch and hash before passing its state_dict, then moves the child to
the accelerator before creating its optimizer. No loading or model selection
is performed here. V10 and V11 are transforms of V9 Focus, with no extra fit.
"""
from importlib import import_module

import torch
from torch.nn import functional as F
from loss_v2 import _dice, objective


ARMS = {
    2: ("v2_plain",),
    5: ("plain", "self", "detail", "flow", "relay"),
    6: ("plain", "self", "time", "space", "joint"),
    "6_review": ("noarrival", "af", "ba", "front", "pool", "conv", "unet", "convlstm", "swinunetr"),
    "ts3d": ("unet3d", "attunet3d", "unetr3d", "swin3d"),
    7: ("extend", "align", "local", "scar", "range", "fused"),
    8: ("point", "message"),
    9: ("tune", "detail", "reach", "both", "focus"),
    10: ("raw", "offset", "source", "consensus", "arrival", "activity"),
    11: ("raw", "moderate", "steady", "strong", "steep", "wide", "local"),
    12: ("node", "uniform", "affinity", "transport", "dual"),
    13: ("node", "uniform", "adaptive"),
    14: ("node", "uniform", "transport"),
    15: ("node", "uniform", "motion"),
    16: ("node", "uniform", "static", "reverse", "motion"),
    17: ("node", "uniform", "distance", "terrain", "burn", "static"),
    18: ("node", "uniform", "burn", "update", "absorb", "both"),
    19: ("node", "uniform", "cold", "similar", "matched", "swap"),
    20: ("node", "uniform", "scar", "fire", "joint", "detach", "fixed"),
    23: ("node", "uniform", "fire", "joint"),
    24: ("self", "point", "message"),
    27: ("center", "active", "burned"),
    28: ("node", "uniform", "pool", "terminal", "path"),
    30: ("node", "uniform", "source", "content", "coupled"),
    32: ("stop_af", "stop_ba", "stop_both"),
    33: ("uniform", "thermal", "terrain"),
    35: ("center", "point", "uniform", "terrain", "thermal", "self_point",
         "self_message", "noarrival", "stop_ba", "af", "ba", "front"),
}
RESIDUAL = frozenset((13, 14, 15, 16, 17, 18, 19, 20, 23, 28))
SINGLE = {"af": slice(0, 1), "ba": slice(1, 2), "front": slice(2, 7)}
CALIBRATION = (10, 11)


def _check(v, k):
    if v not in ARMS or k not in ARMS[v]:
        raise ValueError(f"Unknown five-seed arm {v!r}/{k!r}")


def recipe(v, k):
    _check(v, k)
    epochs, lr, extra = 40, 6.e-4, None
    if v == 5:
        lr, extra = 1.e-4, 8.e-4
    elif v == 7:
        epochs, lr, extra = 16, 4.e-5, 1.e-3
    elif v == 9:
        epochs, lr, extra = 16, 7.e-5, 1.5e-3
    elif v in RESIDUAL:
        epochs, lr = 12, (2.e-3 if v == 13 else 1.5e-3)
    elif v in CALIBRATION:
        epochs, lr = 0, None
    off = v == 24 or (v in ("6_review", 35) and (k in SINGLE or k == "noarrival"))
    return dict(epochs=epochs, lr=lr, lr_new=extra, base="bce_dice",
                physics="none" if off else "arrival", aug="raw" if v in (2, 5) else "d4")


def parent(v, k):
    _check(v, k)
    if v == 5:
        return 2, "v2_plain"
    if v == 7:
        return 6, "space"
    if v == 9 or v in RESIDUAL:
        return 8, "message"
    if v in CALIBRATION:
        return 9, "focus"
    return None


def build(v, k, c=None, state=None):
    """Construct a CPU model. Require exactly the state implied by parent()."""
    src = parent(v, k)
    if (src is None) != (state is None):
        raise ValueError(f"{v}/{k}: expected parent {src}, state provided={state is not None}")
    if v == 2:
        from graph_v2 import GraphV2
        return GraphV2(k)
    if v == "6_review":
        if k == "noarrival":
            from universal_v6 import Universal
            return Universal("space")
        if k in ("unet", "convlstm", "swinunetr"):
            from baselines_review import build as classic
            return classic(k, c)
        from controls_review import build as control
        return control(k)
    if v == "ts3d":
        from baselines_ts3d import build as classic3d
        return classic3d(k, c)
    if v in CALIBRATION:
        cls = import_module(f"support_v{v}").Universal
        model = cls(k)
        model.load_state_dict(state, strict=True)
        return model.requires_grad_(False).eval()
    cls = import_module(f"universal_v{v}").Universal
    return cls(k) if src is None else cls(k, state)


def optimizer(v, k, model):
    policy = recipe(v, k)
    if v in CALIBRATION:
        raise ValueError("Calibrations reuse the final V9 Focus logits")
    old, new = [], []
    if v == 5:
        old = [q for q in model.core.parameters() if q.requires_grad]
        new = [q for n,q in model.named_parameters() if not n.startswith("core.")]
    elif v == 7:
        old = list(model.core.parameters())
        if model.refine is not None:
            new = list(model.refine.parameters())
    elif v == 9:
        for name, q in model.named_parameters():
            if q.requires_grad:
                (new if name.startswith(("detail.", "reach.")) else old).append(q)
    elif v in RESIDUAL:
        old = list(model.residual.parameters())
    else:
        old = list(model.parameters())
    groups = [dict(params=old, lr=policy["lr"])]
    if new:
        groups.append(dict(params=new, lr=policy["lr_new"]))
    return torch.optim.AdamW(groups, weight_decay=.01)


def begin_epoch(v, k, model, epoch):
    if not 1 <= epoch <= recipe(v, k)["epochs"]:
        raise ValueError("Invalid training epoch")
    model.train()
    if v == 23:
        model.set_epoch(epoch)


@torch.no_grad()
def short_reference(v, k, model, x, terrain):
    """Call inside the same autocast block, with the actual observed suffix."""
    if v == 7 and k != "extend" and x.shape[1] == 10:
        return model(x[:, -8:].contiguous(), terrain)
    return None


def _channels(k, logits):
    ix = SINGLE[k]
    if logits.ndim != 4 or logits.shape[1] not in (ix.stop - ix.start, 7):
        raise ValueError(f"{k}: invalid specialist output {tuple(logits.shape)}")
    return logits[:, ix] if logits.shape[1] == 7 else logits


def combine_specialists(af, ba, front):
    """Join three independent logits without scoring their zero padding."""
    return torch.cat([_channels(k,z) for k,z in (("af",af), ("ba",ba), ("front",front))], dim=1)


def train_loss(v, k, logits, y, valid, future, future_valid, epoch, short=None):
    if v in CALIBRATION:
        raise ValueError("Calibrations are inference-only")
    if v in ("6_review", 35) and k in SINGLE:
        z = _channels(k, logits).float()
        truth, mask = y[:, SINGLE[k]], valid[:, SINGLE[k]]
        ce = F.binary_cross_entropy_with_logits(z, truth, reduction="none")
        bce = (ce * mask).sum((0,2,3)) / mask.sum((0,2,3)).clamp_min(1)
        return .5 * (bce + _dice(z.sigmoid(), truth, mask)).mean()
    policy = recipe(v, k)
    step = epoch + 40 if v in RESIDUAL or v in (7,9) else epoch
    loss = objective(logits, y, valid, future, future_valid, None, policy["base"], policy["physics"], step)
    if v == 9 and k == "focus":
        from universal_v9 import focus_loss
        loss = loss + focus_loss(logits, y, valid)
    if short is not None:
        if v != 7 or k == "extend":
            raise ValueError("Unexpected short-history reference")
        from universal_v7 import background_agreement
        loss = loss + .045 * background_agreement(logits, short, y, valid)
    return loss


def calibrate(v, k, logits):
    """Apply one archived V10/V11 transform once to unmodified V9 Focus logits."""
    if v not in CALIBRATION:
        raise ValueError(f"{v}/{k} is not a calibration")
    _check(v, k)
    return import_module(f"support_v{v}").adjust(logits, k)
