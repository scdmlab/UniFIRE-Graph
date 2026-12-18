"""Training objectives for the seven weather-free wildfire outputs.

Channel order is current AF, current BA, then daily BA increments 1 through 5.
All target tensors, including future masks, are used for supervision only.
Inference retains the original seven logits, threshold, and reconstruction.
"""
import torch
from torch.nn import functional as F


LOSSES = ("bce_dice", "macro_dice", "late_tversky")
PHYSICS = ("none", "arrival")
_DIMS = (0, 2, 3)


def _dice(p, y, valid, dims=_DIMS):
    intersection = (p * y * valid).sum(dims)
    area = ((p + y) * valid).sum(dims)
    return 1 - (2 * intersection + 1) / (area + 1)


def _supervised(z, p, y, valid, base):
    ce = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    bce = (ce * valid).sum(_DIMS) / valid.sum(_DIMS).clamp_min(1)
    dice = _dice(p, y, valid)
    if base == "macro_dice":
        # Reduce the influence of large fires. The per-window term gives each
        # positive window equal weight, while pooled Dice and BCE cover blanks.
        # This approximates scale balancing, not the event-level validation IoU.
        per_window = _dice(p, y, valid, (2, 3))
        positive = (y * valid).sum((2, 3)) > 0
        n = positive.sum(0)
        macro = (per_window * positive).sum(0) / n.clamp_min(1)
        dice = torch.where(n > 0, (macro + dice) / 2, dice)
    channels = (dice + bce) / 2
    if base == "late_tversky":
        # Leave the AF and BA objectives intact. Increase the cost of missing
        # sparse growth and shift some of the front budget towards days 2-5.
        g, truth, mask = p[:, 2:], y[:, 2:], valid[:, 2:]
        tp = (g * truth * mask).sum(_DIMS)
        fp = (g * (1 - truth) * mask).sum(_DIMS)
        fn = ((1 - g) * truth * mask).sum(_DIMS)
        tversky = 1 - (tp + 0.5) / (tp + 0.4 * fp + 0.6 * fn + 0.5)
        w = torch.linspace(1., 1.5, g.size(1), device=g.device, dtype=g.dtype)
        growth = (((tversky + bce[2:]) / 2) * w).sum() / w.sum()
    else:
        growth = channels[2:].mean()
    return (channels[0] + channels[1] + growth) / 3


def _arrival(p, y, valid, future, future_valid):
    """Soft first-arrival consistency with an absorbing burned state.

    Growth probabilities are also supervised directly. Here, the mass of a
    *first* arrival on day h is the predicted unburned fraction at h-1 times
    the growth probability at h. Once burned, a pixel cannot enter BA again.
    Use only complete observed prefixes so a later label cannot indirectly
    supervise an unobserved earlier transition.
    """
    ba, g = p[:, 1:2], p[:, 2:]
    mask = valid[:, 1:2] * (valid[:, 2:] * future_valid).float().cumprod(1)
    unburned = (1 - ba) * (1 - g).cumprod(1)
    before = torch.cat((1 - ba, unburned[:, :-1]), dim=1)
    arrival = _dice(before * g, y[:, 2:], mask).mean()
    state = _dice(1 - unburned, future, mask).mean()
    # Only this penalty treats prior predictions as fixed, so lowering today's
    # BA cannot serve as a shortcut for escaping the overlap penalty.
    prior = (1 - before).detach() * mask
    repeat = ((g * prior).sum(_DIMS) / prior.sum(_DIMS).clamp_min(1)).mean()
    return 0.06 * arrival + 0.06 * state + 0.04 * repeat


def objective(logits, y, valid, future, future_valid, weights, base, physics, epoch):
    """Drop-in replacement for the notebook objective on the v2 matrix."""
    if base not in LOSSES or physics not in PHYSICS:
        raise ValueError(f"Unsupported v2 objective {base!r} / {physics!r}")
    if logits.ndim != 4 or logits.size(1) != 7 or logits.shape != y.shape or valid.shape != y.shape:
        raise ValueError("Expected matching [batch, 7, height, width] logits, labels and masks")
    z = logits.float()
    p = z.sigmoid()
    loss = _supervised(z, p, y, valid, base)
    if physics == "arrival" and epoch > 2:
        if future.shape != y[:, 2:].shape or future_valid.shape != future.shape:
            raise ValueError("Expected five matching future BA labels and masks")
        loss = loss + min(1., (epoch - 2) / 4) * _arrival(p, y, valid, future, future_valid)
    return loss
