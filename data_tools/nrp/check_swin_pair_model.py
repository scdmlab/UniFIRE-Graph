"""CPU checks on synthetic data. No data files or training weights are loaded."""
import argparse
from importlib.metadata import version

import torch
from torch.nn import functional as F

import baselines_ts3d
import five_models as fm
from swin_pair_model import KINDS, PARAMS, build


CONFIG = {"T": 10, "K": 5}
DAYS = (10, 8, 5, 3, 2, 1)
ROWS = {"noarrival": slice(0, 7), "af": slice(0, 1), "ba": slice(1, 2), "front": slice(2, 7)}


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def check_parameters(model, original, kind):
    ix = ROWS[kind]
    n = ix.stop - ix.start
    assert model.net.out.out_channels == n
    assert model.net.out.weight.shape == (n, 36, 1, 1, 1)
    assert all(p.requires_grad and p.device.type == "cpu" for p in model.parameters())
    count = sum(p.numel() for p in model.parameters())
    assert count == PARAMS[kind] == 33_143_647 - (7 - n) * 37
    state, base = model.state_dict(), original.state_dict()
    assert state.keys() == base.keys()
    for name, value in state.items():
        source = base[name]
        if value.numel():
            assert value.data_ptr() != source.data_ptr()
        exact(value, source[ix] if name in ("net.out.weight", "net.out.bias") else source)
    return count


@torch.no_grad()
def predict(model, kind, x, terrain):
    raw = []
    hook = model.net.out.register_forward_hook(lambda module, inputs, output: raw.append(output))
    try:
        logits = model.eval()(x, terrain)
    finally:
        hook.remove()
    assert logits.shape == (len(x), 7, *terrain.shape[-2:]) and torch.isfinite(logits).all()
    z, = raw
    assert z.shape[2] == x.shape[1]
    last, mean = z[:, :, -1], z.mean(2)
    if x.shape[1] > 1:
        assert not torch.allclose(last, mean)
    ix = ROWS[kind]
    if kind == "noarrival":
        exact(logits[:, :2], last[:, :2])
        exact(logits[:, 2:], mean[:, 2:])
    else:
        exact(logits[:, ix], mean if kind == "front" else last)
        assert not logits[:, :ix.start].count_nonzero()
        assert not logits[:, ix.stop:].count_nonzero()
    return logits


def test_loss(kind, z, y, valid, future, fv):
    assert fm.recipe("6_review", kind)["physics"] == "none"
    ix = ROWS[kind]
    z = z.detach().clone().requires_grad_(True)

    def measure(a, b, u, v):
        loss = fm.train_loss("6_review", kind, z, a, b, u, v, 40)
        return loss.detach(), torch.autograd.grad(loss, z)[0]

    base, gradient = measure(y, valid, future, fv)
    assert torch.isfinite(base) and torch.isfinite(gradient).all()
    assert gradient[:, ix].flatten(2).abs().sum(2).gt(0).all()
    assert not gradient[:, :ix.start].count_nonzero()
    assert not gradient[:, ix.stop:].count_nonzero()
    assert not gradient[valid == 0].count_nonzero()

    # Replace every off-task value and every off-task validity flag. At epoch
    # 40 any unintended arrival penalty would use the NaN future tensors.
    yy, vv = 1 - y, 1 - valid
    yy[:, ix], vv[:, ix] = y[:, ix], valid[:, ix]
    other, new_grad = measure(yy, vv, torch.full_like(future, float("nan")),
                              torch.full_like(fv, float("nan")))
    exact(other, base)
    exact(new_grad, gradient)

    # Verify that each task uses its own masked BCE and Dice. The five future
    # channels share one third of the unified supervised objective.
    a, truth, mask = z[:, ix].detach(), y[:, ix], valid[:, ix]
    axes = (0, 2, 3)
    bce = F.binary_cross_entropy_with_logits(a, truth, reduction="none")
    bce = (bce * mask).sum(axes) / mask.sum(axes).clamp_min(1)
    p = a.sigmoid()
    dice = 1 - (2 * (p * truth * mask).sum(axes) + 1) / (((p + truth) * mask).sum(axes) + 1)
    values = (bce + dice) / 2
    expected = ((values[0] + values[1] + values[2:].mean()) / 3
                if kind == "noarrival" else values.mean())
    torch.testing.assert_close(base, expected)
    return base


def backward(model, kind, x, terrain, y, valid, future, fv):
    model.train()
    z = model(x, terrain)
    loss = fm.train_loss("6_review", kind, z, y, valid, future, fv, 40)
    loss.backward()
    for p in (model.net.out.weight, model.net.swin.patch_embed.proj.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.count_nonzero()
    model.zero_grad(set_to_none=True)


def check(seed, size):
    assert tuple(ROWS) == KINDS
    try:
        build(CONFIG, "arrival")
    except ValueError:
        pass
    else:
        raise AssertionError("Unexpected arm accepted")
    torch.manual_seed(seed + 100)
    x, terrain = torch.randn(1, 10, 8, size, size), torch.randn(1, 3, size, size)
    binary = lambda channels: torch.randint(2, (1, channels, 32, 32)).float()
    labels = (binary(7), binary(7), binary(5), binary(5))
    torch.manual_seed(seed)
    reference = baselines_ts3d.build("swin3d", CONFIG)
    rng = torch.get_rng_state()
    expected = {d: predict(reference, "noarrival", x[:, -d:], terrain) for d in DAYS}
    outputs, losses = {}, {}
    for kind in KINDS:
        torch.manual_seed(seed)
        model = build(CONFIG, kind)
        exact(torch.get_rng_state(), rng)
        count = check_parameters(model, reference, kind)
        outputs[kind] = {}
        ix = ROWS[kind]
        for d in DAYS:
            pred = predict(model, kind, x[:, -d:], terrain)
            torch.testing.assert_close(pred[:, ix], expected[d][:, ix], atol=2e-6, rtol=1e-5)
            outputs[kind][d] = pred
        losses[kind] = test_loss(kind, expected[2][:, :, :32, :32], *labels)
        backward(model, kind, x[:, -2:, :, :32, :32], terrain[:, :, :32, :32], *labels)
        del model
        print(f"{kind}: {count:,} parameters, initialization, readout, loss and gradients passed", flush=True)
    for d in DAYS:
        merged = fm.combine_specialists(*(outputs[k][d] for k in ("af", "ba", "front")))
        torch.testing.assert_close(merged, outputs["noarrival"][d], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(losses["noarrival"], sum(losses[k] for k in ("af", "ba", "front")) / 3)
    print(f"CPU OK, seed {seed}, all six histories at {size}x{size}, backward at 32x32, "
          f"torch {torch.__version__}, MONAI {version('monai')}, einops {version('einops')}")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--seed", type=int, default=1001)
    args.add_argument("--size", type=int, choices=(32, 64, 128, 256), default=32)
    opt = args.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    check(opt.seed, opt.size)
