"""One resumable, validation-selected training run. The queue owns completion."""

import json
import math
import os
import random
from time import perf_counter

import torch

import loss_v2
from graph_v2 import GraphV2


def make_model(c, kind):
    return c["Unified"]("graph") if kind == "graph" else GraphV2(kind)


def _d4(fields, index):
    # A shared transpose and pair of flips represents one square symmetry.
    # Only spatial axes change, including for [B,T,C,H,W] inputs.
    if index & 4:
        fields = [field.transpose(-2, -1) for field in fields]
    axes = tuple(axis for axis, bit in ((-2, 2), (-1, 1)) if index & bit)
    return [field.flip(axes) for field in fields] if axes else fields


def train(c, row, train_set, val_loader, out, protocol):
    started = perf_counter()
    kind, base, physics, seed, aug, rid = (
        row[k] for k in ("kind", "base", "physics", "seed", "aug", "run_id")
    )
    if aug not in ("raw", "d4") or base not in loss_v2.LOSSES:
        raise ValueError(f"Invalid augmentation or loss for {rid}")
    if physics == "both" and base == "bce_dice":
        objective = c["objective"]
    elif physics in loss_v2.PHYSICS:
        objective = loss_v2.objective
    else:
        raise ValueError(f"Invalid physics setting for {rid}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This study requires a BF16-capable CUDA GPU")
    device = torch.device("cuda")
    hardware = dict(node=os.getenv("NODE_NAME"), gpu=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), cuda=torch.version.cuda)
    out.mkdir(parents=True, exist_ok=True)
    last_path, best_path = out / "last.pt", out / "best.pt"
    for path in (last_path, best_path):
        if path.exists():
            check = torch.load(path, map_location="cpu", weights_only=True)
            if check["protocol"] != protocol or check.get("run_id") != rid:
                raise ValueError(f"Checkpoint mismatch at {path}")
            del check
    torch.manual_seed(seed)
    model = make_model(c, kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)
    epochs = c["EPOCHS"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    history, start, prior_time = [], 0, 0.0
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        history, start = checkpoint["history"], checkpoint["epoch"]
        prior_time = checkpoint["elapsed"]
        del checkpoint
    if start != len(history) or start > epochs:
        raise ValueError(f"Invalid resume history for {rid}")
    if start and not best_path.exists():
        raise FileNotFoundError(best_path)
    # A prior worker may have saved a better model ahead of its resume point.
    # Preserve it while replaying any epochs since the last four-epoch boundary.
    best = -1.0
    if best_path.exists():
        best = torch.load(best_path, map_location="cpu", weights_only=True)["metrics"]["score"]
    for epoch in range(start + 1, epochs + 1):
        epoch_seed = seed * 1000 + epoch
        torch.manual_seed(epoch_seed)
        order = torch.Generator().manual_seed(epoch_seed)
        rng = random.Random(epoch_seed)
        loader = c["batch_loader"](train_set, order)
        model.train()
        total = 0.0
        for step, batch in enumerate(loader, 1):
            fields = [t.to(device, non_blocking=True) for t in batch[:-1]]
            if aug == "d4":
                fields = _d4(fields, rng.randrange(8))
            x, terrain, y, valid, future, future_valid = fields
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, terrain)
            loss = objective(logits, y, valid, future, future_valid, None, base, physics, epoch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{rid} epoch {epoch} step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += loss.detach().item()
            if step == 1 and epoch == start + 1:
                print(f"{rid} epoch {epoch} step 1/{len(loader)} loss={total:.5f}", flush=True)
        scheduler.step()
        metrics = c["evaluate"](model, val_loader, device)
        score = metrics["score"]
        if not math.isfinite(score) or not all(map(math.isfinite, metrics["iou"])):
            raise FloatingPointError(f"{rid} invalid validation metrics at epoch {epoch}")
        history.append(dict(epoch=epoch, loss=total / len(loader), score=score, iou=metrics["iou"]))
        if score > best:
            best = score
            c["save_pt"](best_path, dict(protocol=protocol, run_id=rid, model=model.state_dict(),
                                         epoch=epoch, metrics=metrics))
        c["atomic_text"](out / "history.json", json.dumps(history, allow_nan=False))
        if epoch % 4 == 0 or epoch == epochs:
            c["save_pt"](last_path, dict(protocol=protocol, run_id=rid, model=model.state_dict(),
                                         optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                                         history=history, epoch=epoch, best=best,
                                         elapsed=prior_time + perf_counter() - started))
        print(f"{rid} epoch {epoch}/{epochs} validation={score:.5f} best={best:.5f}", flush=True)
    selected = torch.load(best_path, map_location="cpu", weights_only=True)
    return dict(**selected["metrics"], epoch=selected["epoch"],
                elapsed=prior_time + perf_counter() - started, hardware=hardware)
