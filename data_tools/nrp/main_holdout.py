"""Score validation-selected checkpoints on the fixed TS-SatFire holdout."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from unified_worker import colab_definitions


def nearby(mask):
    """Binary dilation with grid Euclidean radius 1; outside the crop is absent."""
    h, w = mask.shape[-2:]
    pad = F.pad(mask, (1, 1, 1, 1), value=False)
    return (mask | pad[..., :h, 1:w+1] | pad[..., 2:, 1:w+1]
            | pad[..., 1:h+1, :w] | pad[..., 1:h+1, 2:])


def boundary_counts(pred, truth, valid):
    # Only observable transitions define interior foreground boundaries. Neither
    # the crop edge nor an unobserved neighbour supplies negative evidence.
    p = pred & valid & nearby(~pred & valid)
    t = truth & valid & nearby(~truth & valid)
    terms = [p & nearby(t), p, t & nearby(p), t]
    return torch.stack([x.sum((-1, -2)) for x in terms], dim=-1)


def batch_stats(c, logits, y, valid, future, future_valid, row_ha):
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite model prediction")
    counts = c["counts"](logits, y, valid)
    prob = logits.float().sigmoid()
    cumulative = 1 - (1-prob[:, 1:2]) * (1-prob[:, 2:]).cumprod(1)
    reconstructed = c["counts"](cumulative-0.5, future, future_valid)
    pred, truth, observed = logits >= 0, y.bool(), valid.bool()
    # One surface-area weight per image row, in hectares.
    area_by_row = row_ha.unsqueeze(-1)
    ba_delta = (pred[:, 1] & observed[:, 1]).int() - (truth[:, 1] & observed[:, 1]).int()
    signed_px = ba_delta.sum((-1,-2))
    signed_ha = (ba_delta * area_by_row).sum((-1,-2))
    pred, truth, observed = pred[:, 2:], truth[:, 2:], observed[:, 2:]
    empty_truth = observed.any((-1,-2)) & ~(truth & observed).any((-1,-2))
    fp_rows = (pred & observed).sum(-1) * empty_truth.unsqueeze(-1)
    return {
        "counts": counts,
        "reconstructed_ba_counts": reconstructed,
        "boundary_counts": boundary_counts(pred, truth, observed),
        "ba_signed_error_px_sum": signed_px,
        "ba_abs_error_px_sum": signed_px.abs(),
        "ba_signed_error_ha_sum": signed_ha,
        "ba_abs_error_ha_sum": signed_ha.abs(),
        "no_growth_windows": empty_truth.long(),
        "no_growth_fp_px": fp_rows.sum(-1),
        "no_growth_fp_ha": (fp_rows * row_ha[:, None, :]).sum(-1),
    }


@torch.inference_mode()
def score(c, model, loader, areas, expected, device):
    events = {}
    for x, terrain, y, valid, future, future_valid, names in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x, terrain)
        stats = batch_stats(c, logits, y, valid, future, future_valid,
                            torch.stack([areas[name] for name in names]))
        for key, tensor in stats.items():
            for name, entry in zip(names, tensor.cpu().numpy()):
                event = events.setdefault(name, {"windows": 0})
                event[key] = event.get(key, 0) + entry
        for name in names:
            events[name]["windows"] += 1
    if {k:v["windows"] for k,v in events.items()} != expected:
        raise ValueError("Event or window count changed during evaluation")
    return {e:{k:np.asarray(v).tolist() for k,v in d.items()} for e,d in events.items()}


def main():
    import fcntl

    root = Path("/workspace")
    work = root / "main-holdout-v1"
    plan = json.loads((work/"plan.json").read_text())
    manifest = json.loads((root/"inbox/manifest.json").read_text())
    here = Path(__file__).parent
    c = colab_definitions(here/"unified_wildfire_a100.ipynb")
    protocol = dict(version=1, manifest=manifest, batch=c["BATCH"], epochs=c["EPOCHS"],
                    window=c["T"], horizon=c["K"])
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if plan["protocol"] != fingerprint or not plan["plan_id"]:
        raise ValueError("Unrecognized holdout plan or training protocol")
    if tuple(plan["seeds"]) != c["SEEDS"] or set(plan["selected_by_model"]) != set(c["MODELS"]):
        raise ValueError("Holdout plan differs from the active model or seed list")
    runs = plan["runs"]
    planned = {r["run_id"] for r in runs}
    if len(planned) != len(runs):
        raise ValueError("Plan includes duplicate runs")
    out = work/"results"
    if any(path.stem not in planned for path in out.glob("*.json")):
        raise ValueError(f"Results outside this plan in {out}. Use a separate holdout directory.")
    for r in runs:
        if (r["run_id"] != f"{r['seed']}_{r['model']}_{r['loss']}_{r['physics']}"
            or r["model"] not in c["MODELS"] or r["loss"] not in c["LOSSES"]
            or r["physics"] not in c["PHYSICS"] or int(r["seed"]) not in c["SEEDS"]):
            raise ValueError(f"Invalid experiment identifier: {r['run_id']}")
    slot, slots = int(os.environ.get("WILDFIRE_SLOT", "0")), int(os.environ.get("WILDFIRE_SLOTS", "1"))
    if slot not in range(slots):
        raise ValueError("Invalid worker slot")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A GPU with native BF16 support is required for the original inference precision")
    device = torch.device("cuda")
    print(f"Holdout slot {slot}/{slots} on {torch.cuda.get_device_name()}; plan {plan['plan_id']}", flush=True)
    geometry = json.loads((here/"holdout_grid_areas.json").read_text())
    expected = {k:len(v) for k,v in manifest["test"].items()}
    if len(expected) != 12 or sum(expected.values()) != 121 or geometry.keys() != expected.keys():
        raise ValueError("Unexpected test split or grid geometry")
    areas = {e:torch.tensor(g["row_area_ha"], dtype=torch.float64, device=device) for e,g in geometry.items()}
    loader = c["batch_loader"](c["GPUWindows"](c["Windows"](root/"events", manifest["test"])))
    out.mkdir(exist_ok=True)
    locks = work/"locks"
    locks.mkdir(exist_ok=True)
    for run in runs[slot::slots]:
        rid = run["run_id"]
        dest = out/(rid+".json")
        with (locks/(rid+".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if dest.exists():
                prior = json.loads(dest.read_text())
                if (prior["protocol"] != fingerprint or prior["plan_id"] != plan["plan_id"]
                    or prior["run_id"] != rid or {e:d["windows"] for e,d in prior["events"].items()} != expected):
                    raise ValueError(f"Unrelated existing result: {rid}")
                continue
            path = root/"runs"/rid/"best.pt"
            if not path.exists():
                path = work/"weights"/rid/"best.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            if state["protocol"] != fingerprint:
                raise ValueError(f"Incompatible checkpoint: {rid}")
            model = c["Unified"](run["model"])
            model.load_state_dict(state.pop("model"), strict=True)
            model.to(device).eval()
            events = score(c, model, loader, areas, expected, device)
            report = dict(run, protocol=fingerprint, plan_id=plan["plan_id"], events=events,
                          epoch=state["epoch"], gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
            c["atomic_text"](dest, json.dumps(report, allow_nan=False))
            print(f"Saved {rid}, epoch {state['epoch']}, 12 events, 121 windows", flush=True)
            del model
    print(f"COMPLETE holdout slot {slot}/{slots}", flush=True)


if __name__ == "__main__":
    main()
