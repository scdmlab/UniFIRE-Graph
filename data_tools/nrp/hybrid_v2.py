"""Experiment 1. Fixed lead-time routing of paired Graph checkpoints, no training.

Run from the project root with Python + PyTorch, adding --replay for BF16 CUDA
inference on the archived event inputs. The original counts suffice for all
seven primary outputs. Cumulative BA needs the original per-pixel predictions.
"""
import argparse
import csv
import hashlib
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import torch

from paired_metrics import SEEDS, iou
from task_sharing import TASKS, task_model
from unified_worker import colab_definitions


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/nrp_unified_wildfire_v1"
SUBSET = ROOT / "outputs/unified_wildfire_42_43_45"
NOTEBOOK = ROOT / "data_tools/colab/unified_wildfire_a100.ipynb"
SYSTEMS = ("joint", "separate", "hybrid")
PRIMARY = ("af", "ba", *(f"front_day_{n}" for n in range(1, 6)))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def route(joint, separate, cat):
    """Join AF, BA and D1 from Unified to D2–5 from the Separate front head."""
    return cat([joint[:, :3], separate[:, 3:7]], 1)


def archived_results(manifest, tar):
    test = read(SUBSET / "final-results/paired_test_counts.json")
    original = json.load(tar.extractfile("task-sharing-v1/paired_test_counts.json"))
    if test != [row for row in original if row["seed"] in SEEDS]:
        raise ValueError("Subset test counts differ from the original archive")
    test = {(r["seed"], r["system"]): r["counts"] for r in test}
    checkpoints, val, protocols = {}, {}, set()
    for seed in SEEDS:
        parts = {}
        for task in ("joint", *TASKS):
            folder = f"task-sharing-v1/{task}/{seed}_graph_bce_dice_none"
            state = torch.load(tar.extractfile(folder + "/best.pt"), map_location="cpu", weights_only=True)
            protocols.add(state["protocol"])
            checkpoints[seed, task] = state["model"]
            counts = state["metrics"]["event_counts"]
            if set(counts) != set(manifest["val"]):
                raise ValueError(f"Validation events differ for {folder}")
            parts[task] = counts
        val[seed, "joint"] = parts["joint"]
        val[seed, "separate"] = {e: sum((parts[t][e] for t in TASKS), []) for e in manifest["val"]}
    if len(protocols) != 1:
        raise ValueError("Mismatched checkpoint protocols")
    return val, test, checkpoints, protocols.pop()


def assemble(rows, events):
    """Route raw sufficient statistics before any averaging, retaining pairings."""
    expected = {(s, m) for s in SEEDS for m in SYSTEMS[:2]}
    if set(rows) != expected or any(set(r) != set(events) for r in rows.values()):
        raise ValueError("Missing or unexpected seed/system/event")
    arrays = {}
    for name in SYSTEMS[:2]:
        x = np.asarray([[rows[s, name][e][:7] for e in sorted(events)] for s in SEEDS])
        if x.shape != (len(SEEDS), len(events), 7, 3) or x.dtype.kind not in "iu" or (x < 0).any():
            raise ValueError("Expected seven nonnegative TP/FP/FN triplets")
        arrays[name] = x
    j, s = arrays.values()
    if not np.array_equal(j[..., 0] + j[..., 2], s[..., 0] + s[..., 2]):
        raise ValueError("Paired ground-truth pixel totals differ")
    arrays["hybrid"] = np.stack([route(a, b, np.concatenate) for a, b in zip(j, s)])
    return arrays


def metrics(x):
    scores = iou(x)
    result = {k: scores[..., n] for n, k in enumerate(PRIMARY)}
    front = scores[..., 2:7].mean(-1)
    result["front_mean"] = front
    result["three_task_mean"] = (scores[..., 0] + scores[..., 1] + front) / 3
    if x.shape[-2] == 12:
        result["reconstructed_ba_mean"] = scores[..., 7:].mean(-1)
    return result


def summary(arrays):
    """Bootstrap paired fires with the original three retained seeds held fixed."""
    values = {m: metrics(x) for m, x in arrays.items()}
    n = arrays["hybrid"].shape[1]
    draws = np.random.default_rng(731).integers(n, size=(10000, n))
    result = {}
    for k, v in values["hybrid"].items():
        row = {m: float(vals[k].mean()) for m, vals in values.items()}
        for m in SYSTEMS[:2]:
            delta = v - values[m][k]
            boots = delta.mean(0)[draws].mean(1)
            row["hybrid_minus_" + m] = dict(delta=float(delta.mean()),
                by_seed=delta.mean(1).tolist(), event_ci95=np.quantile(boots, [.025, .975]).tolist())
        result[k] = row
    # The primary metric awards 1 when both prediction and target are empty.
    # A diagnostic excludes event/horizon pairs with no target growth.
    growth = {}
    for m, x in arrays.items():
        x = x[..., 2:7, :]
        mask = x[..., 0] + x[..., 2] > 0
        scores = iou(x)
        growth[m] = dict(d1=float(scores[..., 0][mask[..., 0]].mean()),
                         all_positive_event_days=float(scores[mask].mean()),
                         d1_events=int(mask[0, :, 0].sum()),
                         event_days=int(mask[0].sum()))
    result["positive_growth_only_diagnostic"] = growth
    return result


@torch.inference_mode()
def replay(manifest, checkpoints):
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("Pixel replay requires BF16 CUDA")
    c = colab_definitions(NOTEBOOK)
    group = manifest["test"]
    events = sorted(group)
    source = c["Windows"](SOURCE / "input/events", group)
    hashes = read(SOURCE / "upload.sha256.json")
    for e in events:
        archive = source.root / (e + ".zip")
        if digest(archive) != hashes["events/" + archive.name]:
            raise ValueError(f"Incorrect event archive {e}")
        with zipfile.ZipFile(archive) as z:
            source.cache[e] = [np.load(z.open(f + ".npy")) for f in ("image", "label", "static")]
    loader = c["batch_loader"](c["GPUWindows"](source))
    source.cache.clear()
    totals = {m: np.zeros((len(SEEDS), len(events), 12, 3), dtype=np.int64) for m in SYSTEMS}
    for i, seed in enumerate(SEEDS):
        models = {}
        for task in ("joint", *TASKS):
            model = task_model(c["Unified"], task)
            model.load_state_dict(checkpoints[seed, task])
            models[task] = model.cuda().eval()
        for x, s, y, v, future, fv, ids in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                j = models["joint"](x, s)
                a = torch.cat([models[t](x, s) for t in TASKS], 1)
            for m, z in zip(SYSTEMS, (j, a, route(j, a, torch.cat))):
                p = z.float().sigmoid()
                cumulative = 1 - (1-p[:, 1:2]) * (1-p[:, 2:]).cumprod(1)
                counts = torch.cat([c["counts"](z, y, v), c["counts"](cumulative-.5, future, fv)], 1)
                for event, row in zip(ids, counts.cpu().numpy()):
                    totals[m][i, events.index(event)] += row
        print(f"BF16 replay of {seed} complete", flush=True)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/unified_wildfire_v2/hybrid")
    args = parser.parse_args()
    manifest = read(SUBSET / "input/manifest.json")
    archive = SOURCE / "final-results/sharing.tar"
    checksum = digest(archive)
    if checksum != read(archive.parent / "archive_manifest.json")[archive.name]["sha256"]:
        raise ValueError("Archive checksum mismatch")
    if manifest != read(SOURCE / "input/manifest.json"):
        raise ValueError("Original and retained data splits differ")
    with tarfile.open(archive) as tar:
        val, test, weights, protocol = archived_results(manifest, tar)
    report = dict(seeds=list(SEEDS), protocol=protocol, archive_sha256=checksum,
                  source="Paired Graph BCE + Dice without physics. Post hoc 42/43/45 sensitivity subset.",
                  routing="Unified AF, BA, D1. Separate D2-D5. Same origin, no recursive input.",
                  status="Exploratory. The routing rule was proposed after viewing the test horizons.",
                  metric="Macro IoU by event, then seeds. Empty union gives 1. Equal task weighting.",
                  intervals="Paired bootstrap over fires only. Descriptive for a post hoc rule.")
    args.out.mkdir(parents=True, exist_ok=True)
    records, saved = [], {}
    for split, rows in (("val", val), ("test", test)):
        counts = assemble(rows, manifest[split])
        saved[split] = dict(events=sorted(manifest[split]), channels=list(PRIMARY),
                            counts={k: x.tolist() for k, x in counts.items()})
        report[split] = summary(counts)
        for m, x in counts.items():
            for i, seed in enumerate(SEEDS):
                records.append(dict(split=split, system=m, seed=seed,
                                    **{k: float(v[i].mean()) for k, v in metrics(x).items()}))
        for k in ("front_mean", "three_task_mean"):
            print(split, k, report[split][k], flush=True)
    with (args.out / "by_seed.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    (args.out / "event_counts.json").write_text(json.dumps(saved), encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.replay:
        rerun = replay(manifest, weights)
        replay_report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                             seeds=list(SEEDS), notebook_sha256=digest(NOTEBOOK),
                             test=summary(rerun), replay_minus_archived={})
        for m in SYSTEMS:
            replay_report["replay_minus_archived"][m] = {
                k: replay_report["test"][k][m] - report["test"][k][m] for k in metrics(counts[m])}
        print("Auxiliary BA", replay_report["test"]["reconstructed_ba_mean"], flush=True)
        print("Replay deltas", replay_report["replay_minus_archived"], flush=True)
        np.savez_compressed(args.out / "replay_counts.npz", events=sorted(manifest["test"]),
                            seeds=SEEDS, **rerun)
        (args.out / "replay.json").write_text(json.dumps(replay_report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
