"""Secondary control for Experiment 1. Replace only Separate's first growth map.

Run after hybrid_v2.py. Only archived event counts are required for this step.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from paired_metrics import SEEDS, iou


ROOT = Path(__file__).resolve().parents[2] / "outputs/unified_wildfire_v2/hybrid"
CHANNELS = ["af", "ba", *[f"front_day_{i}" for i in range(1, 6)]]


def scores(counts):
    s = iou(counts)
    front = s[..., 2:].mean(-1)
    return dict(zip(CHANNELS, s.transpose(2, 0, 1)), front_mean=front,
                three_task_mean=(s[..., 0] + s[..., 1] + front) / 3)


def compare(data):
    n = len(data["events"])
    if not n or n != len(set(data["events"])) or data["channels"] != CHANNELS:
        raise ValueError("Missing events, duplicated events or unexpected channel order")
    joint, separate = (np.asarray(data["counts"][m]) for m in ("joint", "separate"))
    for x in (joint, separate):
        if x.shape != (len(SEEDS), n, 7, 3) or x.dtype.kind not in "iu" or (x < 0).any():
            raise ValueError("Expected nonnegative paired TP/FP/FN counts")
    if not np.array_equal(joint[..., 0] + joint[..., 2], separate[..., 0] + separate[..., 2]):
        raise ValueError("Paired targets differ")
    control = separate.copy()
    control[:, :, 2] = joint[:, :, 2]
    baseline = scores(separate)
    draws = np.random.default_rng(731).integers(n, size=(10000, n))
    result = {"n_events": n}
    for key, values in scores(control).items():
        delta = values - baseline[key]
        boot = delta.mean(0)[draws].mean(1)
        result[key] = dict(front_only=float(values.mean()), separate=float(baseline[key].mean()),
                           front_only_by_seed=values.mean(1).tolist(),
                           front_only_minus_separate=dict(delta=float(delta.mean()),
                               by_seed=delta.mean(1).tolist(),
                               event_ci95=np.quantile(boot, [.025, .975]).tolist()))
    return result


def main():
    source = (ROOT / "event_counts.json").read_bytes()
    paired = json.loads(source)
    primary = json.loads((ROOT / "summary.json").read_text(encoding="utf-8"))
    if tuple(primary["seeds"]) != SEEDS:
        raise ValueError("Unexpected seed order")
    result = dict(study="Experiment 1 secondary control using four Graph checkpoints per seed",
                  status=primary["status"], seeds=SEEDS, source=primary["source"],
                  protocol=primary["protocol"], event_counts_sha256=hashlib.sha256(source).hexdigest(),
                  routing="Separate AF, BA, D2–D5. Unified D1. No recursive input.",
                  metric=primary["metric"], intervals=primary["intervals"],
                  bootstrap=dict(draws=10000, seed=731),
                  auxiliary="Cumulative BA is unavailable from channel counts alone.")
    for split in ("val", "test"):
        report = result[split] = compare(paired[split])
        for k in (*CHANNELS, "front_mean"):
            reference = primary[split][k]["separate" if k in ("af", "ba") else "hybrid"]
            if abs(report[k]["front_only"] - reference) > 1e-14:
                raise ValueError(f"Routing mismatch for {split} {k}")
        for k in ("front_day_1", "front_mean", "three_task_mean"):
            print(split, k, report[k])
    (ROOT / "front_only.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
