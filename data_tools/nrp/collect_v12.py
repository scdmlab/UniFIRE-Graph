"""Collect one V12 phase from read-only NRP logs, once or with --watch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from collect_windows import query, scan
from launch_v3 import read, save
from report_v5 import validate


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs/unified_wildfire_v12"
SPLITS = ("val", "test")


def collect(split):
    if split not in SPLITS:
        raise ValueError("Expected val or test")
    plan = read(OUT / "plan.json")
    rows = {r["run_id"]: r for r in plan["rows"]}
    days = plan["days"]
    seeds = [42, 43, 45]
    kinds = {r["kind"] for r in rows.values()}
    if (len(rows) != 15 or len(plan["rows"]) != 15 or days != [10, 8, 5, 3, 2, 1]
            or plan["epochs"] != 40 or plan["seeds"] != seeds
            or len(kinds) != 5 or not {"node", "uniform"} <= kinds
            or any(not re.fullmatch(r"[\w.-]+", k) for k in kinds)
            or set(rows) != {f"{s}_{k}" for s in seeds for k in kinds}
            or any(r["run_id"] != f"{r['seed']}_{r['kind']}" for r in rows.values())):
        raise ValueError("Invalid V12 study plan")
    wanted, selected = set(rows), {}
    if split == "test":
        selection = read(OUT / "selection.json")
        winner = selection["kind"]
        wanted = {f"{s}_{k}" for s in seeds for k in ("node", "uniform", winner)}
        selected = selection["checkpoints"]
        if (selection["id"] != plan["id"] or winner not in kinds - {"node", "uniform"}
                or len(selection["run_ids"]) != 9 or set(selection["run_ids"]) != wanted
                or set(selected) != wanted):
            raise ValueError("Invalid V12 test selection")
    manifest = read(OUT.parent / "nrp_unified_wildfire_v1/input/manifest.json")
    records, checkpoints, support = {}, {}, {}

    def verify(r, phase, source=None):
        rid, d = r["run_id"], r["days"]
        if (r["id"] != plan["id"] or r["split"] != phase or rid not in rows
                or (phase == "test" and rid not in wanted) or type(d) is not int or d not in days
                or any(r[k] != v for k, v in rows[rid].items())):
            raise ValueError(f"Unexpected V12 record {rid}, {phase}, {d}")
        path = OUT / phase / f"{rid}_{d:02d}.json"
        if source is not None and source != path:
            raise ValueError(f"Misplaced V12 record {source}")
        if path in records:
            if records[path] != r:
                raise ValueError(f"Conflicting records for {path}")
            return
        # The same selected checkpoint must serve all six histories and both splits.
        ckpt = r["epoch"], r["checkpoint_sha256"], r["selection_score"]
        if (type(ckpt[0]) is not int or not 1 <= ckpt[0] <= plan["epochs"]
                or (ckpt[0] != 1 and ckpt[0] % plan.get("validate_every", 2))
                or not re.fullmatch("[0-9a-f]{64}", ckpt[1]) or not math.isfinite(ckpt[2])
                or (rid in selected and selected[rid] != ckpt[1])
                or checkpoints.setdefault(rid, ckpt) != ckpt):
            raise ValueError(f"Invalid or mismatched V12 checkpoint for {rid}")
        events = sorted(manifest[phase])
        if phase not in support:
            counts = np.asarray([r["event_counts"][e] for e in events])
            if counts.shape != (len(events), 7, 3):
                raise ValueError(f"Invalid event counts for {rid}")
            support[phase] = counts[..., 0] + counts[..., 2]
        validate(r, events, support[phase])
        records[path] = r

    def verify_metrics():
        for rid, (_, _, metric) in checkpoints.items():
            paths = [OUT / "val" / f"{rid}_{d:02d}.json" for d in days]
            if all(p in records for p in paths):
                scores = [records[p]["score"] for p in paths]
                expected = .75 * sum(scores) / len(scores) + .25 * scores[0]
                if not math.isclose(metric, expected, rel_tol=0, abs_tol=1e-7):
                    raise ValueError(f"V12 selection score mismatch for {rid}")

    # Validation collection never accesses test files. Test collection first
    # verifies the frozen validation checkpoints before accepting any logs.
    for phase in (("val",) if split == "val" else SPLITS):
        for path in (OUT / phase).glob("*.json"):
            verify(read(path), phase, path)
        if split == "test" and phase == "val" and len(records) != len(rows) * len(days):
            raise ValueError("Incomplete V12 validation records before test collection")
    verify_metrics()
    cached = set(records)
    selector = f"study={plan['id']},app.kubernetes.io/part-of=tang-wildfire-v12,phase={split}"
    pods = json.loads(query("get", "pods", "-l", selector, "-o", "json"))["items"]
    print(datetime.now().astimezone().isoformat(timespec="seconds"), flush=True)
    states = []
    with ThreadPoolExecutor(4) as pool:
        for status, results in pool.map(scan, pods):
            states.append(status)
            for r in results:
                verify(r, split)
            latest = status.get("latest", "")
            epoch = re.search(r"epoch (\d+)/40 validation=", latest)
            elapsed = re.search(r"seconds=([\d.]+)", latest)
            eta = ""
            if epoch and elapsed and int(epoch[1]) and status["phase"] == "Running":
                current = int(epoch[1])
                rate = float(elapsed[1]) / current
                remaining = (plan["epochs"] - current) * rate
                status.update(seconds_per_epoch=round(rate, 2), training_seconds_left=round(remaining))
                eta = f"~{remaining / 60:.1f} min left in this training run"
            print(status["pod"], status["phase"], status.get("gpu", ""), latest, eta, flush=True)
    verify_metrics()
    for path in sorted(records.keys() - cached):
        save(path, records[path])
    save(OUT / f"status_{split}.json", states)
    n = sum(r["split"] == split for r in records.values())
    complete = sum(all(OUT / split / f"{rid}_{d:02d}.json" in records for d in days)
                   for rid in wanted)
    print(f"{split} {n}/{len(wanted) * len(days)}, complete runs {complete}/{len(wanted)}", flush=True)
    return complete == len(wanted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    errors = 0
    while True:
        try:
            if collect(args.split) or not args.watch:
                break
            errors = 0
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            errors += 1
            if not args.watch or errors >= 6:
                raise
            print("Read interrupted, retrying", exc, flush=True)
        time.sleep(25)
