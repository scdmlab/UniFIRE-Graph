"""Collect 3D window scores from read-only NRP logs, once or with --watch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import time

from collect_windows import query, scan
from launch_v3 import read, save
from report_windows import per_seed


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs/unified_wildfire_ts3d"
SPLITS = ("val", "test")


def collect():
    plan = read(OUT / "plan.json")
    rows = {r["run_id"]: r for r in plan["rows"]}
    days = plan["days"]
    if (not rows or len(rows) != len(plan["rows"]) or days != [10, 8, 5, 3, 2, 1]
            or any(not re.fullmatch(r"[\w.-]+", rid) for rid in rows)):
        raise ValueError("Invalid 3D study plan")
    manifest = read(OUT.parent / "nrp_unified_wildfire_v1/input/manifest.json")
    records, checkpoints, support = {}, {}, {}

    def verify(r, source=None):
        rid, split, d = r["run_id"], r["split"], r["days"]
        if (r["id"] != plan["id"] or rid not in rows or split not in SPLITS
                or type(d) is not int or d not in days
                or any(r[k] != v for k, v in rows[rid].items())):
            raise ValueError(f"Wrong 3D record {rid}, {split}, {d}")
        path = OUT / split / f"{rid}_{d:02d}.json"
        if source is not None and source != path:
            raise ValueError(f"Misplaced 3D record {source}")
        if path in records:
            if records[path] != r:
                raise ValueError(f"Conflicting records for {path}")
            return
        ckpt = r["epoch"], r["checkpoint_sha256"]
        if (type(ckpt[0]) is not int or not re.fullmatch("[0-9a-f]{64}", ckpt[1])
                or checkpoints.setdefault(rid, ckpt) != ckpt):
            raise ValueError(f"Checkpoints differ for {rid}")
        if "score" not in r or len(r["iou"]) != 7:
            raise ValueError(f"Missing 3D scores in {path}")
        # Recompute event-macro IoU and reject differing ground truth across windows.
        support[split], _ = per_seed(split, d, r["kind"], r, sorted(manifest[split]),
                                     support.get(split))
        records[path] = r

    for split in SPLITS:
        for path in (OUT / split).glob("*.json"):
            verify(read(path), path)
    cached = set(records)
    selector = "study=" + plan["id"] + ",app.kubernetes.io/part-of=tang-wildfire-ts3d"
    pods = json.loads(query("get", "pods", "-l", selector, "-o", "json"))["items"]
    print(datetime.now().astimezone().isoformat(timespec="seconds"), flush=True)
    states = []
    with ThreadPoolExecutor(4) as pool:
        for status, results in pool.map(scan, pods):
            states.append(status)
            for r in results:
                verify(r)
            latest = status.get("latest", "")
            epoch = re.search(r"epoch (\d+)/(\d+) validation=", latest)
            eta = ""
            if epoch and status["phase"] == "Running":
                # worker_v6 prints elapsed time even on epochs without validation.
                current, total = map(int, epoch.groups())
                elapsed = re.search(r"seconds=([\d.]+)", latest)
                if elapsed and current:
                    status["seconds_per_epoch"] = round(float(elapsed[1]) / current, 2)
                if status.get("seconds_per_epoch"):
                    remaining = (total - current) * status["seconds_per_epoch"]
                    status["training_seconds_left"] = round(remaining)
                    eta = f"~{remaining / 60:.1f} min left in this training run"
            print(status["pod"], status["phase"], status.get("gpu", ""), latest, eta, flush=True)
    for path in sorted(records.keys() - cached):
        save(path, records[path])
    save(OUT / "status.json", states)
    expected = len(rows) * len(days)
    for split in SPLITS:
        n = sum(r["split"] == split for r in records.values())
        print(f"{split} {n}/{expected}", flush=True)
    complete = sum(all(OUT / split / f"{rid}_{d:02d}.json" in records
                       for split in SPLITS for d in days) for rid in rows)
    print(f"Complete runs {complete}/{len(rows)}", flush=True)
    if complete == len(rows):
        print("All paired controls complete",flush=True)
        return True
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    errors = 0
    while True:
        try:
            completed=collect()
            from report_ts3d import main as report
            report()
            if completed or not args.watch:
                break
            errors = 0
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            errors += 1
            if not args.watch or errors >= 6:
                raise
            print("Read interrupted, retrying", exc, flush=True)
        time.sleep(65)


