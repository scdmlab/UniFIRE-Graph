"""Read only our NRP time-window logs. Verify IDs, recompute all paired metrics."""
import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import report_windows
from launch_windows import OUT, read, save


def query(*args):
    return subprocess.check_output(
        ["kubectl", "--context", "nautilus", "-n", "scdmlab", "--request-timeout=30s", *args],
        encoding="utf-8", timeout=55)


def scan(pod):
    name = pod["metadata"]["name"]
    phase = pod["status"]["phase"]
    status = dict(pod=name, phase=phase, node=pod["spec"].get("nodeName"))
    results = []
    if phase == "Pending":
        status["latest"] = pod["status"].get("containerStatuses", [{}])[0].get("state", {}).get(
            "waiting", {}).get("reason", "queued")
        return status, results
    log = query("logs", name, "--timestamps", "--tail=-1")
    times = []
    for line in log.splitlines():
        stamp, _, msg = line.partition(" ")
        if msg.startswith("GPU "):
            status["gpu"] = msg.split(" 2.6.0")[0][4:]
        elif msg.startswith("BEGIN "):
            times = []
        elif "/40 validation=" in msg:
            times.append(datetime.fromisoformat(stamp.replace("Z", "+00:00")))
        elif msg.startswith("SAVED "):
            try:
                r = json.loads(msg[6:])
            except json.JSONDecodeError:
                if phase == "Running":
                    continue
                raise
            results.append(r)
            msg = "saved " + r["split"] + " " + r["run_id"]
        elif msg and msg[0].isdigit() and ", " in msg:
            status["util_mem"] = msg
            continue
        if msg:
            status["latest"] = msg[:200]
    if len(times) > 1:
        status["seconds_per_epoch"] = round((times[-1]-times[0]).total_seconds()/(len(times)-1), 2)
    status["tests"] = sum(r["split"] == "test" for r in results)
    return status, results


def collect():
    plan = read(OUT / "plan.json")
    ids = {r["run_id"]: r for r in plan["rows"]}
    selector = "study=" + plan["id"] + ",app.kubernetes.io/part-of=tang-wildfire-windows"
    pods = json.loads(query("get", "pods", "-l", selector, "-o", "json"))["items"]
    print(datetime.now().astimezone().isoformat(timespec="seconds"), flush=True)
    states = []
    with ThreadPoolExecutor(4) as pool:
        for status, records in pool.map(scan, pods):
            states.append(status)
            print(status["pod"].split(plan["id"][:10] + "-")[-1], status["phase"],
                  status.get("gpu", ""), status.get("seconds_per_epoch", ""),
                  status.get("tests", 0), status.get("latest", ""), flush=True)
            for r in records:
                key, split = r["run_id"], r["split"]
                if (r["id"] != plan["id"] or split not in ("val", "test")
                        or any(r[k] != v for k, v in ids[key].items())):
                    raise ValueError("Record mismatch")
                path = OUT / split / (key + ".json")
                if path.exists():
                    if read(path) != r:
                        raise ValueError("Conflicting run record " + key)
                else:
                    save(path, r)
    save(OUT / "status.json", states)
    result = report_windows.main()
    done = all(result[split]["completed"] == len(ids) for split in ("val", "test"))
    active = any(s["phase"] in ("Pending", "Running") for s in states)
    if not active and not done:
        raise RuntimeError("No active pods. Check the job and PVC before resuming.")
    return done and not active


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    deadline, transient = time.monotonic() + 70*60, 0
    while True:
        try:
            if collect() or not args.watch:
                break
            transient = 0
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as e:
            transient += 1
            if transient >= 5 or not args.watch:
                raise
            print("Temporary collection error", e, flush=True)
        if time.monotonic() > deadline:
            raise TimeoutError("Check current pod status")
        time.sleep(50)
