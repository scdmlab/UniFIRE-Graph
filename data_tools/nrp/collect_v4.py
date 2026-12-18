"""Finite read-only monitor for V4 jobs. Never rank using test metrics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import subprocess
import time

from collect_windows import query, scan
from launch_v4 import OUT, read, save


def collect():
    plan = read(OUT/"plan.json")
    runs = {r["run_id"]:r for r in plan["rows"]}
    selector = "study=" + plan["id"] + ",app.kubernetes.io/part-of=tang-wildfire-v4"
    pods = json.loads(query("get","pods","-l",selector,"-o","json"))["items"]
    states = []
    print(datetime.now().astimezone().isoformat(timespec="seconds"),flush=True)
    with ThreadPoolExecutor(4) as pool:
        for status, records in pool.map(scan,pods):
            states.append(status)
            print(status["pod"].split(plan["id"][:10]+"-")[-1], status["phase"],
                  status.get("gpu",""), status.get("seconds_per_epoch",""),
                  status.get("tests",0), status.get("latest",""),flush=True)
            for r in records:
                rid, split = r["run_id"],r["split"]
                assert r["id"]==plan["id"] and split in ("val","test")
                assert all(r[k]==v for k,v in runs[rid].items())
                assert len(r["event_counts"]) == (7 if split=="val" else 12)
                f = OUT/split/(rid+".json")
                if f.exists():
                    assert read(f)==r, str(f)
                else:
                    save(f,r)
    save(OUT/"status.json",states)
    completed = []
    for split in ("val","test"):
        found = {p.stem for p in (OUT/split).glob("*.json")}
        assert found <= runs.keys()
        completed.append(len(found))
    print("val/test",completed,"expected",len(runs),flush=True)
    done = min(completed)==len(runs)
    running = any(s["phase"] in ("Pending","Running") for s in states)
    if not running and not done:
        raise RuntimeError("Incomplete run, check Yaml and PVC")
    if done and not running:
        import report_v4
        report_v4.main()
        return True
    return False


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    deadline=time.monotonic()+6500
    errors=0
    while True:
        try:
            if collect() or not args.watch:
                break
            errors=0
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            errors+=1
            if not args.watch or errors>=6:
                raise
            print("Collection interrupted, retrying",exc,flush=True)
        if time.monotonic()>deadline:
            raise TimeoutError("Check pod status")
        time.sleep(60)
