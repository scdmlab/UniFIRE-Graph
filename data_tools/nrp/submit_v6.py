"""Start V6 workers as V5 workers finish. Never exceed eight combined Job slots."""
import json
import subprocess
import time
from collect_windows import query
from launch_v6 import OUT, V5, read


def create(objects):
    payload = json.dumps(dict(apiVersion="v1", kind="List", items=objects))
    subprocess.run(["kubectl", "--context", "nautilus", "-n", "scdmlab", "create", "-f", "-"],
                   input=payload, encoding="utf8", check=True)


def submit():
    p = read(OUT/"plan.json")
    config, *jobs = read(OUT/"a100.json")["items"]
    assert json.loads(config["data"]["plan.json"]) == p and len(jobs) == 8
    assert p["reference"] == read(V5/"plan.json")["id"]
    for job in jobs:
        assert job["metadata"]["name"].startswith("tang-wfv6-" + p["id"][:10] + "-a100-")
        c, = job["spec"]["template"]["spec"]["containers"]
        assert c["command"][-1] == "/study/worker_v6.py"
        assert all(r["nvidia.com/a100"] == "1" for r in c["resources"].values())
    if not query("get","configmap",config["metadata"]["name"],"--ignore-not-found","-o","name").strip():
        create([config])
    for _ in range(48):
        study = f"study in ({p['reference']},{p['id']})"
        existing = json.loads(query("get","jobs","-l",study,"-o","json"))["items"]
        names = {x["metadata"]["name"] for x in existing}
        todo = [j for j in jobs if j["metadata"]["name"] not in names]
        if not todo:
            return
        occupied = sum(not x.get("status",{}).get("succeeded") for x in existing)
        quota = json.loads(query("get","resourcequota","a100-limit","-o","json"))["status"]
        resource = "requests.nvidia.com/a100"
        available = min(8 - occupied, int(quota["hard"][resource]) - int(quota["used"][resource]))
        print("Slots in use", occupied, "remaining submissions", len(todo), "free", available, flush=True)
        if available > 0:
            create(todo[:available])
            if available >= len(todo):
                return
        time.sleep(15)
    raise RuntimeError("Check unfinished jobs before starting more lanes")


if __name__ == "__main__":
    submit()
