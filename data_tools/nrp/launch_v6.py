"""Freeze V6 before any holdout results are used to compare the two families."""
import hashlib
import json
from launch_v5 import OUT as V5, HERE, SEEDS, read, save

OUT = V5.parent / "unified_wildfire_v6"


def generate():
    items = read(V5 / "a100.json")["items"]
    cm = items[0]
    files = cm["data"]
    prev = json.loads(files.pop("plan.json"))
    assert prev == read(V5 / "plan.json")
    for n in prev["files"]:
        assert hashlib.sha256(files[n].encode()).hexdigest() == prev["files"][n]
        if n.endswith("_v5.py"):
            del files[n]
    for n in ("universal_v6.py","evidence_v6.py","worker_v6.py"):
        files[n] = (HERE/n).read_bytes().decode()
    rows = [dict(seed=seed,kind=k,run_id=f"{seed}_{k}",base="bce_dice",physics="arrival",aug="d4")
            for seed in SEEDS for k in ("joint","self","plain","time","space")]
    p = {k:prev[k] for k in ("seeds","days","schedule","epochs","validate_every","original","target")}
    p.update(rows=rows,reference=prev["id"],lr=.0006,
             files={n:hashlib.sha256(src.encode()).hexdigest() for n,src in files.items()},
             train="From scratch, all parameters trainable. Same D4 transformations across observations, "
                   "static rasters and targets. Use only observed suffixes, no weather. "
                   "Same seed, date order, length schedule, loss and validation metric as V5.",
             controls="V2 Plain trained jointly on six durations with D4; self = matched local readouts "
                      "without extra cross-node edges. At one day time becomes local, joint retains space.",
             selection="Select one checkpoint per seed by weighted validation, 75% mean + 25% at 10 days. "
                       "Across V5 (detail,flow,relay) and V6 (time,space,joint) rank only by validation. "
                       "First prefer jointly beating old Plain, own universal Plain and own self at ten days, "
                       "then count of such lengths, then weighted score. All six lengths use one winner. "
                       "Keep every test result, no per-length selection.")
    p["id"] = p["plan_id"] = hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists() and read(OUT/"plan.json") != p:
        raise ValueError("Version already frozen")
    files["plan.json"] = json.dumps(p)
    name = "tang-wfv6-" + p["id"][:10]
    labels = {"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v6",
              "study":p["id"],"phase":"paired"}
    cm["metadata"] = dict(name=name,namespace="scdmlab",labels=labels)
    assert len(items) == 9 and cm["immutable"]
    for i,job in enumerate(items[1:]):
        meta = dict(labels,pool="a100",lane=str(i))
        job["metadata"] = dict(name=f"{name}-a100-{i}",namespace="scdmlab",labels=meta)
        pod = job["spec"]["template"]
        pod["metadata"]["labels"] = meta
        spec = pod["spec"]
        spec["volumes"][1]["configMap"]["name"] = name
        c = spec["containers"][0]
        assert next(e["value"] for e in c["env"] if e["name"] == "LANE") == str(i)
        assert all(r["nvidia.com/a100"] == "1" for r in c["resources"].values())
        c["command"] = ["python","-u","-B","/study/worker_v6.py"]
    save(OUT/"plan.json",p)
    save(OUT/"a100.json",dict(apiVersion="v1",kind="List",items=items))
    print(name,p["id"],len(rows),"runs",len(items)-1,"lanes")


if __name__ == "__main__":
    generate()
