"""Validation-first V8 refinement. Test phase requires the locked digest of each selected run."""
import argparse
import hashlib
import json
from launch_v6 import HERE, OUT as V6, read, save

OUT = V6.parent / "unified_wildfire_v8"
ARMS = ("point","message")


def configure():
    base=read(V6/"a100.json")
    data=base["items"][0]["data"]
    prev=json.loads(data.pop("plan.json"))
    assert prev == read(V6/"plan.json")
    for name,sha in prev["files"].items():
        assert hashlib.sha256(data[name].encode()).hexdigest() == sha
    del data["worker_v6.py"]
    for n in ("worker_v8.py","universal_v8.py"):
        data[n]=(HERE/n).read_bytes().decode()
    p={k:prev[k] for k in ("original","days","seeds","schedule","lr","validate_every","epochs")}
    p.update(reference=prev["id"],rows=[dict(seed=seed,kind=kind,base="bce_dice",physics="arrival",aug="d4",
        run_id=f"{seed}_{kind}") for seed in p["seeds"] for kind in ARMS],
        files={n:hashlib.sha256(v.encode()).hexdigest() for n,v in data.items()},
        train="Train from scratch with identical V6 initialization and schedule. Add a learned daily feature "
              "branch at 1/4 scale. The point arm retains V6 Space, with no additional cross-node messages.",
        target="Only test if the message arm exceeds V6 Space on ten days, the six-window mean and at least "
               "four durations and exceeds the point arm on six-window mean. One validation checkpoint per seed "
               "maximizing 0.75 * mean + 0.25 * 10-day. No test-based reselection.")
    p["id"]=p["plan_id"]=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists():
        assert read(OUT/"plan.json") == p
    data["plan.json"]=json.dumps(p)
    return p,base


def select(p):
    from report_v8 import passes
    assert passes(), "Failed validation gate"
    hashes={}
    for row in p["rows"]:
        rid=row["run_id"]
        sha,={read(OUT/"val"/f"{rid}_{d:02d}.json")["checkpoint_sha256"] for d in p["days"]}
        hashes[rid]=sha
    decision=dict(id=p["id"],kind="message",run_ids=list(hashes),checkpoints=hashes)
    save(OUT/"selection.json",decision)
    return decision


def generate(phase):
    p,base = configure()
    if phase == "val":
        save(OUT/"plan.json",p)
        lanes = 6
    else:
        assert read(OUT/"plan.json") == p
        base["items"][0]["data"]["selection.json"] = json.dumps(select(p))
        lanes = 3
    base["items"] = base["items"][:1+lanes]
    name = f"tang-wfv8-{p['id'][:10]}-{phase}"
    labels = {"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v8",
              "study":p["id"],"phase":phase}
    cm = base["items"][0]
    cm["metadata"] = dict(name=name,namespace="scdmlab",labels=labels)
    assert cm["immutable"]
    for i,j in enumerate(base["items"][1:]):
        label = dict(labels,lane=str(i),pool="a100")
        j["metadata"] = dict(namespace="scdmlab",name=f"{name}-{i}",labels=label)
        t = j["spec"]["template"]
        t["metadata"]["labels"] = label
        spec = t["spec"]
        spec["volumes"][1]["configMap"]["name"] = name
        if phase in ("val","test"):
            # This node took over five minutes to read the first ten training files.
            affinity = spec["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
            for term in affinity["nodeSelectorTerms"]:
                term["matchExpressions"].append(dict(key="kubernetes.io/hostname",operator="NotIn",
                                                     values=["ren-gp-argo-01.madren.org"]))
        assert spec["volumes"][0]["persistentVolumeClaim"]["claimName"] == "tang-unified-wildfire-v1"
        c, = spec["containers"]
        assert all(r["nvidia.com/a100"] == "1" for r in c["resources"].values())
        assert next(e["value"] for e in c["env"] if e["name"] == "LANE") == str(i)
        c["env"].append(dict(name="PHASE",value=phase))
        c["command"] = ["python","-u","-B","/study/worker_v8.py"]
    save(OUT/f"{phase}.json",base)
    print(name,len(p["rows"]),"training runs",lanes,"lanes")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("phase",choices=["val","test"])
    generate(a.parse_args().phase)
