"""Validation-first V9 refinement. Test phase requires the locked digest of each selected run."""
import argparse
import hashlib
import json
from launch_v6 import HERE, OUT as V6, read, save

OUT = V6.parent / "unified_wildfire_v9"
V8 = V6.parent / "unified_wildfire_v8"
ARMS = ("tune","detail","reach","both","focus")


def configure():
    base = read(V6/"a100.json")
    data = base["items"][0]["data"]
    data.pop("plan.json")
    del data["worker_v6.py"]
    data["universal_v8.py"]=(HERE/"universal_v8.py").read_bytes().decode()
    prev = read(V8/"plan.json")
    locked = read(V8/"selection.json")
    assert locked["id"]==prev["id"] and locked["kind"]=="message"
    assert set(data) == set(prev["files"])-{"worker_v8.py"}
    for name,value in data.items():
        assert hashlib.sha256(value.encode()).hexdigest()==prev["files"][name]
    for n in ("worker_v9.py","universal_v9.py","score_v9.py"):
        data[n]=(HERE/n).read_bytes().decode()
    p={k:prev[k] for k in ("original","days","seeds","schedule","validate_every")}
    initial={}
    for s in p["seeds"]:
        rid = f"{s}_message"
        records = [read(V8/"val"/f"{rid}_{d:02d}.json") for d in p["days"]]
        sha=locked["checkpoints"][rid]
        assert all(x["id"]==prev["id"] and x["checkpoint_sha256"]==sha and x["seed"]==s
                   and x["epoch"]==records[0]["epoch"] for x in records)
        initial[str(s)]=dict(path=f"/workspace/study-v8/{prev['id']}/runs/{rid}/best.pt",
                             run_id=rid,sha256=sha,epoch=records[0]["epoch"])
    p.update(reference=prev["id"], initial=initial, epochs=16, lr=.00007, lr_new=.0015,
        rows=[dict(seed=seed,kind=kind,base="bce_dice",physics="arrival",aug="d4",
                   run_id=f"{seed}_{kind}") for seed in p["seeds"] for kind in ARMS],
        files={n:hashlib.sha256(v.encode()).hexdigest() for n,v in data.items()},
        train="Fine-tune only AF and front paths from V8 Message. Keep shared encoder and BA frozen. "
              "tune=matched continuation, detail=AF thermal detail, reach=front annuli, both=both paths, "
              "focus=both plus positive-window AF Dice and D2-D5 coarse supervision.",
        target="Per seed maximize 75% mean + 25% ten-day validation quality (50% AF, 25% FFPM, "
               "25% nonempty FFPM). Only test a new variant and tune when the variant improves validation "
               "AF, FFPM, nonempty FFPM, mean and ten-day composite over V8 Message with BA delta >= -0.02 pp. "
               "Prefer more lengths with joint AF and nonempty FFPM gains then higher mean quality. "
               "Tie order detail, reach, both, focus. Use the same variant and checkpoint across lengths.")
    p["id"]=p["plan_id"]=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists():
        assert read(OUT/"plan.json")==p
    data["plan.json"]=json.dumps(p)
    return p,base


def select(p):
    from select_v9 import decide
    chosen=decide(p)
    if chosen is None:
        raise RuntimeError("No candidate met the validation criteria. Test remains closed.")
    hashes={}
    for row in p["rows"]:
        if row["kind"] not in ("tune", chosen):
            continue
        rid=row["run_id"]
        sha,={read(OUT/"val"/f"{rid}_{d:02d}.json")["checkpoint_sha256"] for d in p["days"]}
        hashes[rid]=sha
    decision=dict(id=p["id"],kind=chosen,run_ids=list(hashes),checkpoints=hashes)
    if (OUT/"selection.json").exists():
        assert read(OUT/"selection.json")==decision
    save(OUT/"selection.json",decision)
    return decision


def generate(phase):
    p,base = configure()
    if phase == "val":
        save(OUT/"plan.json",p)
        lanes = 8
    else:
        assert read(OUT/"plan.json") == p
        base["items"][0]["data"]["selection.json"] = json.dumps(select(p))
        lanes = 3
    base["items"] = base["items"][:1+lanes]
    name = f"tang-wfv9-{p['id'][:10]}-{phase}"
    labels = {"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v9",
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
        c["command"] = ["python","-u","-B","/study/worker_v9.py"]
    save(OUT/f"{phase}.json",base)
    print(name,len(p["rows"]),"training runs",lanes,"lanes")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("phase",choices=["val","test"])
    generate(a.parse_args().phase)
