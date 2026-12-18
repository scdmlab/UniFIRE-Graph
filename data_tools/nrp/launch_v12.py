"""Generate immutable validation jobs, then only test the locked graph and its two controls."""
import argparse
import hashlib
import json
from launch_v6 import OUT as V6, HERE, read, save

V8 = V6.parent / "unified_wildfire_v8"
OUT = V6.parent / "unified_wildfire_v12"
ARMS = ("node","uniform","affinity","transport","dual")


def bundle():
    base = read(V6/"a100.json")
    data = base["items"][0]["data"]
    data.pop("plan.json")
    del data["worker_v6.py"]
    v8 = read(V8/"plan.json")
    for name in ("universal_v8.py","worker_v8.py"):
        data[name] = (HERE/name).read_bytes().decode()
    assert {k:hashlib.sha256(v.encode()).hexdigest() for k,v in data.items()} == v8["files"]
    # Reuse the *frozen* V8 loop incl. sample order, seed, stopping and locks.
    worker = data.pop("worker_v8.py")
    for before,after in [("from universal_v8 import Universal","from universal_v12 import Universal"),
                         ('"study-v8"','"study-v12"'),("len(selected) == 6","len(selected) == 9")]:
        assert worker.count(before)==1
        worker = worker.replace(before,after)
    data["worker_v12.py"] = worker
    data["universal_v12.py"] = (HERE/"universal_v12.py").read_bytes().decode()
    for n,src in data.items():
        if n.endswith(".py"):
            compile(src,n,"exec")
    p = {k:v8[k] for k in ("original","days","seeds","schedule","lr","validate_every","epochs")}
    assert p["seeds"]==[42,43,45] and p["epochs"]==40
    p.update(reference=v8["id"],arms=list(ARMS),
             rows=[dict(seed=s,kind=k,run_id=f"{s}_{k}",base="bce_dice",physics="arrival",aug="d4")
                   for s in p["seeds"] for k in ARMS],
             files={n:hashlib.sha256(v.encode()).hexdigest() for n,v in data.items()},
             train="From scratch. Add two patch streams to V8 Message, aligned with the shared and future paths. "
                   "Node and uniform keep all learned projections, changing only the new edge rule. "
                   "Affinity normalizes incoming, transport outgoing, dual uses incoming history and outgoing activity.",
             target="Use the original V8 75% all-length mean + 25% ten-day composite for each checkpoint. "
                    "Three-seed validation mean composite must beat V8 Message, V11 Local, node and uniform. "
                    "Beat V8 at 10 days and >=4/6 lengths, positive FFPM >= V8 minus 0.10 percentage points. "
                    "Among qualifying affinity, transport, dual choose highest 75/25 score, ties in listed order. "
                    "Use the same architecture at every length. Only test this winner and both controls.")
    p["id"]=p["plan_id"]=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists():
        assert read(OUT/"plan.json")==p
    data["plan.json"] = json.dumps(p)
    return p,base


def select(p):
    from report_v12 import choose
    winner=choose()
    if winner not in ARMS[2:]:
        raise ValueError("No qualifying graph. Test remains closed.")
    hashes = {}
    for row in p["rows"]:
        if row["kind"] not in (*ARMS[:2],winner):
            continue
        rid = row["run_id"]
        sha, = {read(OUT/"val"/f"{rid}_{d:02d}.json")["checkpoint_sha256"] for d in p["days"]}
        hashes[rid]=sha
    assert len(hashes)==9
    decision = dict(id=p["id"],kind=winner,run_ids=list(hashes),checkpoints=hashes)
    if (OUT/"selection.json").exists():
        assert read(OUT/"selection.json")==decision
    save(OUT/"selection.json",decision)
    return decision


def generate(phase):
    p,base=bundle()
    cm,*jobs=base["items"]
    if phase=="val":
        save(OUT/"plan.json",p)
        lanes=8
    else:
        assert read(OUT/"plan.json")==p
        cm["data"]["selection.json"]=json.dumps(select(p))
        lanes=3
    name=f"tang-wfv12-{p['id'][:10]}-{phase}"
    labels={"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v12",
            "study":p["id"],"phase":phase}
    cm["metadata"]=dict(name=name,namespace="scdmlab",labels=labels)
    assert cm["immutable"] and len(jobs)==8
    for i,j in enumerate(jobs[:lanes]):
        label=dict(labels,lane=str(i),pool="a100")
        j["metadata"]=dict(namespace="scdmlab",name=f"{name}-{i}",labels=label)
        t=j["spec"]["template"]
        t["metadata"]["labels"]=label
        spec=t["spec"]
        spec["volumes"][1]["configMap"]["name"]=name
        affinity=spec["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
        for term in affinity["nodeSelectorTerms"]:
            term["matchExpressions"].append(dict(key="kubernetes.io/hostname",operator="NotIn",
                                                 values=["ren-gp-argo-01.madren.org"]))
        assert spec["volumes"][0]["persistentVolumeClaim"]["claimName"]=="tang-unified-wildfire-v1"
        c,=spec["containers"]
        assert all(r["nvidia.com/a100"]=="1" for r in c["resources"].values())
        assert next(e["value"] for e in c["env"] if e["name"]=="LANE")==str(i)
        c["env"].append(dict(name="PHASE",value=phase))
        c["command"]=["python","-u","-B","/study/worker_v12.py"]
    base["items"]=[cm]+jobs[:lanes]
    save(OUT/f"{phase}.json",base)
    print(name,lanes,"lanes",p["id"])


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("phase",choices=["val","test"])
    generate(a.parse_args().phase)
