"""Frozen V8 graph residuals. Separate validation and locked test phases."""
import argparse
import hashlib
import json
from launch_v6 import OUT as V6, HERE, read, save
from launch_v9 import configure as v9_initialization

OUT = V6.parent / "unified_wildfire_v14"
ARMS = ("node","uniform","transport")


def bundle():
    # Reuse V9's verified V8 checkpoints, data protocol and exact training loop.
    prev,base = v9_initialization()
    data = base["items"][0]["data"]
    for n in ("plan.json","universal_v9.py","score_v9.py"):
        del data[n]
    worker=data.pop("worker_v9.py")
    for before,after in [('from universal_v9 import Universal, focus_loss','from universal_v14 import Universal'),
                         ('from score_v9 import metric as validation_score',''),
                         ('"study-v9"','"study-v14"'),('len(selected) == 6','len(selected) == 9'),
                         ('metric = validation_score(list(val.values()))','metric = .75 * sum(scores.values()) / len(scores) + .25 * scores[10]')]:
        assert worker.count(before)==1
        worker=worker.replace(before,after)
    worker=worker[:worker.index("    old, new =")] + '    opt = torch.optim.AdamW(model.residual.parameters(), lr=plan["lr"], weight_decay=.01)\n' + worker[worker.index("    schedule = torch.optim.lr_scheduler"):]
    worker=worker[:worker.index('            if row["kind"] == "focus"')] + worker[worker.index("            loss.backward()"):]
    data["worker_v14.py"]=worker
    data["universal_v14.py"]=(HERE/"universal_v14.py").read_bytes().decode()
    ref=read(V6.parent/"unified_wildfire_v12"/"val.json")["items"][0]["data"]["universal_v12.py"]
    assert ref==(HERE/"universal_v12.py").read_bytes().decode()
    data["universal_v12.py"]=ref
    for n,src in data.items():
        if n.endswith(".py"):
            compile(src,n,"exec")
    p={k:prev[k] for k in ("original","days","seeds","schedule","reference","initial","validate_every")}
    assert p["seeds"]==[42,43,45]
    p.update(epochs=12, lr=.0015, arms=list(ARMS),
             rows=[dict(seed=s,kind=k,run_id=f"{s}_{k}",base="bce_dice",physics="arrival",aug="d4")
                   for s in p["seeds"] for k in ARMS],
             files={n:hashlib.sha256(v.encode()).hexdigest() for n,v in data.items()},
             train="V8 Message weights are frozen. Train only a duration-gated BA logit correction "
                   "with V12 sender-normalized patch routing vs matched self and uniform controls. "
                   "Gain factor (T-1)/(T+2). AF, D1-D5 and all T=1 scores must be preserved.",
             target="Same validation criterion as V12. Transport mean must beat V8, V11, node and uniform, "
                    "win at 10 days and at least four durations vs V8. Preserve positive FFPM exactly. "
                    "Checkpoint score 75% six-length mean plus 25% ten-day composite. Single winner only.")
    p["id"]=p["plan_id"]=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists():
        assert read(OUT/"plan.json")==p
    data["plan.json"] = json.dumps(p)
    return p,base


def select(p):
    from report_v14 import choose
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
        lanes=3
    else:
        assert read(OUT/"plan.json")==p
        cm["data"]["selection.json"]=json.dumps(select(p))
        lanes=3
    name=f"tang-wfv14-{p['id'][:10]}-{phase}"
    labels={"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v14",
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
        c["command"]=["python","-u","-B","/study/worker_v14.py"]
    base["items"]=[cm]+jobs[:lanes]
    save(OUT/f"{phase}.json",base)
    print(name,lanes,"lanes",p["id"])


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("phase",choices=["val","test"])
    generate(a.parse_args().phase)
