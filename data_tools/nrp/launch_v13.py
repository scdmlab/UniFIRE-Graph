"""Frozen V8 graph residuals. Separate validation and locked test phases."""
import argparse
import hashlib
import json
from launch_v6 import OUT as V6, HERE, read, save
from launch_v9 import configure as v9_initialization

OUT = V6.parent / "unified_wildfire_v13"
ARMS = ("node","uniform","adaptive")


def bundle():
    # Reuse V9's verified V8 checkpoints, data protocol and exact training loop.
    prev,base = v9_initialization()
    data = base["items"][0]["data"]
    for n in ("plan.json","universal_v9.py","score_v9.py"):
        del data[n]
    worker=data.pop("worker_v9.py")
    for before,after in [('from universal_v9 import Universal, focus_loss','from universal_v13 import Universal'),
                         ('from score_v9 import metric as validation_score',''),
                         ('"study-v9"','"study-v13"'),('len(selected) == 6','len(selected) == 9'),
                         ('metric = validation_score(list(val.values()))','metric = .75 * sum(scores.values()) / len(scores) + .25 * scores[10]')]:
        assert worker.count(before)==1
        worker=worker.replace(before,after)
    worker=worker[:worker.index("    old, new =")] + '    opt = torch.optim.AdamW(model.residual.parameters(), lr=plan["lr"], weight_decay=.01)\n' + worker[worker.index("    schedule = torch.optim.lr_scheduler"):]
    worker=worker[:worker.index('            if row["kind"] == "focus"')] + worker[worker.index("            loss.backward()"):]
    data["worker_v13.py"]=worker
    data["universal_v13.py"]=(HERE/"universal_v13.py").read_bytes().decode()
    for n,src in data.items():
        if n.endswith(".py"):
            compile(src,n,"exec")
    p={k:prev[k] for k in ("original","days","seeds","schedule","reference","initial","validate_every")}
    assert p["seeds"]==[42,43,45]
    p.update(epochs=12, lr=.002, arms=list(ARMS),
             rows=[dict(seed=s,kind=k,run_id=f"{s}_{k}",base="bce_dice",physics="arrival",aug="d4")
                   for s in p["seeds"] for k in ARMS],
             files={n:hashlib.sha256(v.encode()).hexdigest() for n,v in data.items()},
             train="Freeze the complete V8 Message network. Train bounded corrections for all seven outputs. "
                   "All projections matched. Node, uniform, directed positive affinity at 3x3 and 11x11.",
             target="Select each checkpoint by 75% six-length mean + 25% 10-day validation composite. "
                    "Adaptive mean composite must beat V8 Message, node, uniform. Win >=4/6 lengths over V8. "
                    "Compared to V8, nonempty FFPM may fall <=0.01 pp, AF and ten-day composite <=0.05 pp each. "
                    "Only test all nine frozen checkpoints if adaptive qualifies. V11 as context only.")
    p["id"]=p["plan_id"]=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists():
        assert read(OUT/"plan.json")==p
    data["plan.json"] = json.dumps(p)
    return p,base


def select(p):
    from report_v13 import choose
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
    name=f"tang-wfv13-{p['id'][:10]}-{phase}"
    labels={"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v13",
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
        c["command"]=["python","-u","-B","/study/worker_v13.py"]
    base["items"]=[cm]+jobs[:lanes]
    save(OUT/f"{phase}.json",base)
    print(name,lanes,"lanes",p["id"])


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("phase",choices=["val","test"])
    generate(a.parse_args().phase)
