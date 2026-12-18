"""Matched V6 training protocol. All nine new controls are reported, with no test-driven selection."""
import hashlib,json
from launch_v6 import HERE,OUT as V6,read,save
OUT=V6.parent/"unified_wildfire_v6_review"
ARMS=("swinunetr","noarrival","convlstm","conv","pool","front","unet","af","ba")


def make():
    obj=read(V6/"a100.json")
    cm,*jobs=obj["items"]
    data=cm["data"]
    prev=json.loads(data.pop("plan.json"))
    assert prev==read(V6/"plan.json") and len(jobs)==8
    for n,h in prev["files"].items():
        assert hashlib.sha256(data[n].encode()).hexdigest()==h
    del data["worker_v6.py"]
    for name in ("baselines_review.py","controls_review.py","worker_review.py"):
        data[name]=(HERE/name).read_bytes().decode()
        compile(data[name],name,"exec")
    plan={k:prev[k] for k in ("original","days","schedule","epochs","seeds","lr","validate_every")}
    plan.update(reference=prev["id"], files={n:hashlib.sha256(v.encode()).hexdigest() for n,v in data.items()},
        rows=[dict(seed=s,kind=k,run_id=f"{s}_{k}",base="bce_dice",aug="d4",
                   physics="none" if k in ("noarrival","af","ba","front") else "arrival")
              for k in ARMS for s in plan["seeds"]],
        target="All 27 runs frozen before training. Report every run. Compare original V6 Space to noarrival, "
               "Pool, Conv, and three new variable-history baselines. Compare noarrival against three "
               "single-task models, each trained from scratch and selected using its own objective. "
               "No extra AF or BA labels for the independent FFPM task. Single-task records contain "
               "unused placeholders in other channels. Only use their supervised slices.",
        selection="Best validation checkpoint per seed based on .75 mean plus .25 ten-day for composite or single task.",
        requirements={"monai":"1.5.1","einops":"0.8.1"})
    plan["id"]=plan["plan_id"]=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists():
        assert read(OUT/"plan.json")==plan
    save(OUT/"plan.json",plan)
    data["plan.json"]=json.dumps(plan)
    name="tang-wf6r-"+plan["id"][:10]
    labels={"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v6-review",
            "study":plan["id"],"phase":"review"}
    cm["metadata"]=dict(name=name,labels=labels,namespace="scdmlab")
    assert cm["immutable"]
    for i,j in enumerate(jobs):
        meta=dict(labels,lane=str(i),pool="a100")
        j["metadata"]=dict(name=f"{name}-{i}",labels=meta,namespace="scdmlab")
        t=j["spec"]["template"]
        t["metadata"]["labels"]=meta
        spec=t["spec"]
        spec["volumes"][1]["configMap"]["name"]=name
        assert spec["volumes"][0]["persistentVolumeClaim"]["claimName"]=="tang-unified-wildfire-v1"
        c,=spec["containers"]
        assert all(r["nvidia.com/a100"]=="1" for r in c["resources"].values())
        assert next(e["value"] for e in c["env"] if e["name"]=="LANE")==str(i)
        c["command"]=["python","-u","-B","/study/worker_review.py"]
        for term in spec["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]:
            term["matchExpressions"].append(dict(key="kubernetes.io/hostname",operator="NotIn",
                                                values=["ren-gp-argo-01.madren.org"]))
    save(OUT/"a100.json",obj)
    print(name,len(plan["rows"]),len(jobs))


if __name__=="__main__":
    make()

