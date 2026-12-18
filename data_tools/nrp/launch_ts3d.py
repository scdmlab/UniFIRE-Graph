"""Freeze the paired TS-SatFire backbone experiment and build eight single-GPU jobs."""
from launch_review import OUT as REVIEW, V6, HERE,read,save
import json,hashlib

OUT=V6.parent/"unified_wildfire_ts3d"
ARMS=("swin3d","attunet3d","unetr3d","unet3d")
def make():
    obj=read(REVIEW/"a100.json")
    cm,*jobs=obj["items"]
    data=cm["data"]
    prev=json.loads(data.pop("plan.json"))
    assert prev==read(REVIEW/"plan.json") and len(jobs)==8
    for n,h in prev["files"].items():
        assert hashlib.sha256(data[n].encode()).hexdigest()==h
    for n in ("baselines_review.py","controls_review.py","worker_review.py"):
        del data[n]
    for n in ("baselines_ts3d.py","worker_ts3d.py"):
        data[n]=(HERE/n).read_bytes().decode()
        compile(data[n],n,"exec")
    plan={k:prev[k] for k in ("original","days","schedule","epochs","seeds","lr","validate_every","requirements")}
    order=[(s,k) for s in plan["seeds"] for k in ARMS[:2]]+[(s,k) for k in ARMS[2:] for s in plan["seeds"]]
    plan.update(reference=prev["reference"],matched=prev["id"],microbatch=4,
        files={n:hashlib.sha256(v.encode()).hexdigest() for n,v in data.items()},
        rows=[dict(seed=s,kind=k,run_id=f"{s}_{k}",base="bce_dice",aug="d4",physics="arrival") for s,k in order],
        target="All four 3D backbones under our no-weather mixed-history V6 protocol. No per-task tuning or cherry-picking.",
        source="https://github.com/zhaoyutim/TS-SatFire/tree/da7573219967edfe17e317310b66fd8a913f4a2e",
        adaptation="8 observed bands plus 3 static, latest AF/BA and temporal mean of each future logit. "
                   "Use spatial-only strides, variable-length UNETR position suffix and Swin v1 with 3 heads per stage. "
                   "Use full batch 4 unless memory constrained. Microbatch replay retains full-batch loss, not BN statistics.",
        selection="One checkpoint per seed by 75% six-length mean validation composite plus 25% 10-day validation composite")
    plan["id"]=plan["plan_id"]=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists():
        assert read(OUT/"plan.json")==plan
    data["plan.json"]=json.dumps(plan)
    name="tang-ts3d-"+plan["id"][:10]
    labels={"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-ts3d",
            "study":plan["id"],"phase":"paired"}
    cm["metadata"]=dict(name=name,labels=labels,namespace="scdmlab")
    assert cm["immutable"]
    for i,j in enumerate(jobs):
        meta=dict(labels,lane=str(i),pool="a100")
        j["metadata"]=dict(name=f"{name}-{i}",labels=meta,namespace="scdmlab")
        j["spec"]["activeDeadlineSeconds"]=43200
        t=j["spec"]["template"]
        t["metadata"]["labels"]=meta
        spec=t["spec"]
        spec["volumes"][1]["configMap"]["name"]=name
        assert spec["volumes"][0]["persistentVolumeClaim"]["claimName"]=="tang-unified-wildfire-v1"
        c,=spec["containers"]
        assert all(r["nvidia.com/a100"]=="1" for r in c["resources"].values())
        assert next(e["value"] for e in c["env"] if e["name"]=="LANE")==str(i)
        c["command"]=["python","-u","-B","/study/worker_ts3d.py"]
        for r in c["resources"].values():
            r["memory"]="12Gi"
    save(OUT/"plan.json",plan)
    save(OUT/"a100.json",obj)
    print(name,len(plan["rows"]),len(jobs))

if __name__=="__main__":
    make()

