"""Package and run the paired final-epoch wildfire study under the member's NRP quota."""
import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess

from five_common import OUT, NAME, DAYS, SEEDS, identity, read, write, versions, key, digest, units, targets

HERE=Path(__file__).resolve().parent
NS="scdmlab"
K=["kubectl","--context","nautilus","-n",NS,"--request-timeout=45s"]
LABEL={"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-unified-wildfire","study-series":NAME}
SELECT="scdmlab/member=tang,study-series="+NAME
PVC="tang-"+NAME
BASE="tang-unified-wildfire-v1"


def historical(v):
    return OUT.parent/("unified_wildfire_ts3d" if v=="ts3d" else f"unified_wildfire_v{v}")


def prepare():
    from group_folds_overnight import local_inputs,design
    from audit_overnight_labels import audit_event
    from five_models import ARMS,recipe,parent,CALIBRATION
    assert __debug__
    cache=OUT/"plan.json"
    if cache.is_file():
        raise ValueError("Plan already sealed. Use check, submit, or collect.")
    pool,dev,edges=local_inputs()
    comps,folds=design(pool,dev,edges)
    ref=read(historical(25)/"plan.json")
    assert comps==ref["components"] and folds==ref["folds"]
    truth={}
    whole,win=defaultdict(list),defaultdict(list)
    for e,a in {**pool,**dev}.items():
        check=audit_event(e,a,whole,win)
        assert not check["missed"]
        truth[e]=[check[k].tolist() for k in ("supports","valid")]
    data={}
    history={}
    models=[]
    def entry(v,k):
        src=parent(v,k)
        x=recipe(v,k)
        if v in CALIBRATION:
            x["epochs"]=16
        return dict(key=key(v,k),version=v,kind=k,parent=key(*src) if src else None,
                    calibration=v in CALIBRATION,**x)
    for v in versions():
        d=historical(v)
        src=read(d/("a100.json" if v in (5,6,"6_review","ts3d") else "val.json"))["items"][0]["data"]
        plan=read(d/"plan.json")
        assert json.loads(src.pop("plan.json"))==plan and identity(plan)==plan["id"]
        assert plan["original"]==ref["original"] and plan["days"]==DAYS
        assert {k:digest(s) for k,s in src.items()}==plan["files"]
        for fn,s in src.items():
            if not fn.startswith("worker_") or fn=="worker_ts3d.py":
                assert data.setdefault(fn,s)==s
        history[str(v)]=plan["id"]
        assert set(ARMS[v])==set(plan.get("modes",[]) or [r["kind"] for r in plan["rows"]])
        for k in ARMS[v]:
            a=entry(v,k)
            if not a["calibration"]:
                assert a["epochs"]==plan["epochs"]
                for row in plan["rows"]:
                    if row["kind"]==k:
                        assert all(row[n]==a[n] for n in ("base","physics","aug")), (v,k,row,a)
            models.append(a)
    assert set(ARMS)==set(versions())|{2} and len(models)==119
    for fn in ("five_common","five_worker","five_models","folds_overnight","group_folds_overnight"):
        data[fn+".py"]=(HERE/(fn+".py")).read_text(encoding="utf8")
    for filename,contents in data.items():
        if filename.endswith(".py"):
            compile(contents,filename,"exec")
    pre=entry(2,"v2_plain")
    active=[m["key"] for m in models if not m["calibration"]]+[pre["key"]]
    # All predeclared comparisons run, regardless of interim performance.
    early=["v6.space","v6.self","v6.plain","v8.message","v8.point","v6_review.noarrival",
           "v6_review.af","v6_review.ba","v6_review.front","v9.focus","v23.fire","v23.node",
           "v33.uniform","v30.source","v30.uniform","v6_review.unet","v6_review.convlstm",
           "v6_review.pool","v6_review.conv","v6_review.swinunetr"]
    late=[pre["key"]]+[m for m in active if m not in early+[pre["key"]]]
    blocks=[]
    for segment in (early[:5],early[5:15],early[15:],late):
        blocks.append(dict(models=segment,folds=[0,1,2,3,4]))
        blocks.append(dict(models=segment,folds=[-1]))
    p=dict(version="fixed-five-1",seeds=SEEDS,days=DAYS,blocks=blocks,order=early+late,models=models,
           pretrain=pre,dev=sorted(dev),original=ref["original"],history=history,
           schedule=[10,10,8,5,3,2,1],edges=edges,components=comps,folds=folds,truth=truth,
           selection="No selection. Fixed final epoch for all five seeds and six lengths.",
           primary="BA event-macro IoU on positive truth events. V6 Space minus V6 Self. Five paired spatial folds.",
           secondary="All other contrasts descriptive. No-growth alarms separate. Original seven are diagnostics only.",
           requirements={"monai":"1.5.1","einops":"0.8.1"},files={n:digest(s) for n,s in data.items()})
    p["id"]=p["plan_id"]=identity(p)
    work=list(units(p))
    assert len(work)==3210 and sum(len(targets(p,u)) for u in work)==119*30
    data["plan.json"]=json.dumps(p,sort_keys=True,separators=(",",":"))
    assert sum(len(s.encode()) for s in data.values())<975000
    name=PVC+"-"+p["id"][:10]
    lab=dict(LABEL,study=p["id"])
    vol=dict(apiVersion="v1",kind="PersistentVolumeClaim",metadata=dict(name=PVC,namespace=NS,labels=LABEL),
             spec=dict(storageClassName="rook-cephfs-central",accessModes=["ReadWriteMany"],
                       resources=dict(requests=dict(storage="64Gi"))))
    cm=dict(apiVersion="v1",kind="ConfigMap",immutable=True,metadata=dict(name=name,namespace=NS,labels=lab),data=data)
    # Carry forward the lab's A100 image, memory, affinity, mount and namespace.
    original=read(historical("ts3d")/"a100.json")["items"][1:]
    assert len(original)==8
    jobs=[]
    for lane,template in enumerate(original):
        j=deepcopy(template)
        tags=dict(lab,lane=str(lane),pool="a100")
        j["metadata"]=dict(name=f"{name}-{lane}",namespace=NS,labels=tags)
        spec=j["spec"]
        spec.update(activeDeadlineSeconds=86400,ttlSecondsAfterFinished=43200,backoffLimit=2)
        t=spec["template"]
        t["metadata"]["labels"]=tags
        pod=t["spec"]
        c,=pod["containers"]
        assert all(r["nvidia.com/a100"]=="1" for r in c["resources"].values())
        assert pod["volumes"][0]["persistentVolumeClaim"]["claimName"]==BASE
        pod["volumes"][0]["persistentVolumeClaim"]["readOnly"]=True
        pod["volumes"][1]["configMap"]["name"]=name
        pod["volumes"].append(dict(name="results",persistentVolumeClaim=dict(claimName=PVC)))
        for mount in c["volumeMounts"]:
            mount["readOnly"]=True
        c["volumeMounts"].append(dict(name="results",mountPath="/results"))
        c["command"]=["python","-u","-B","/study/five_worker.py"]
        env={e["name"]:e for e in c["env"]}
        assert env["LANE"]["value"]==str(lane)
        if "PHASE" in env:
            env["PHASE"]["value"]="val"
        else:
            c["env"].append(dict(name="PHASE",value="val"))
        if "PYTHONHASHSEED" not in env:
            c["env"].append(dict(name="PYTHONHASHSEED",value="0"))
        jobs.append(j)
    write(OUT/"bundle.json",dict(apiVersion="v1",kind="List",items=[vol,cm,*jobs]),True)
    write(cache,p,True)
    print(name,len(models),"configs",len(work),"fits",sum(len(s.encode()) for s in data.values()),"bytes")


def check():
    p=read(OUT/"plan.json")
    assert p["id"]==identity(p)==p["plan_id"] and p["seeds"]==SEEDS and p["days"]==DAYS
    assert len(list(units(p)))==3210
    vol,cm,*jobs=read(OUT/"bundle.json")["items"]
    assert json.loads(cm["data"]["plan.json"])==p and cm["immutable"]
    assert {k:digest(s) for k,s in cm["data"].items() if k!="plan.json"}==p["files"]
    assert vol["metadata"]["name"]==PVC and len(jobs)==8
    for j in [vol,cm,*jobs]:
        assert j["metadata"]["namespace"]==NS and LABEL.items()<=j["metadata"]["labels"].items()
    for j in jobs:
        assert j["metadata"]["labels"]["study"]==p["id"]
        spec=j["spec"]["template"]["spec"]
        c,=spec["containers"]
        assert c["command"]==["python","-u","-B","/study/five_worker.py"]
        assert c["resources"]["limits"]["nvidia.com/a100"]=="1"
        a,b,r=spec["volumes"]
        assert a["persistentVolumeClaim"]==dict(claimName=BASE,readOnly=True)
        assert r["persistentVolumeClaim"]["claimName"]==PVC
        assert b["configMap"]["name"]==cm["metadata"]["name"]
    return p,vol,cm,jobs


def get(*parts):
    raw=subprocess.check_output(K+["get",*parts,"-o","json"],encoding="utf8",timeout=60)
    if not raw.strip() and "--ignore-not-found" in parts:
        return None
    return json.loads(raw)


def submit():
    p,vol,cm,jobs=check()
    current=get("jobs","-l",SELECT)["items"]
    if current or (OUT/"submitted.json").exists():
        raise RuntimeError("Existing five-seed jobs. Collect instead.")
    pods=get("pods","-l","scdmlab/member=tang","--field-selector=status.phase!=Succeeded,status.phase!=Failed")["items"]
    busy=sum(int(v) for pod in pods for c in pod["spec"]["containers"]
             for k,v in c["resources"].get("limits",{}).items() if k.startswith("nvidia.com/"))
    quota=get("resourcequota","a100-limit")["status"]
    q="requests.nvidia.com/a100"
    slots=min(8-busy,int(quota["hard"][q])-int(quota["used"].get(q,0)))
    if slots<=0:
        raise RuntimeError("No A100 slots available")
    items=[]
    for obj in [vol,cm]:
        found=get(obj["kind"].lower(),obj["metadata"]["name"],"--ignore-not-found")
        if found:
            assert LABEL.items()<=found["metadata"]["labels"].items()
            if obj is cm:
                assert found["data"]==cm["data"]
            else:
                assert found["spec"]["storageClassName"]==vol["spec"]["storageClassName"]
        else:
            items.append(obj)
    payload=json.dumps(dict(apiVersion="v1",kind="List",items=items+jobs[:slots]))
    for dry in [True,False]:
        args=["create","-f","-"]+(["--dry-run=server"] if dry else [])
        subprocess.run(K+args,input=payload,encoding="utf8",check=True,timeout=130)
    write(OUT/"submitted.json",dict(id=p["id"],utc=datetime.now(timezone.utc).isoformat(),
          jobs=[x["metadata"]["name"] for x in jobs[:slots]]),True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("prepare","check","submit"))
    a=cli.parse_args()
    if a.mode=="prepare":
        prepare()
    elif a.mode=="submit":
        submit()
    else:
        p,*_=check()
        print(p["id"],"checked")
