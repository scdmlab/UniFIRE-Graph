"""A separate immutable Swin-3D comparison sharing the main study's eight slots."""
from copy import deepcopy
from datetime import datetime,timezone
import argparse
import json
from pathlib import Path
import subprocess
from five_launch import K,NS,LABEL,BASE,SELECT,get,check as original
from five_common import read,write,digest,identity,DAYS,SEEDS,OUT as MAIN
from swin_pair_units import units,KINDS

HERE=Path(__file__).resolve().parent
OUT=MAIN/"swin_pair"
PVC="tang-wf-swinpair-20261215"
REGISTER=OUT/"registered.json"
PARENT="7b3bc38c6c45fdaf"


def prepare():
    if (OUT/"plan.json").exists():
        raise ValueError("Already sealed")
    base,vol,cm,jobs=original()
    assert base["id"]==PARENT
    data=cm["data"]
    data.pop("plan.json")
    for n in ("swin_pair_model","swin_pair_worker","swin_pair_units"):
        src=(HERE/(n+".py")).read_text(encoding="utf8")
        compile(src,n,"exec")
        data[n+".py"]=src
    axes=("seeds","days","original","schedule","edges","components","folds","dev","truth","requirements")
    p={k:deepcopy(base[k]) for k in axes}
    p.update(study="swin_pair",version="swin-pair-1",parent_id=PARENT,models=[],
        primary="Nonempty equal-task macro IoU: Swin Unified minus Swin Separate, five spatial folds.",
        selection="All 5 seeds, fixed epoch 40. No arrival in any arm. All six lengths from one model.",
        secondary="Per-task and per-lead scores, empty target alarms. Seven development fires diagnostic only.",
        reason="Top external backbone by historical 6-length composite. Additional exploratory comparison.",
        files={k:digest(s) for k,s in data.items()})
    for k in KINDS:
        m=deepcopy(next(m for m in base["models"] if m["key"]=="v6_review."+k))
        assert m["base"]=="bce_dice" and m["physics"]=="none" and m["aug"]=="d4" and m["epochs"]==40
        m.update(key="swin_pair."+k,backbone="ts3d.swin3d",objective_recipe="6_review",version="swin_pair")
        p["models"].append(m)
    p["id"]=p["plan_id"]=identity(p)
    data["plan.json"]=json.dumps(p,sort_keys=True,separators=(",",":"))
    name=PVC+"-"+p["id"][:10]
    lab=dict(LABEL,study=p["id"],comparison="swin-pair")
    cm["metadata"]=dict(name=name,namespace=NS,labels=lab)
    vol["metadata"]=dict(name=PVC,namespace=NS,labels=lab)
    vol["spec"]["resources"]["requests"]["storage"]="24Gi"
    for i,j in enumerate(jobs):
        tags=dict(lab,lane=str(i),pool="a100")
        j["metadata"]=dict(name=name+"-"+str(i),namespace=NS,labels=tags)
        t=j["spec"]["template"]
        t["metadata"]["labels"]=tags
        spec=t["spec"]
        c,=spec["containers"]
        c["command"]=["python","-u","-B","/study/swin_pair_worker.py"]
        spec["volumes"][1]["configMap"]["name"]=name
        spec["volumes"][2]["persistentVolumeClaim"]["claimName"]=PVC
    validate(p,vol,cm,jobs)
    write(OUT/"bundle.json",dict(apiVersion="v1",kind="List",items=[vol,cm,*jobs]),True)
    write(OUT/"plan.json",p,True)
    print(p["id"],len(list(units(p))),"fits / 720 count records")


def validate(p,vol,cm,jobs):
    assert __debug__ and p["id"]==p["plan_id"]==identity(p) and p["parent_id"]==PARENT
    base=read(MAIN/"plan.json")
    assert base["id"]==PARENT==identity(base)
    assert all(p[k]==base[k] for k in ("seeds","days","original","schedule","edges","components","folds","dev","truth","requirements"))
    assert p["seeds"]==SEEDS and p["days"]==DAYS and len({u["run_id"] for u in units(p)})==120
    assert json.loads(cm["data"]["plan.json"])==p and cm["immutable"]
    assert {k:digest(t) for k,t in cm["data"].items() if k!="plan.json"}==p["files"]
    assert base["files"].items()<=p["files"].items()
    assert vol["metadata"]["name"]==PVC and vol["spec"]["resources"]["requests"]["storage"]=="24Gi"
    assert len(jobs)==8
    for x in [vol,cm,*jobs]:
        assert x["metadata"]["namespace"]==NS and dict(LABEL,study=p["id"],comparison="swin-pair").items()<=x["metadata"]["labels"].items()
    for i,j in enumerate(jobs):
        t=j["spec"]["template"]
        assert t["metadata"]["labels"]==j["metadata"]["labels"] and t["metadata"]["labels"]["lane"]==str(i)
        c,=t["spec"]["containers"]
        assert c["command"]==["python","-u","-B","/study/swin_pair_worker.py"]
        assert all(x["nvidia.com/a100"]=="1" for x in c["resources"].values())
        a,b,r=t["spec"]["volumes"]
        assert a["persistentVolumeClaim"]==dict(claimName=BASE,readOnly=True)
        assert b["configMap"]["name"]==cm["metadata"]["name"] and r["persistentVolumeClaim"]["claimName"]==PVC
        assert j["metadata"]["name"]==cm["metadata"]["name"]+"-"+str(i)


def check():
    p=read(OUT/"plan.json")
    vol,cm,*jobs=read(OUT/"bundle.json")["items"]
    validate(p,vol,cm,jobs)
    return p,vol,cm,jobs


def create(obj,dry):
    args=K+["create","-f","-"]+(["--dry-run=server"] if dry else [])
    subprocess.run(args,input=json.dumps(obj),encoding="utf8",check=True,timeout=70)


def register():
    p,v,cm,jobs=check()
    assert read(MAIN/"submitted.json")["id"]==PARENT
    create(jobs[0],True)
    for obj in (v,cm):
        found=get(obj["kind"].lower(),obj["metadata"]["name"],"--ignore-not-found")
        if found:
            assert obj["metadata"]["labels"].items()<=found["metadata"]["labels"].items()
            if obj is cm:
                assert found["immutable"] and found["data"]==cm["data"]
            else:
                assert found["spec"]["storageClassName"]==v["spec"]["storageClassName"]
                assert found["spec"]["resources"]["requests"]["storage"]=="24Gi"
        else:
            create(obj,True)
            create(obj,False)
    if not REGISTER.exists():
        write(REGISTER,dict(id=p["id"],main=PARENT,utc=datetime.now(timezone.utc).isoformat()),True)
    print("Registered",p["id"],"for shared A100 slots")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("prepare","check","register"))
    mode=cli.parse_args().mode
    if mode=="prepare":
        prepare()
    elif mode=="check":
        print(check()[0]["id"],"OK")
    else:
        register()
