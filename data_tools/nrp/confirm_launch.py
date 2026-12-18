"""Seal and submit exactly one new, isolated eight-lane A100 study."""
from datetime import datetime,timezone
from copy import deepcopy
import json
import sys
from confirm_stage import (O,OLD,OUT,HERE,SHORT,LABEL,SELECT,PVC,PREREG,guard,get,create,sha)
from five_common import read,write,identity,digest,DAYS,SEEDS

A=["v35."+k for k in "center point uniform self_point noarrival af ba front".split()]
B=["v6.space","v35.center"]
C=["v35.center","v35.point","v35.uniform","v6.space","v8.point","v8.message","v33.uniform"]+[
    "v35."+k for k in "terrain thermal self_point self_message noarrival stop_ba af ba front".split()]
E=["v35.learned0","v35.learned_prior","v35.valid"]

def prepare():
    from five_models import recipe
    guard()
    stage=read(OUT/"staged.json")
    assert stage["pvc"]==PVC and stage["protocol"]==sha(SHORT/"protocol.json")
    short=read(SHORT/"protocol.json")
    old=read(OLD/"plan.json")
    assert old["id"]==identity(old)=="7b3bc38c6c45fdaf"
    assert old["days"]==DAYS and old["seeds"]==SEEDS
    items=read(OLD/"bundle.json")["items"]
    data=items[1]["data"]
    assert json.loads(data.pop("plan.json"))==old and {n:digest(s) for n,s in data.items()}==old["files"]
    ref=read(SHORT.parent/"plan.json")
    assert ref["id"]==identity(ref) and ref["seeds"]==[42,43,45]
    assert all(ref[k]==old[k] for k in ("original","days","schedule"))
    for name in ("worker_review","five_models","universal_v35","confirm_worker","confirm_explore"):
        data[name+".py"]=(HERE/(name+".py")).read_text(encoding="utf8")
    assert all(digest(data[f])==h for f,h in ref["files"].items())
    for n,s in data.items():
        if n.endswith(".py"): compile(s,n,"exec")
    p={k:old[k] for k in ("original","days","schedule","seeds","edges","components","folds","dev","truth")}
    p.update({k:ref[k] for k in ("lr","validate_every","epochs","selection")})
    p.update(prereg=PREREG,previous=old["id"],review=ref["id"],short_protocol=stage["protocol"],
             short_files=stage["files"],exclude_a=short["exclude_a"],exclude_b=short["exclude_b"],
             selection_C="fixed 40",threshold=.5,seeds_A=ref["seeds"],files={k:digest(v) for k,v in data.items()},
             order={"AB":[A,B],"C":C,"E":E},rows=[],gpu="A100",exploration="Only after AB and C. No promotion.")
    def entry(phase,m,f,s):
        v,k=m.split(".")
        v=int(v[1:])
        rid=f"{phase}_{f}_{s}_{m}"
        row=dict(run_id=rid,phase=phase,version=v,kind=k,model=m,fold=f,seed=s,parent=None,
                 **recipe(v,"center" if phase=="E" else k))
        assert row["epochs"]==40 and row["lr"]==p["lr"]
        p["rows"].append(row)
    for phase,models,folds,seeds in (("A",A,[-2],ref["seeds"]),("B",B,[-2],SEEDS),("C",C,[0,1,2,3,4,-1],SEEDS)):
        for m in models:
            for f in folds:
                for s in seeds: entry(phase,m,f,s)
    assert len(p["rows"])==514
    for row in list(p["rows"]):
        if row["phase"] in ("B","C") and row["model"]=="v35.center" and row["fold"]!=-1:
            p["rows"].append(dict(row,phase="diag",source=row["run_id"],run_id="diag_"+row["run_id"]))
    for m in E:
        for f in range(5):
            for s in SEEDS: entry("E",m,f,s)
    assert len({r["run_id"] for r in p["rows"]})==len(p["rows"])==619
    p["id"]=p["plan_id"]=identity(p)
    data["plan.json"]=json.dumps(p,separators=(",",":"),sort_keys=True)
    assert sum(len(t.encode()) for t in data.values())<980000
    name=PVC+"-"+p["id"][:10]
    tags=dict(LABEL,study=p["id"])
    cm=dict(apiVersion="v1",kind="ConfigMap",immutable=True,metadata=dict(name=name,namespace="scdmlab",labels=tags),data=data)
    jobs=[]
    for lane,job in enumerate(deepcopy(items[2:])):
        labels=dict(tags,lane=str(lane),pool="a100")
        job["metadata"].update(name=name+"-"+str(lane),labels=labels)
        pod=job["spec"]["template"]
        pod["metadata"]["labels"]=labels
        pod=pod["spec"]
        a,b,r=pod["volumes"]
        assert a["persistentVolumeClaim"]==dict(claimName="tang-unified-wildfire-v1",readOnly=True)
        b["configMap"]["name"]=name
        r["persistentVolumeClaim"]["claimName"]=PVC
        c,=pod["containers"]
        c["command"]=["python","-u","-B","/study/confirm_worker.py"]
        assert all(x["nvidia.com/a100"]=="1" for x in c["resources"].values())
        assert all(v.get("readOnly") for v in c["volumeMounts"] if v["name"]!="results")
        jobs.append(job)
    assert len(jobs)==8
    write(OUT/"bundle.json",dict(apiVersion="v1",kind="List",items=[cm,*jobs]),True)
    write(OUT/"plan.json",p,True)
    print(name,"AB 34 C 480 stage3 75 fits + 30 diagnostics",flush=True)

def submit():
    guard()
    p=read(OUT/"plan.json")
    doc=read(OUT/"bundle.json")
    cm,*jobs=doc["items"]
    assert identity(p)==p["id"]==p["plan_id"] and p["prereg"]==PREREG
    assert cm["immutable"] and json.loads(cm["data"]["plan.json"])==p
    assert {n:digest(t) for n,t in cm["data"].items() if n!="plan.json"}==p["files"]
    assert len(jobs)==8 and not (OUT/"submitted.json").exists()
    assert not get("jobs","-l",SELECT+",study="+p["id"])["items"]
    pods=get("pods","-l","scdmlab/member=tang","--field-selector=status.phase!=Succeeded,status.phase!=Failed")["items"]
    busy=sum(int(v) for pod in pods for c in pod["spec"]["containers"] for k,v in c["resources"].get("limits",{}).items() if k.startswith("nvidia.com/"))
    quota=get("resourcequota","a100-limit")["status"]
    q="requests.nvidia.com/a100"
    if busy or int(quota["hard"][q])-int(quota["used"].get(q,0))<8:
        raise RuntimeError("Wait for quota")
    create(doc,True)
    create(doc)
    write(OUT/"submitted.json",dict(id=p["id"],utc=datetime.now(timezone.utc).isoformat(),jobs=[j["metadata"]["name"] for j in jobs]),True)

if __name__=="__main__":
    {"prepare":prepare,"submit":submit}[sys.argv[1]]()
