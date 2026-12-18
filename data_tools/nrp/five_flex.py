"""Maintain bounded one-for-one handovers between the eight existing lanes. No training changes."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time

from five_common import OUT,digest,write,read,units
from five_launch import K,NS,SELECT,LABEL,get,check,historical
from five_slots import create,idle
from swin_pair_launch import REGISTER as PAIR_REGISTER, OUT as PAIR_OUT, check as pair_check

EXTRA=OUT/"flex.json"
P,_,BASE,ORIG=check()
PID=P["id"]
assert __debug__ and PID=="7b3bc38c6c45fdaf"
TAG=SELECT+",study="+PID
NAMES=[j["metadata"]["name"] for j in ORIG]
FLEX=[n+"-flex" for n in NAMES]
ROOT=BASE["metadata"]["name"]
CARDS=["NVIDIA-A10","NVIDIA-A40","NVIDIA-RTX-A5000","NVIDIA-RTX-A6000","NVIDIA-RTX-5000-Ada-Generation",
       "NVIDIA-GeForce-RTX-3090","NVIDIA-GeForce-RTX-4090","NVIDIA-L4","NVIDIA-L40","NVIDIA-L40S"]
CONTROL=ROOT+"-handover"
VERSIONS={12,24,27,30,32,33}
CAP=4
PAIR_ID="d353c3d8833d329e"
PAIR_JOBS=[]
if PAIR_REGISTER.is_file():
    assert read(PAIR_REGISTER)["id"]==pair_check()[0]["id"]==PAIR_ID
    PAIR_JOBS=pair_check()[3]
PAIR_NAMES=[j["metadata"]["name"] for j in PAIR_JOBS]


def ours(meta):
    labels=meta.get("labels",{})
    return LABEL.items()<=labels.items() and (labels.get("study")==PID or
        (PAIR_NAMES and labels.get("study")==PAIR_ID and labels.get("comparison")=="swin-pair"))


def note(*words):
    line=" ".join(map(str,[datetime.now(timezone.utc).isoformat(),*words]))
    print(line,flush=True)
    with (OUT/"handover.log").open("a",encoding="utf8") as f:
        print(line,file=f)


def manifests():
    code=Path(__file__).with_name("five_flex_worker.py").read_text(encoding="utf8")
    compile(code,"five_flex_worker.py","exec")
    h=digest(code)
    queue=list(units(P))
    choices=[r for r in queue if r["version"] in VERSIONS]
    assert len(choices)==660 and all(not r["parent"] for r in choices)
    assert {r["run_id"] for r in choices}.isdisjoint(r["parent"] for r in queue)
    cm=deepcopy(BASE)
    cm["metadata"]["name"]=ROOT+"-flex-"+h[:8]
    cm["data"]["five_flex_worker.py"]=code
    assert cm["immutable"]
    ctl=dict(apiVersion="v1",kind="ConfigMap",metadata=dict(name=CONTROL,namespace=NS,labels=dict(LABEL,study=PID)),
             data={"lane"+str(i):"run" for i in range(8)})
    example=read(historical("ts3d")/"general-5.json")["spec"]["template"]["spec"]
    jobs=deepcopy(ORIG)
    for i,j in enumerate(jobs):
        j["metadata"]["name"]=FLEX[i]
        t=j["spec"]["template"]
        for meta in (j["metadata"],t["metadata"]):
            meta["labels"]["pool"]="flex"
        spec=t["spec"]
        c,=spec["containers"]
        c["command"]=["python","-u","-B","/study/five_flex_worker.py"]
        c["env"].extend([dict(name="FLEX_RUNNER_SHA256",value=h),dict(name="FLEX_CARDS",value=",".join(CARDS))])
        c["resources"]=deepcopy(example["containers"][0]["resources"])
        for r in c["resources"].values():
            assert r=={"cpu":"1","memory":"12Gi","nvidia.com/gpu":"1","ephemeral-storage":"2Gi"}
        spec["volumes"][1]["configMap"]["name"]=cm["metadata"]["name"]
        spec["volumes"].append(dict(name="handover",configMap=dict(name=CONTROL)))
        c["volumeMounts"].append(dict(name="handover",mountPath="/handover",readOnly=True))
        spec["affinity"]=deepcopy(example["affinity"])
        term,=spec["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
        q,=[q for q in term["matchExpressions"] if q["key"]=="nvidia.com/gpu.product"]
        assert set(q["values"])==set(CARDS)
        q["values"]=CARDS
    return dict(id=PID,sha=h,cards=CARDS,versions=sorted(VERSIONS),cm=cm,control=ctl,jobs=jobs)


def terminal(j):
    return any(x["type"] in ("Failed","Complete") and x["status"]=="True" for x in j.get("status",{}).get("conditions",[]))


def active(j):
    return bool(j and not j["spec"].get("suspend") and not terminal(j))


def gpu_count(spec):
    return sum(int(v) for c in spec["containers"] for k,v in c.get("resources",{}).get("limits",{}).items()
               if k.startswith("nvidia.com/"))


def state():
    result=get("jobs,pods","-l","scdmlab/member=tang")["items"]
    charged={}
    jobs={}
    pods={}
    for x in result:
        meta=x["metadata"]
        mine=ours(meta)
        if x["kind"]=="Job":
            if mine:
                jobs[meta["name"]]=x
            if active(x):
                charged[meta["uid"]]=gpu_count(x["spec"]["template"]["spec"])*int(x["spec"].get("parallelism",1))
    seen={}
    for x in result:
        if x["kind"]!="Pod" or x["status"]["phase"] in ("Succeeded","Failed"):
            continue
        m=x["metadata"]
        uid=next((a["uid"] for a in m.get("ownerReferences",[]) if a["kind"]=="Job"),m["uid"])
        seen[uid]=seen.get(uid,0)+gpu_count(x["spec"])
        if ours(m):
            pods.setdefault(m["labels"].get("job-name",""),[]).append(x)
    for uid,num in seen.items():
        charged[uid]=max(charged.get(uid,0),num)
    assert all(not (active(jobs.get(a)) and active(jobs.get(g))) for a,g in zip(NAMES,FLEX))
    assert all(sum(active(jobs.get(n)) for n in trio)<=1 for trio in zip(NAMES,FLEX,PAIR_NAMES))
    return jobs,pods,sum(charged.values())


def gpu_live(name):
    return [x for x in get("pods","-l",TAG+",job-name="+name)["items"] if x["status"]["phase"] not in ("Succeeded","Failed")]


def patch(kind,obj,op,path,value):
    m=obj["metadata"]
    assert m["namespace"]==NS and m["labels"]["study"]==PID and LABEL.items()<=m["labels"].items()
    if kind=="job":
        assert m["name"] in NAMES+FLEX and path=="/spec/suspend"
    else:
        assert kind=="configmap" and m["name"]==CONTROL and path in ["/data/lane"+str(i) for i in range(8)]
    changes=[dict(op="test",path="/metadata/resourceVersion",value=m["resourceVersion"]),dict(op=op,path=path,value=value)]
    subprocess.run(K+["patch",kind,m["name"],"--type=json","-p",json.dumps(changes)],check=True,timeout=60)
    note(m["name"],path,value)


def stop_idle(j):
    name=j["metadata"]["name"]
    if not active(j) or not idle(gpu_live(name)):
        return False
    patch("job",j,"add","/spec/suspend",True)
    for _ in range(12):
        if not gpu_live(name):
            return True
        time.sleep(1)
    raise RuntimeError("Not drained: "+name)


def init_supplement(s):
    for cm in [s["cm"],s["control"]]:
        found=get("configmap",cm["metadata"]["name"],"--ignore-not-found")
        if found is None:
            create(cm,True)
            create(cm)
        else:
            assert found["metadata"]["labels"]["study"]==PID
            if cm is s["cm"]:
                assert found["data"]==cm["data"] and found["immutable"]
            else:
                assert set(found["data"])==set(cm["data"]) and set(found["data"].values())<={"run","return"}


def start(s):
    init_supplement(s)
    jobs,pods,charged=state()
    candidates=[i for i in reversed(range(8)) if idle(pods.get(NAMES[i],[])) and FLEX[i] not in jobs]
    note("member GPU commitments",charged,"unassigned A100 lanes",candidates)
    for i in candidates:
        jobs,pods,charged=state()
        pending=sum(idle(pods.get(n,[])) for n in NAMES)
        count=sum(active(jobs.get(g)) for g in FLEX)
        if charged>8 or pending<=2 or count>=CAP:
            break
        a,g=NAMES[i],FLEX[i]
        if g in jobs or not idle(pods.get(a,[])) or jobs[a].get("status",{}).get("failed"):
            continue
        if get("configmap",CONTROL)["data"]["lane"+str(i)]!="run":
            continue
        create(s["jobs"][i],True)
        if not stop_idle(jobs[a]):
            continue
        jobs,pods,charged=state()
        if charged<8 and not pods.get(a) and not active(jobs[a]) and g not in jobs:
            create(s["jobs"][i])
            note("created",g,"in place of",a)


def queue_drained(jobs,names):
    # A full-queue worker exits successfully only after a pass with no
    # claimable fits. Local packets can lag that exit until the next sync.
    # Exclude flex workers, which see only a subset and may retire early.
    return any(any(c.get("type")=="Complete" and c.get("status")=="True"
                   for c in jobs.get(n,{}).get("status",{}).get("conditions",[]))
               for n in names)


def handback(i):
    a,g=NAMES[i],FLEX[i]
    jobs,pods,charged=state()
    if charged>=8 or active(jobs.get(g)) or pods.get(g) or pods.get(a):
        return
    if PAIR_NAMES and (active(jobs.get(PAIR_NAMES[i])) or pods.get(PAIR_NAMES[i])):
        return
    if not jobs.get(a,{}).get("spec",{}).get("suspend") and not terminal(jobs[a]):
        return
    q=get("resourcequota","a100-limit")["status"]
    key="requests.nvidia.com/a100"
    if int(q["hard"][key])<=int(q["used"].get(key,0)):
        note("awaiting quota for",a)
        return
    if PAIR_NAMES and PAIR_NAMES[i] not in jobs and not queue_drained(jobs,PAIR_NAMES):
        # Use up to two confirmed free handovers for the 3D comparison.
        # A finished main worker can lend a further slot at the tail.
        current=sum(active(jobs.get(n)) for n in PAIR_NAMES)
        remaining=120-len(list((PAIR_OUT/"packets").glob("*.json")))
        if remaining>current and (current<2 or terminal(jobs[a])):
            create(PAIR_JOBS[i],True)
            j2,p2,num=state()
            if num<8 and all(not active(j2.get(n)) and not p2.get(n) for n in (a,g,PAIR_NAMES[i])) and PAIR_NAMES[i] not in j2:
                create(PAIR_JOBS[i])
                note("Swin pair started on released A100 slot",i,PAIR_NAMES[i])
            return
    if not terminal(jobs[a]) and not queue_drained(jobs,NAMES) and not all((OUT/"packets"/(u["run_id"]+".json")).is_file() for u in units(P)):
        patch("job",jobs[a],"add","/spec/suspend",False)


def balance():
    jobs,pods,charged=state()
    ctl=get("configmap",CONTROL)
    if not all(a in jobs for a in NAMES):
        note("inspect expired A100 jobs first")
        return
    for i,(a,g) in enumerate(zip(NAMES,FLEX)):
        if (jobs[a]["spec"].get("suspend") or (PAIR_NAMES and terminal(jobs[a]))) and not active(jobs.get(g)) and not pods.get(g) and not (PAIR_NAMES and active(jobs.get(PAIR_NAMES[i]))):
            handback(i)
    jobs,pods,charged=state()
    pending=[a for a in NAMES+PAIR_NAMES if active(jobs.get(a)) and not any(p["spec"].get("nodeName") for p in pods.get(a,[]))]
    real=[a for a in NAMES+PAIR_NAMES if any(p["status"]["phase"]=="Running" for p in pods.get(a,[]))]
    flex=[i for i,g in enumerate(FLEX) if active(jobs.get(g))]
    retiring=[i for i in flex if ctl["data"]["lane"+str(i)]=="return"]
    note("commitments",charged,"running A100",len(real),"A100 unassigned",len(pending),"flex lanes",flex,"draining",retiring)
    # Keep two real A100 requests in the scheduler while general GPUs are used.
    # Retire each spare via a mounted signal. Only the worker decides when to exit.
    count=max(0,min(len(real)-2,2-len(pending))-len(retiring))
    todo=sorted((i for i in flex if i not in retiring),key=lambda i:(not idle(pods.get(FLEX[i],[])),-i))
    for i in todo[:count]:
        ctl=get("configmap",CONTROL)
        patch("configmap",ctl,"replace","/data/lane"+str(i),"return")
        if idle(pods.get(FLEX[i],[])) and stop_idle(jobs[FLEX[i]]):
            handback(i)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("prepare","start","balance","status"))
    a=cli.parse_args()
    m=manifests()
    if a.mode=="prepare":
        write(EXTRA,m,True)
        print("ready",m["sha"])
    elif a.mode=="status":
        j,p,n=state()
        print("charges",n,"active",[a for a in j if active(j[a])],"unassigned",[a for a in p if idle(p[a])])
    else:
        assert read(EXTRA)==m
        if a.mode=="start":
            start(m)
        else:
            balance()
