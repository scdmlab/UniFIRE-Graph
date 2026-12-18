"""Bounded backfill of two long-waiting slots. The oldest A100 stays queued."""
import argparse
import json
import subprocess
import time
from datetime import datetime,timezone
from pathlib import Path

from handoff_days_v4 import collect, finished, stamp
from collect_windows import query
from launch_days_v4 import OUT, read, save

PID="8473f2608914ba43"
BASE="tang-wf4d-8473f26089"
PAIRS={i:(f"{BASE}-relay-{i}",f"{BASE}-brief-{i}") for i in (1,2)}
PRIMARY={f"{BASE}-{pool}-{i}" for pool in ("a100","relay") for i in range(4)}
NAMES=PRIMARY|{b for a,b in PAIRS.values()}
SELECTOR="study="+PID+",app.kubernetes.io/part-of=tang-wildfire-v4-days"


def generate():
    src=Path(__file__).with_name("short_worker_v4.py")
    extra=BASE+"-brief"
    items=[dict(apiVersion="v1",kind="ConfigMap",metadata=dict(name=extra,namespace="scdmlab",
                labels=read(OUT/"sources.json")["metadata"]["labels"]),
                immutable=True,data={src.name:src.read_text(encoding="utf8")})]
    for slot,(_,name) in PAIRS.items():
        job=read(OUT/f"a100-{slot}.json")
        job["metadata"]["name"]=name
        job["metadata"]["labels"]["pool"]="brief"
        job["spec"].update(activeDeadlineSeconds=2700,backoffLimit=1,suspend=True)
        tpl=job["spec"]["template"]
        tpl["metadata"]["labels"]=job["metadata"]["labels"]
        spec=tpl["spec"]
        general=read(OUT.parent/"unified_wildfire_v3/r12/val-general.json")["items"][0]["spec"]["template"]["spec"]
        spec["affinity"]=general["affinity"]
        c=spec["containers"][0]
        c["resources"]=general["containers"][0]["resources"]
        c["command"]=["python","-u","-B","/study/short_worker_v4.py"]
        for e in c["env"]:
            if e["name"]=="OMP_NUM_THREADS":
                e["value"]="1"
        vol=spec["volumes"][1]
        assert vol["configMap"]["name"]==BASE
        vol["projected"]=dict(sources=[dict(configMap=vol.pop("configMap")),
                                       dict(configMap=dict(name=extra))])
        items.append(job)
    save(OUT/"brief.json",dict(apiVersion="v1",kind="List",items=items))


def inspect():
    jobs={j["metadata"]["name"]:j for j in json.loads(query(
        "get","jobs","-l",SELECTOR,"-o","json"))["items"]}
    assert set(jobs)==NAMES
    pods={k:[] for k in jobs}
    for p in json.loads(query("get","pods","-l",SELECTOR,"-o","json"))["items"]:
        if p["status"]["phase"] not in ("Succeeded","Failed"):
            pods[p["metadata"]["labels"]["job-name"]].append(p)
    for name,job in jobs.items():
        s=job["spec"]
        assert job["metadata"]["namespace"]=="scdmlab" and job["metadata"]["labels"]["study"]==PID
        assert s.get("parallelism",1)==s.get("completions",1)==1
        containers=s["template"]["spec"]["containers"]
        assert len(containers)==1
        gpu="nvidia.com/a100" if name in PRIMARY else "nvidia.com/gpu"
        assert containers[0]["resources"]["limits"][gpu]=="1"
    assert sum(not j["spec"].get("suspend",False) and not finished(j) for j in jobs.values())<=8
    return jobs,pods


def waiting(ps):
    return len(ps)==1 and ps[0]["status"]["phase"]=="Pending" and not ps[0]["spec"].get(
        "nodeName") and not ps[0]["status"].get("nominatedNodeName")


def quiet(job,ps):
    return (not ps and not job.get("status",{}).get("active") and
            not job.get("status",{}).get("terminating") and
            (finished(job) or any(c["type"]=="Suspended" and c["status"]=="True"
             for c in job.get("status",{}).get("conditions",[]))))


def switch(job,suspend):
    # No deletion. Only touch the two identified pairs and reject stale versions.
    name=job["metadata"]["name"]
    assert any(name in names for names in PAIRS.values())
    patch=[dict(op="test",path="/metadata/resourceVersion",value=job["metadata"]["resourceVersion"]),
           dict(op="test",path="/spec/suspend",value=not suspend),
           dict(op="replace",path="/spec/suspend",value=suspend)]
    print(stamp(),"suspend" if suspend else "start",name,
          query("patch","job",name,"--type=json","-p",json.dumps(patch)).strip(),flush=True)


def step(state):
    jobs,pods=inspect()
    for slot,(a,b) in PAIRS.items():
        first,temp=jobs[a],jobs[b]
        asus,bsus=(j["spec"].get("suspend",False) for j in (first,temp))
        phase=state.get(a,"check")
        if finished(first):
            state[a]="returned"
        elif finished(temp) or phase=="return":
            state[a]="return"
            if asus and quiet(temp,pods[b]):
                switch(first,False)
                state[a]="returned"
            elif not asus:
                state[a]="returned"
        elif not bsus:
            assert asus
            state[a]="working"
            if waiting(pods[b]):
                created=datetime.fromisoformat(pods[b][0]["metadata"]["creationTimestamp"].replace("Z","+00:00"))
                if (datetime.now(timezone.utc)-created).total_seconds()>100:
                    switch(temp,True)
                    state[a]="return"
        elif asus:
            if phase=="working":
                state[a]="return"
            elif quiet(first,pods[a]) and not pods[b]:
                switch(temp,False)
                state[a]="working"
        elif phase=="check":
            # Never suspend a job with a bound or nominated pod. Always keep
            # one other A100 request in line so assignment can continue.
            if (waiting(pods[a]) and waiting(pods[f"{BASE}-relay-0"])
                and not first.get("status",{}).get("succeeded")):
                switch(first,True)
                state[a]="draining"
            else:
                state[a]="returned"
        save(OUT/"brief_state.json",state)
    done=all(finished(jobs[name]) for name in PRIMARY)
    print(stamp(),state,"active",sum(p["status"]["phase"]=="Running" for ps in pods.values() for p in ps),flush=True)
    return done


def monitor():
    import report_days_v4
    plan=read(OUT/"plan.json")
    assert plan["id"]==PID
    state=read(OUT/"brief_state.json") if (OUT/"brief_state.json").exists() else {}
    deadline=time.monotonic()+5*3600
    last=-1
    while time.monotonic()<deadline:
        try:
            done=step(state)
            if "draining" in state.values() or "return" in state.values():
                time.sleep(4)
                continue
            val,test=collect(plan)
            if val//10>last and val<159:
                report_days_v4.main(val_only=True)
                last=val//10
            if done:
                assert val==test==159
                report_days_v4.main()
                print(stamp(),"FINISHED",flush=True)
                return
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired,json.JSONDecodeError) as exc:
            print(stamp(),"Transient API error",exc,flush=True)
        time.sleep(30 if "working" in state.values() else 75)
    raise TimeoutError("Review latest saved records")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["generate","inspect","watch"])
    args=parser.parse_args()
    if args.action=="generate":
        generate()
    elif args.action=="watch":
        monitor()
    else:
        jobs,pods=inspect()
        print([(a,waiting(pods[a])) for a in sorted(jobs)])
