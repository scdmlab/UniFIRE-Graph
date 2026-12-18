"""Read V3 worker logs, verify pairings, and freeze the validation decision."""
import argparse
import datetime
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from launch_v3 import OUT,SEEDS,read,save
from metrics_v3 import compare

K=["kubectl","--context","nautilus","-n","scdmlab","--request-timeout=30s"]


def collect(root,phase,plan):
    known={r["run_id"]:r for r in plan["rows"]}
    if phase=="test":
        known={k:known[k] for k in read(root/"selection.json")["ids"]}
    sel="study="+plan["id"]+",phase="+phase
    pods=json.loads(subprocess.check_output(K+["get","pods","-l",sel,"-o","json"]))["items"]
    def log(p):
        name=p["metadata"]["name"]
        status=p["status"]
        h=dict(name=name,phase=status["phase"],node=p["spec"].get("nodeName"))
        if status["phase"]=="Pending":
            h["reason"]=status.get("containerStatuses",[{}])[0].get("state",{}).get("waiting",{}).get("reason","queued")
            return h,[]
        data=subprocess.run(K+["logs","--timestamps",name,"--tail=-1"],capture_output=True,encoding="utf8",errors="replace")
        if data.returncode:
            h["error"]=data.stderr[:230]
            return h,[]
        parsed=[]
        checkpoints=[]
        for line in data.stdout.splitlines():
            if " " not in line:
                continue
            t,s=line.split(" ",1)
            if re.fullmatch(r"[0-9]+, [0-9]+",s):
                h["util"]=s
                continue
            if s.startswith("GPU "):
                h["gpu"]=s[4:].split(" PLAN")[0]
            if s.startswith("BEGIN "):
                checkpoints=[]
            if "/40 validation=" in s:
                checkpoints.append(datetime.datetime.fromisoformat(t.replace("Z","+00:00")).timestamp())
            if s.startswith("SAVED "):
                item=json.loads(s[6:])
                assert item["id"]==plan["id"] and item["split"]==phase
                assert all(item[k]==v for k,v in known[item["run_id"]].items())
                assert len(item["event_counts"])==dict(val=7,test=12)[phase]
                parsed.append(item)
                s="saved "+item["run_id"]
            h["latest"]=s[:190]
        if len(checkpoints)>1:
            h["seconds_per_epoch"]=round((checkpoints[-1]-checkpoints[0])/(len(checkpoints)-1),2)
        h["finished"]=len(parsed)
        return h,parsed
    stats=[]
    with ThreadPoolExecutor(5) as pool:
        for h,parsed in pool.map(log,pods):
            stats.append(h)
            print(h["name"].split(plan["id"][:10]+"-")[-1],h["phase"],h.get("gpu",""),h.get("seconds_per_epoch",""),
                  h.get("latest") or h.get("reason") or h.get("error"),flush=True)
            for item in parsed:
                f=root/phase/(item["run_id"]+".json")
                if f.exists() and read(f)!=item:
                    raise RuntimeError("Conflicting run records "+str(f))
                save(f,item)
    save(root/(phase+"_status.json"),stats)
    stored={f.stem for f in (root/phase).glob("*.json")}
    print(datetime.datetime.now().isoformat(timespec="seconds"),phase,len(stored),"/",len(known))
    if not stored<=known.keys():
        raise RuntimeError("Unexpected run")
    return stored==known.keys()


def summary(root,phase,plan):
    data=[read(f) for f in sorted((root/phase).glob("*.json"))]
    def by(m):
        return [r for r in data if r["kind"]==m]
    controls=by(plan["control"])
    if len(controls)!=len(SEEDS):
        return
    results={}
    for model in plan["models"][1:]:
        if len(by(model))!=len(SEEDS):
            continue
        d=compare(by(model),controls)
        t=plan["target"]
        d["met"]=bool(d["delta"]>=t["three_task_gain"] and sum(v>0 for v in d["by_seed"])>=t["positive_seeds"]
                     and d["delta_empty0"]>t["min_empty_zero_gain"] and d["delta_positive"] is not None
                     and d["delta_positive"]>=t["positive_truth_gain"])
        results[model]=d
        print(model,*(f"{key}={d[key]:.5f}" for key in ("graph","control","delta","delta_empty0","delta_positive")),
              "tasks",*[round(v,5) for v in d["task_delta"]],"met",d["met"])
    save(root/(phase+"_comparison.json"),results)
    if phase=="val" and len(data)==len(plan["rows"]):
        chosen=max(results,key=lambda m:(results[m]["met"],results[m]["delta_positive"],results[m]["delta"],m))
        ids=[r["run_id"] for r in data if r["kind"] in (chosen,plan["control"])]
        selection=dict(id=plan["id"],ids=ids,model=chosen,met=results[chosen]["met"])
        f=root/"selection.json"
        if f.exists() and read(f)!=selection:
            raise ValueError("Frozen selection differs")
        save(f,selection)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("phase",choices=["val","test"])
    parser.add_argument("--offline",action="store_true")
    a=parser.parse_args()
    root=OUT/a.name
    plan=read(root/"plan.json")
    if a.offline or collect(root,a.phase,plan):
        summary(root,a.phase,plan)
