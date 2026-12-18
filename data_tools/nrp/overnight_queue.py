"""Move only unassigned night workers. Never interrupt a running training job."""
from datetime import datetime, timezone
import argparse
from copy import deepcopy
import json
import subprocess
import time
from overnight import query, NS, END, K, ROOT, output, read, load_plan, immutable


def items(resource,selector):
    return json.loads(query("get",resource,"-l",selector,"-o","json"))["items"]


def unassigned(selector):
    pods=items("pods",selector)
    return len(pods)==1 and all(x["status"]["phase"]=="Pending" and not x["spec"].get("nodeName")
                               and not x["status"].get("nominatedNodeName") for x in pods)


def change(v,mode):
    p=load_plan(v)
    out=output(v)
    expected=f"tang-wfv{v}-{p['id'][:10]}-val"
    selector=f"scdmlab/member=tang,night=wf-20261215,study={p['id']},phase=val"
    if mode=="release":
        assert read(out/"decision.json")["id"]==p["id"]
    else:
        assert not (out/"decision.json").exists()
    original=read(out/"val.json")["items"]
    for i in reversed(range(p["lanes"])):
        if mode=="fallback" and i < (p["lanes"]+1)//2:
            continue
        name=f"{expected}-{i}"
        jobs={j["metadata"]["name"]:j for j in items("jobs",selector)}
        if mode=="fallback" and name+"-gpu" in jobs:
            continue
        if mode=="release" and name+"-gpu" in jobs:
            name+="-gpu"
        j=jobs.get(name)
        if not j or j["spec"].get("suspend") or j["status"].get("failed") or j["status"].get("succeeded"):
            continue
        assert j["metadata"]["namespace"]==NS and j["metadata"]["labels"]["lane"]==str(i)
        specific=selector+",job-name="+name
        if not unassigned(specific):
            continue
        if mode=="fallback":
            remaining=int((END-datetime.now(timezone.utc)).total_seconds())
            if remaining < 1500:
                return
            extra=deepcopy(original[i+1])
            assert extra["metadata"]["name"]==name and extra["metadata"]["namespace"]==NS
            extra["metadata"]["name"]+="-gpu"
            extra["spec"]["activeDeadlineSeconds"]=min(remaining-180,extra["spec"]["activeDeadlineSeconds"])
            template=extra["spec"]["template"]
            for meta in (extra["metadata"],template["metadata"]):
                meta["labels"]["pool"]="general"
            spec=template["spec"]
            c,=spec["containers"]
            assert c["command"]==["python","-u","-B",f"/study/worker_v{v}.py"]
            for r in c["resources"].values():
                assert r.pop("nvidia.com/a100")=="1"
                r["nvidia.com/gpu"]="1"
            general=read(ROOT/"unified_wildfire_v3/r12/val-general.json")["items"][0]["spec"]["template"]["spec"]
            affinity=spec["affinity"]=deepcopy(general["affinity"])
            terms=affinity["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
            for term in terms:
                for expr in term["matchExpressions"]:
                    if expr["key"]=="nvidia.com/gpu.product":
                        expr["values"]=[x for x in expr["values"] if x!="NVIDIA-RTX-4000-Ada-Generation"]
                term["matchExpressions"].append(dict(key="kubernetes.io/hostname",operator="NotIn",
                                                     values=["gp-engine.hpc.okstate.edu","ren-gp-argo-01.madren.org"]))
            immutable(out/f"general-{i}.json",extra)
        if not unassigned(specific):
            continue
        patch=[dict(op="test",path="/metadata/resourceVersion",value=j["metadata"]["resourceVersion"]),
               dict(op="add",path="/spec/suspend",value=True)]
        print(query("patch","job",name,"--type=json","-p",json.dumps(patch)),flush=True)
        for _ in range(12):
            if all(x["status"]["phase"] in ("Succeeded","Failed") for x in items("pods",specific)):
                break
            time.sleep(1)
        else:
            raise RuntimeError("Old lane has not drained. No new worker launched.")
        if mode=="fallback":
            subprocess.run(K+["create","-f","-"],input=json.dumps(extra),text=True,check=True,timeout=60)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("action",choices=["fallback","release"])
    a.add_argument("version",type=int)
    cli=a.parse_args()
    change(cli.version,cli.action)
