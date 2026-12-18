"""Shift only never-scheduled, idle V12 lanes to the general GPU pool."""
import json,subprocess,time
from launch_v12 import OUT, V6, read, save
from collect_windows import query
from copy import deepcopy

p=read(OUT/"plan.json")
base=read(OUT/"val.json")["items"]
selector="study="+p["id"]+",app.kubernetes.io/part-of=tang-wildfire-v12,phase=val"
general=read(V6.parent/"unified_wildfire_v3/r12/val-general.json")["items"][0]["spec"]["template"]["spec"]
prefix="tang-wfv12-"+p["id"][:10]+"-val"
K=["kubectl","--context","nautilus","-n","scdmlab"]


def pending(name):
    pods=json.loads(query("get","pods","-l",selector+",job-name="+name,"-o","json"))["items"]
    return len(pods)==1 and all(x["status"]["phase"]=="Pending" and not x["spec"].get("nodeName")
                                 and not x["status"].get("nominatedNodeName") for x in pods)


def run():
    for i in [7,6,5,4]:
        name=f"{prefix}-{i}"
        jobs={x["metadata"]["name"]:x for x in json.loads(query("get","jobs","-l",selector,"-o","json"))["items"]}
        if name not in jobs or name+"-gpu" in jobs or not pending(name):
            continue
        j=jobs[name]
        if j["spec"].get("suspend") or j["status"].get("succeeded") or j["status"].get("failed"):
            continue
        assert j["metadata"]["namespace"]=="scdmlab" and j["metadata"]["labels"]["lane"]==str(i)
        count=sum(not (x["spec"].get("suspend") or x.get("status",{}).get("succeeded")) for x in jobs.values())
        assert count<=8
        extra=deepcopy(base[i+1])
        assert extra["metadata"]["name"]==name
        extra["metadata"]["name"]=name+"-gpu"
        t=extra["spec"]["template"]
        for m in (extra["metadata"],t["metadata"]):
            m["labels"]["pool"]="general"
        spec=t["spec"]
        spec["affinity"]=deepcopy(general["affinity"])
        c=spec["containers"][0]
        c["resources"]=deepcopy(general["containers"][0]["resources"])
        for r in c["resources"].values():
            r["ephemeral-storage"]="2Gi"
            r["memory"]="7Gi"
        terms=spec["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
        for term in terms:
            for req in term["matchExpressions"]:
                if req["key"]=="nvidia.com/gpu.product":
                    req["values"]=[v for v in req["values"] if v in ("NVIDIA-GeForce-RTX-4090","NVIDIA-L40S","NVIDIA-L40","NVIDIA-A40","NVIDIA-RTX-A6000","NVIDIA-GeForce-RTX-3090")]
        for v in c["env"]:
            if v["name"]=="OMP_NUM_THREADS":
                v["value"]="1"
        assert c["command"][-1]=="/study/worker_v12.py"
        spec["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][0]["matchExpressions"].append(
            dict(key="kubernetes.io/hostname",operator="NotIn",values=["gp-engine.hpc.okstate.edu","ren-gp-argo-01.madren.org"]))
        save(OUT/f"general-{i}.json",extra)
        if not pending(name):
            continue
        patch=[dict(op="test",path="/metadata/resourceVersion",value=j["metadata"]["resourceVersion"]),
               dict(op="add",path="/spec/suspend",value=True)]
        print(query("patch","job",name,"--type=json","-p",json.dumps(patch)),flush=True)
        for _ in range(10):
            pods=json.loads(query("get","pods","-l",selector+",job-name="+name,"-o","json"))["items"]
            if not any(x["status"]["phase"] not in ("Succeeded","Failed") for x in pods):
                break
            time.sleep(1)
        else:
            continue
        subprocess.run(K+["create","-f","-"],input=json.dumps(extra),text=True,check=True)


def return_queued(indices=(7,6,5,4)):
    for i in indices:
        a=f"{prefix}-{i}"
        g=a+"-gpu"
        jobs={x["metadata"]["name"]:x for x in json.loads(query("get","jobs","-l",selector,"-o","json"))["items"]}
        if a not in jobs or g not in jobs or not jobs[a]["spec"].get("suspend"):
            continue
        if jobs[g]["spec"].get("suspend") or not pending(g):
            continue
        if jobs[g]["status"].get("failed") or jobs[g]["status"].get("succeeded"):
            continue
        for name,suspend in ((g,True),(a,False)):
            job=jobs[name]
            assert job["metadata"]["namespace"]=="scdmlab" and job["metadata"]["labels"]["lane"]==str(i)
            if suspend and not pending(g):
                break
            if not suspend:
                for _ in range(10):
                    pods=json.loads(query("get","pods","-l",selector+",job-name="+g,"-o","json"))["items"]
                    if all(x["status"]["phase"] in ("Succeeded","Failed") for x in pods):
                        break
                    time.sleep(1)
                else:
                    raise RuntimeError("Wait for general slot to drain")
            change=[dict(op="test",path="/metadata/resourceVersion",value=job["metadata"]["resourceVersion"]),
                    dict(op="add",path="/spec/suspend",value=suspend)]
            print(query("patch","job",name,"--type=json","-p",json.dumps(change)),flush=True)


def release_unused():
    status=read(OUT/"status_val.json")
    plan_ids={r["run_id"] for r in p["rows"]}
    allocated={rid for rid in plan_ids if (OUT/"val"/f"{rid}_01.json").exists()}
    for row in status:
        if row["phase"]=="Running":
            allocated.update(rid for rid in plan_ids if rid in row.get("latest","").split())
    assert allocated==plan_ids
    jobs={x["metadata"]["name"]:x for x in json.loads(query("get","jobs","-l",selector,"-o","json"))["items"]}
    for name,j in jobs.items():
        index=int(j["metadata"]["labels"]["lane"])
        assert name in (f"{prefix}-{index}",f"{prefix}-{index}-gpu")
        j=jobs.get(name)
        if not j or j["spec"].get("suspend") or not pending(name):
            continue
        assert j["metadata"]["namespace"]=="scdmlab" and j["metadata"]["labels"]["lane"]==str(index)
        change=[dict(op="test",path="/metadata/resourceVersion",value=j["metadata"]["resourceVersion"]),
                dict(op="add",path="/spec/suspend",value=True)]
        print(query("patch","job",name,"--type=json","-p",json.dumps(change)),flush=True)


if __name__=="__main__":
    import sys
    if "--release-unused" in sys.argv:
        release_unused()
    elif "--split" in sys.argv:
        return_queued((4,5))
    elif "--return-queued" in sys.argv:
        return_queued()
    else:
        run()
