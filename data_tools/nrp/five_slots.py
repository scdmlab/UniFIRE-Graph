"""Exchange only unallocated lanes 6 and 7 for independent paper baselines, one for one."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import time

from five_common import OUT,digest,write,read
from five_launch import K,SELECT,LABEL,get,check,historical

GPU=["NVIDIA-A40","NVIDIA-L40","NVIDIA-L40S","NVIDIA-RTX-A6000"]
SUP=OUT/"ts_supplement.json"


def prepare():
    plan,_,cm,original=check()
    assert plan["id"]=="7b3bc38c6c45fdaf"
    content=Path(__file__).with_name("five_ts_pool.py").read_text(encoding="utf8")
    compile(content,"five_ts_pool.py","exec")
    sha=digest(content)
    cm=deepcopy(cm)
    cm["metadata"]["name"]+="-ts-"+sha[:8]
    cm["data"]["five_ts_pool.py"]=content
    general=read(historical("ts3d")/"general-5.json")["spec"]["template"]["spec"]
    jobs=[]
    for i in (6,7):
        j=deepcopy(original[i])
        j["metadata"]["name"]+="-ts"
        t=j["spec"]["template"]
        for meta in (j["metadata"],t["metadata"]):
            meta["labels"]["pool"]="ts48"
        spec=t["spec"]
        c,=spec["containers"]
        c["command"]=["python","-u","-B","/study/five_ts_pool.py"]
        c["env"].append(dict(name="TS_RUNNER_SHA256",value=sha))
        c["resources"]=deepcopy(general["containers"][0]["resources"])
        for v in c["resources"].values():
            assert v=={"nvidia.com/gpu":"1","memory":"12Gi","ephemeral-storage":"2Gi","cpu":"1"}
        spec["volumes"][1]["configMap"]["name"]=cm["metadata"]["name"]
        aff=spec["affinity"]=deepcopy(general["affinity"])
        terms=aff["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"]
        term,=terms
        q,=[q for q in term["matchExpressions"] if q["key"]=="nvidia.com/gpu.product"]
        assert set(GPU)<=set(q["values"])
        q["values"]=GPU
        jobs.append(j)
    write(SUP,dict(id=plan["id"],sha=sha,cm=cm,jobs=jobs),True)
    print("TS3D supplement",sha)


def create(o,dry=False):
    subprocess.run(K+["create","-f","-"]+(["--dry-run=server"] if dry else []),
                   input=json.dumps(o),encoding="utf8",check=True,timeout=70)


def update(name,job,suspend):
    assert __debug__ and name==job["metadata"]["name"]
    assert job["metadata"]["namespace"]=="scdmlab" and LABEL.items()<=job["metadata"]["labels"].items()
    assert job["metadata"]["labels"]["lane"] in ("6","7")
    patch=[dict(op="test",path="/metadata/resourceVersion",value=job["metadata"]["resourceVersion"]),
           dict(op="add",path="/spec/suspend",value=suspend)]
    subprocess.run(K+["patch","job",name,"--type=json","-p",json.dumps(patch)],check=True,timeout=60)


def idle(pods):
    return len(pods)==1 and all(x["status"]["phase"]=="Pending" and not x["spec"].get("nodeName")
          and not x["status"].get("nominatedNodeName") and not x["metadata"].get("deletionTimestamp") for x in pods)


def slots():
    active=get("pods","-l","scdmlab/member=tang","--field-selector=status.phase!=Succeeded,status.phase!=Failed")["items"]
    count=sum(int(v) for pod in active for c in pod["spec"]["containers"]
             for k,v in c["resources"].get("limits",{}).items() if k.startswith("nvidia.com/"))
    return 8-count


def exchange(mode):
    if mode=="general":
        raise RuntimeError("General queue deactivated on Dec 15 at user request. A100 only.")
    p,_,base,orig=check()
    sup=read(SUP)
    assert sup["id"]==p["id"] and __debug__
    cm=sup["cm"]
    assert cm["data"]==dict(base["data"],**{"five_ts_pool.py":cm["data"]["five_ts_pool.py"]})
    assert digest(cm["data"]["five_ts_pool.py"])==sup["sha"]
    select=SELECT+",study="+p["id"]
    def live(name):
        return [x for x in get("pods","-l",select+",job-name="+name)["items"]
                if x["status"]["phase"] not in ("Succeeded","Failed")]
    if mode=="general":
        found=get("configmap",cm["metadata"]["name"],"--ignore-not-found")
        if found:
            assert found["data"]==cm["data"]
        else:
            create(cm,dry=True)
            create(cm)
    for i,t in enumerate(sup["jobs"],6):
        assert i in (6,7)
        jobs={x["metadata"]["name"]:x for x in get("jobs","-l",select)["items"]}
        a=orig[i]["metadata"]["name"]
        g=t["metadata"]["name"]
        assert g==a+"-ts" and a in jobs
        aa,gg=jobs[a],jobs.get(g)
        if mode=="general":
            if gg or aa["spec"].get("suspend") or aa.get("status",{}).get("failed") or aa.get("status",{}).get("succeeded"):
                continue
            if not idle(live(a)):
                print(a,"already placed or not idle")
                continue
            create(t,dry=True)
            if not idle(live(a)):
                continue
            update(a,aa,True)
            old=a
        else:
            if not aa["spec"].get("suspend"):
                continue
            if gg and not gg["spec"].get("suspend"):
                if not any(x["type"] in ("Complete","Failed") and x["status"]=="True" for x in gg.get("status",{}).get("conditions",[])):
                    if mode!="requeue" or not idle(live(g)):
                        print(g,"still active")
                        continue
                    update(g,gg,True)
            old=g
        for _ in range(10):
            if not live(old):
                break
            time.sleep(2)
        else:
            raise RuntimeError(old+" has not drained")
        if slots()<1:
            print("No free member slot")
            continue
        if mode=="general":
            create(t)
        else:
            quota=get("resourcequota","a100-limit")["status"]
            q="requests.nvidia.com/a100"
            if int(quota["hard"][q])>int(quota["used"].get(q,0)):
                update(a,get("job",a),False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["prepare","general","return","requeue"])
    arg=parser.parse_args()
    if arg.mode=="prepare":
        prepare()
    else:
        exchange(arg.mode)
