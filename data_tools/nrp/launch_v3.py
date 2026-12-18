"""Generate immutable, per-round NRP configuration and independent one-GPU lanes."""
import argparse
import hashlib
import json
from pathlib import Path


HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"outputs/unified_wildfire_v3"
V2=OUT.parent/"unified_wildfire_v2"
SEEDS=[42,43,45]
COMMON=["graph_v2.py","loss_v2.py","train_v2.py","worker_v3.py","unified_worker.py","metrics_v3.py"]
LABELS={"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v3"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")


def build(folder,models,source,base,physics,aug):
    dependencies={"routes_v3.py":["scale_v3.py","lag_v3.py"],
                  "guard_v3.py":["scale_v3.py","lag_v3.py","routes_v3.py"],
                  "asymmetric_v3.py":["scale_v3.py","lag_v3.py","routes_v3.py"]}.get(source,[])
    paths=[HERE/n for n in COMMON+[source]+dependencies]+[HERE.parent/"colab/unified_wildfire_a100.ipynb"]
    files={p.name:p.read_bytes().decode() for p in paths}
    hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}
    v2=read(V2/"plan.json")
    for n in set(hashes)&set(v2["files"]):
        assert v2["files"][n]==hashes[n],n
    rows=[dict(kind=k,seed=s,base=base,physics=physics,aug=aug,run_id=f"{s}_{k}_{base}_{physics}_{aug}")
          for s in SEEDS for k in models]
    plan=dict(round=folder.name,rows=rows,hashes=hashes,original=v2["original"],control=models[0],models=models,
              target=dict(three_task_gain=.01,positive_seeds=2,positive_truth_gain=.005,
                          min_empty_zero_gain=0.0,validation_confirmation="matched three seeds, then lock before test"))
    plan["id"]=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    if (folder/"plan.json").exists():
        assert plan==read(folder/"plan.json"),"Use a new directory for a new protocol"
    save(folder/"plan.json",plan)
    files["plan.json"]=json.dumps(plan)
    return plan,files


def generate(folder,phase,lanes,pool):
    if phase=="test":
        plan=read(folder/"plan.json")
        files={"selection.json":(folder/"selection.json").read_text()}
        assert read(folder/"selection.json")["id"]==plan["id"]
    elif (folder/"plan.json").exists() and (folder/"val-a100.json").exists():
        # Submit additional lanes using the original frozen training sources,
        # even when a later experiment has extended the local model registry.
        plan=read(folder/"plan.json")
        files=read(folder/"val-a100.json")["items"][0]["data"]
        if json.loads(files["plan.json"])!=plan:
            raise ValueError("Stored submission and plan differ")
        if any(hashlib.sha256(files[k].encode()).hexdigest()!=v for k,v in plan["hashes"].items()):
            raise ValueError("Frozen training source has changed")
        design=read(folder/"design.json")
        if (design["models"]!=plan["models"] or design["source"] not in plan["hashes"]
            or any(row[key]!=design[key] for row in plan["rows"] for key in ("base","physics","aug"))):
            raise ValueError("Use another round directory for a new design")
    else:
        plan,files=build(folder,**read(folder/"design.json"))
    pid=plan["id"]
    name="tang-wfv3-"+pid[:10]
    label=dict(LABELS,study=pid,phase=phase)
    items=[]
    if pool=="a100":
        cm=name if phase=="val" else name+"-selected"
        items.append(dict(apiVersion="v1",kind="ConfigMap",immutable=True,data=files,
                         metadata=dict(name=cm,labels=label,namespace="scdmlab")))
    template={"a100":"primary","general":"compact","kata":"kata"}[pool]
    for slot in lanes:
        j=read(V2/"deploy"/(template+".json"))["items"][0]
        labels=dict(label,lane=str(slot),pool=pool)
        j["metadata"]=dict(name=f"{name}-{phase}-{pool}-{slot}",labels=labels,namespace="scdmlab")
        t=j["spec"]["template"]
        t["metadata"]["labels"]=labels
        j["spec"].update(ttlSecondsAfterFinished=43200,backoffLimit=1,activeDeadlineSeconds=7200)
        spec=t["spec"]
        code=spec["volumes"][1]
        code["configMap"]["name"]=name
        if phase=="test":
            code["projected"]=dict(sources=[dict(configMap=code.pop("configMap")),
                                            dict(configMap=dict(name=name+"-selected"))])
        c=spec["containers"][0]
        c["env"]=[e for e in c["env"] if e["name"] in ("OMP_NUM_THREADS","NODE_NAME")]
        c["env"].extend(dict(name=n,value=v) for n,v in (("PHASE",phase),("LANE",str(slot)),("POOL",pool)))
        c["command"]=["python","-u","-B","/study/worker_v3.py"]
        if pool=="a100":
            # Prefer the nodes which have already cached the study image.
            spec["affinity"]=dict(nodeAffinity=dict(
                requiredDuringSchedulingIgnoredDuringExecution=dict(nodeSelectorTerms=[dict(
                    matchExpressions=[dict(key="kubernetes.io/hostname",operator="NotIn",
                                           values=["gp-engine.hpc.okstate.edu"])])]),
                preferredDuringSchedulingIgnoredDuringExecution=[
                dict(weight=90,preference=dict(matchExpressions=[dict(key="kubernetes.io/hostname",
                    operator="In",values=["node-1-1.sdsc.optiputer.net","node-2-3.sdsc.optiputer.net",
                    "node-1-3.sdsc.optiputer.net","gpn-fiona-mizzou-3.rnet.missouri.edu",
                    "oru.gp-argo.greatplains.net"])]))]))
        for rs in c["resources"].values():
            if phase=="val":
                rs["memory"]="7Gi"
            assert sum(int(v) for k,v in rs.items() if k.startswith("nvidia.com/"))==1
        if pool=="kata":
            spec["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][0]["matchExpressions"].append(
                dict(key="kubernetes.io/hostname",operator="NotIn",values=["hcc-prp-c5038.unl.edu"]))
        items.append(j)
    dest=folder/f"{phase}-{pool}.json"
    save(dest,dict(apiVersion="v1",kind="List",items=items))
    print(pid,phase,pool,lanes,len(plan["rows"]),dest)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("round")
    a.add_argument("phase",choices=["val","test"])
    a.add_argument("pool",choices=["a100","general","kata"])
    a.add_argument("lanes",nargs="*",type=int)
    p=a.parse_args()
    assert p.round.isalnum()
    lanes=p.lanes or list(range(4))
    assert set(lanes)<=set(range(4)) and len(lanes)==len(set(lanes))
    generate(OUT/p.round,p.phase,lanes,p.pool)
