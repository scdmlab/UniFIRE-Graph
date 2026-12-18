"""Build versioned Kubernetes Jobs without submitting or altering earlier runs."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
ROOT=PROJECT/"outputs/unified_wildfire_v2"
DEP=ROOT/"deploy"
SEEDS=(42,43,45)
GPU_CAP=4
NEW=("v2_rollout","v2_coupled","v2_graph")
SOURCES={n:HERE/n for n in ["graph_v2.py","loss_v2.py","train_v2.py","queue_v2.py",
    "unified_worker.py","main_holdout.py","holdout_grid_areas.json"]}
SOURCES["unified_wildfire_a100.ipynb"]=HERE.parent/"colab/unified_wildfire_a100.ipynb"
MEMBER={"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v2"}


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj,indent=2),encoding="utf8")


def matrix():
    rows=[]
    recipes=[(base,p,"raw") for base in ("bce_dice","macro_dice","late_tversky")
             for p in ("none","arrival")]
    recipes.extend([("bce_dice","both","raw"),("bce_dice","none","d4"),("bce_dice","arrival","d4")])
    for base,physics,aug in recipes:
        for kind in NEW+("v2_plain","graph"):
            if kind=="v2_plain" and (base,physics,aug) not in recipes[:2]:
                continue
            if kind=="graph" and (base,physics,aug) not in recipes[1:4]:
                continue
            for seed in SEEDS:
                rid=f"{seed}_{kind}_{base}_{physics}_{aug}"
                rows.append(dict(run_id=rid,kind=kind,base=base,physics=physics,seed=seed,aug=aug))
    assert len(rows)==len(set(r["run_id"] for r in rows))==96
    return rows


def build():
    files={n:p.read_bytes().decode("utf8") for n,p in SOURCES.items()}
    plan=dict(original="aa23713278a3800c2fba57c54f5b88e241f8bdc0294772e25da811a3d3b5539a",
              files={n:hashlib.sha256(s.encode()).hexdigest() for n,s in files.items()},
              rows=matrix(),selection="Maximize mean validation three-task IoU across seeds per architecture. "
              "Primary = top validation recipe of v2_graph, v2_coupled, v2_rollout. Include matched none/arrival "
              "and, if available, both, matched V2 heads and new self-only control with bce_dice raw, "
              "and best augmented variant. Tie-break lexicographically. Fixed threshold 0.5.")
    plan["plan_id"]=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    if (ROOT/"plan.json").exists():
        assert json.loads((ROOT/"plan.json").read_text())==plan,"Training plan already frozen."
    save(ROOT/"plan.json",plan)
    files["plan.json"]=json.dumps(plan)
    labels=dict(MEMBER,study=plan["plan_id"])
    name="tang-wfv2-"+plan["plan_id"][:8]
    cm=dict(apiVersion="v1",kind="ConfigMap",metadata=dict(name=name,namespace="scdmlab",labels=labels),
            immutable=True,data=files)
    save(DEP/"code.json",cm)
    return name,plan,labels


def job(name,labels,tag,phase):
    template=PROJECT/"outputs/nrp_unified_wildfire_v1/general-0.json"
    j=json.loads(template.read_text())
    labels=dict(labels,phase=phase,group=tag.split("-")[0])
    j["metadata"].update(name=name+"-"+tag,labels=labels)
    j["spec"].update(ttlSecondsAfterFinished=43200,backoffLimit=2,activeDeadlineSeconds=14400)
    t=j["spec"]["template"]
    t["metadata"]["labels"]=labels
    spec=t["spec"]
    spec["volumes"][1]["configMap"]["name"]=name
    container=spec["containers"][0]
    container["command"]=["python","-u","-B","/study/queue_v2.py"]
    container["env"][0]=dict(name="PHASE",value=phase)
    limit={"cpu":"2","memory":"7Gi" if phase=="train" else "5Gi","ephemeral-storage":"2Gi"}
    limit["nvidia.com/a100"]="1"
    del spec["affinity"]
    container["resources"]=dict(requests=limit,limits=limit)
    return j


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("group")
    a.add_argument("count",type=int)
    a.add_argument("--a100",type=int)
    a.add_argument("--phase",choices=("train","test"),default="train")
    args=a.parse_args()
    if not 1<=args.count<=GPU_CAP or args.a100 not in (None,args.count):
        a.error("This study uses at most four one-A100 Jobs.")
    if args.group!=dict(train="primary",test="holdout")[args.phase]:
        a.error("Use the existing primary and holdout slot names for safe resumption.")
    name,plan,labels=build()
    items=[]
    if args.phase=="test":
        sel=(ROOT/"selection.json").read_text()
        assert json.loads(sel)["plan_id"]==plan["plan_id"]
        items.append(dict(apiVersion="v1",kind="ConfigMap",metadata=dict(name=name+"-selection",
            namespace="scdmlab",labels=labels),immutable=True,data={"selection.json":sel}))
    for i in range(args.count):
        j=job(name,labels,f"{args.group}-{i:02}",args.phase)
        if args.phase=="test":
            vol=j["spec"]["template"]["spec"]["volumes"][1]
            vol["projected"]=dict(sources=[dict(configMap=vol.pop("configMap")),dict(configMap=dict(name=name+"-selection"))])
        items.append(j)
    save(DEP/(args.group+".json"),dict(apiVersion="v1",kind="List",items=items))
    print(name,plan["plan_id"],len(plan["rows"]),args.group,args.count)
