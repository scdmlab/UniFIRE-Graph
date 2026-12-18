"""Immutable NRP specification for the five added V4 history lengths."""
import hashlib
import json
from launch_v4 import GROUPS, HERE, OUT as EIGHT, SEEDS, read, save


OUT=EIGHT.parent/"unified_wildfire_v4_days"
LENGTHS=(10,5,3,2,1)


def generate():
    ref=read(EIGHT/"plan.json")
    items=read(EIGHT/"a100-0123.json")["items"]
    data=items[0]["data"]
    assert json.loads(data.pop("plan.json"))==ref
    for n,h in ref["files"].items():
        assert hashlib.sha256(data[n].encode()).hexdigest()==h
        if n.endswith(".py"):
            assert (HERE/n).read_bytes()==data[n].encode(),n
    for n in ("worker_days_v4.py","heads_days_v4.py","match_days_v4.py"):
        data[n]=(HERE/n).read_bytes().decode()
    files={n:hashlib.sha256(src.encode()).hexdigest() for n,src in data.items()}
    rows=[]
    for days in LENGTHS:
        for family,variants in GROUPS.items():
            for seed in SEEDS:
                for mode in variants:
                    if days==1 and family=="match" and mode!="self":
                        continue
                    kind=f"win{days:02d}_{family}_{mode}"
                    rows.append(dict(seed=seed,kind=kind,days=days,base="bce_dice",physics="arrival",
                                     aug="raw",run_id=f"{seed}_{kind}_bce_dice_arrival_raw"))
    ids=[r["run_id"] for r in rows]
    assert len(ids)==len(set(ids))==159 and not set(ids).intersection(ref["test_ids"])
    plan=dict(files=files,original=ref["original"],reference=ref["reference"],eight_id=ref["id"],
              rows=rows,groups=GROUPS,seeds=SEEDS,test_ids=ids,lengths=list(LENGTHS),
              target=ref["target"],selection=ref["selection"],
              control="Compare to matched self and same-window Plain. Reuse 8-day runs. "
                      "At L=1 temporal match arms have no edges and equal self, so omit redundant runs.")
    plan["id"]=plan["plan_id"]=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists() and read(OUT/"plan.json")!=plan:
        raise RuntimeError("Plan is immutable")
    save(OUT/"plan.json",plan)
    data["plan.json"]=json.dumps(plan)
    pid=plan["id"]
    name="tang-wf4d-"+pid[:10]
    labels={"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v4-days",
            "study":pid,"phase":"paired"}
    items[0]["metadata"]=dict(name=name,labels=labels,namespace="scdmlab")
    assert len(items)==5 and items[0]["immutable"]
    save(OUT/"sources.json",items[0])
    for lane,job in enumerate(items[1:]):
        lbl=dict(labels,lane=str(lane),pool="a100")
        job["metadata"]=dict(namespace="scdmlab",labels=lbl,name=f"{name}-a100-{lane}")
        job["spec"].update(activeDeadlineSeconds=18000,backoffLimit=2,suspend=True)
        tpl=job["spec"]["template"]
        tpl["metadata"]["labels"]=lbl
        spec=tpl["spec"]
        spec["volumes"][1]["configMap"]["name"]=name
        assert spec["volumes"][0]["persistentVolumeClaim"]["claimName"]=="tang-unified-wildfire-v1"
        c=spec["containers"][0]
        assert len(spec["containers"])==1
        assert next(e["value"] for e in c["env"] if e["name"]=="LANE")==str(lane)
        assert all(r["nvidia.com/a100"]=="1" for r in c["resources"].values())
        c["command"]=["python","-u","-B","/study/worker_days_v4.py"]
        save(OUT/f"a100-{lane}.json",job)
    save(OUT/"queued.json",dict(apiVersion="v1",kind="List",items=items))
    print(name,pid,len(rows),[sum(r["days"]==d for r in rows) for d in LENGTHS])


if __name__=="__main__":
    generate()
