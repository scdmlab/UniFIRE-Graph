"""Lock V11 validation-only correction candidates and deploy one inference job per seed."""
import json,hashlib,sys
from launch_v9 import HERE, OUT as V9, read, save
OUT=V9.parent/"unified_wildfire_v11"


def generate(phase):
    assert phase in ("val","test")
    base=read(V9/"test.json")
    data=base["items"][0]["data"]
    prev=json.loads(data.pop("plan.json"))
    pick=json.loads(data.pop("selection.json"))
    assert prev==read(V9/"plan.json") and pick==read(V9/"selection.json")
    assert pick["id"]==prev["id"] and pick["kind"]=="focus"
    for f,h in prev["files"].items():
        assert hashlib.sha256(data[f].encode()).hexdigest()==h
    del data["worker_v9.py"]
    for f in ("worker_v11.py","support_v11.py"):
        data[f]=(HERE/f).read_bytes().decode()
    p=dict(original=prev["original"],days=prev["days"],seeds=prev["seeds"],reference=prev["id"],
           initial={str(s):dict(run_id=f"{s}_focus",sha256=pick["checkpoints"][f"{s}_focus"]) for s in prev["seeds"]},
           files={k:hashlib.sha256(v.encode()).hexdigest() for k,v in data.items()},
           modes=["raw","moderate","steady","strong","steep","wide","local"],
           target="Source-density offset grid motivated by V10 validation. One correction shared across all lengths and seeds. Validation gate versus V8 Message: "
                  "increase AF, FFPM, nonempty FFPM and ten-day composite, unchanged BA. "
                  "Reduce aggregate false positives on zero-growth event/lead pairs at least 10% "
                  "relative to V9 Focus. Maximize nonempty FFPM, tie by mode order. "
                  "No retraining. Re-evaluate raw Focus only as an exact reproduction check.")
    p["id"]=p["plan_id"]=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists():
        assert p==read(OUT/"plan.json")
    if phase=="val":
        save(OUT/"plan.json",p)
    else:
        from report_v11 import choose
        decision=choose(p)
        assert decision and decision["kind"]!="raw"
        if (OUT/"selection.json").exists():
            assert read(OUT/"selection.json")==decision
        save(OUT/"selection.json",decision)
        data["selection.json"]=json.dumps(decision)
    data["plan.json"]=json.dumps(p)
    assert len(base["items"])==4
    name=f"tang-wfv11-{p['id'][:10]}-{phase}"
    labels={"app.kubernetes.io/part-of":"tang-wildfire-v11","phase":phase,"study":p["id"],"scdmlab/member":"tang"}
    cm=base["items"][0]
    cm["metadata"]=dict(name=name,labels=labels,namespace="scdmlab")
    for i,j in enumerate(base["items"][1:]):
        meta=dict(labels,pool="a100",lane=str(i))
        j["metadata"]=dict(name=f"{name}-{i}",namespace="scdmlab",labels=meta)
        t=j["spec"]["template"]
        t["metadata"]["labels"]=meta
        spec=t["spec"]
        assert spec["volumes"][0]["persistentVolumeClaim"]["claimName"]=="tang-unified-wildfire-v1"
        spec["volumes"][1]["configMap"]["name"]=name
        c,=spec["containers"]
        for v in c["env"]:
            if v["name"]=="PHASE":
                v["value"]=phase
        assert next(v["value"] for v in c["env"] if v["name"]=="LANE")==str(i)
        c["command"]=["python","-u","-B","/study/worker_v11.py"]
    save(OUT/f"{phase}.json",base)
    print("3 inference jobs",name)


if __name__=="__main__":
    generate(sys.argv[1])
