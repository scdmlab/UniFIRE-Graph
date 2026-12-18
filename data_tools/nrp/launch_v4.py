"""Freeze the V4 graph comparison before starting the four GPU lanes."""
import argparse
import hashlib
import json
from launch_v3 import HERE, SEEDS, read, save
from launch_windows import OUT as REFERENCE

OUT = REFERENCE.parent / "unified_wildfire_v4"
GROUPS = {"edge":["smooth", "detail"], "tele":["self", "near", "far"],
          "task":["self", "pair", "chain"], "match":["self", "lag", "flow"]}


def freeze():
    ref = read(REFERENCE/"plan.json")
    sources = {n:(HERE/n if n.endswith(".py") else HERE.parent/"colab"/n).read_bytes().decode()
               for n in list(ref["files"])+["worker_v4.py","edge_v4.py","telegraph_v4.py",
                                            "tasknet_v4.py","matchgraph_v4.py"]}
    hashes = {n:hashlib.sha256(x.encode()).hexdigest() for n,x in sources.items()}
    assert all(hashes[n] == v for n,v in ref["files"].items())
    rows = []
    for family, variants in GROUPS.items():
        for seed in SEEDS:
            for mode in variants:
                kind = f"win08_{family}_{mode}"
                rows.append(dict(seed=seed,kind=kind,days=8,base="bce_dice",physics="arrival",
                                 aug="raw",run_id=f"{seed}_{kind}_bce_dice_arrival_raw"))
    assert len({r["run_id"] for r in rows}) == len(rows) == 33
    plan = dict(files=hashes, original=ref["original"], reference=ref["id"], groups=GROUPS,
                rows=rows, test_ids=[r["run_id"] for r in rows], seeds=SEEDS,
                selection="Lock all tests. Use validation only for ranking. First prefer passing candidates, "
                          "then highest absolute 3-task validation IoU, positive-only gain and name.",
                control="8-day Plain for edge. Matched self for others. All must also beat 8-day Plain.",
                target=dict(three_task_gain=.01, positive_seeds=2, positive_truth_gain=.005,
                            min_empty_zero_gain=0, min_gain_over_plain=0))
    plan["id"] = plan["plan_id"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists() and read(OUT/"plan.json") != plan:
        raise RuntimeError("Plan already frozen. Use a different study ID for changes.")
    save(OUT/"plan.json", plan)
    sources["plan.json"] = json.dumps(plan)
    return plan, sources


def generate(pool, lanes):
    assert set(lanes) <= set(range(4)) and len(lanes) == len(set(lanes))
    plan, sources = freeze()
    name = "tang-wfv4-" + plan["id"][:10]
    labels = {"scdmlab/member":"tang", "app.kubernetes.io/part-of":"tang-wildfire-v4",
              "study":plan["id"], "phase":"paired"}
    items = []
    if pool == "a100" and len(lanes) == 4:
        items.append(dict(apiVersion="v1",kind="ConfigMap",immutable=True,data=sources,
                          metadata=dict(name=name,namespace="scdmlab",labels=labels)))
    file = REFERENCE.parent/"unified_wildfire_v3"/"r12"/("val-"+pool+".json")
    for lane in lanes:
        job = next(j for j in read(file)["items"] if j["kind"]=="Job")
        lbl = dict(labels, lane=str(lane), pool=pool)
        job["metadata"] = dict(name=f"{name}-{pool}-{lane}",labels=lbl,namespace="scdmlab")
        pod = job["spec"]["template"]
        pod["metadata"]["labels"] = lbl
        spec = pod["spec"]
        assert spec["volumes"][0]["persistentVolumeClaim"]["claimName"] == "tang-unified-wildfire-v1"
        spec["volumes"][1]["configMap"]["name"] = name
        assert len(spec["containers"])==1
        c = spec["containers"][0]
        c["env"] = [e for e in c["env"] if e["name"] in ("NODE_NAME","OMP_NUM_THREADS")]
        c["env"].append(dict(name="LANE",value=str(lane)))
        c["command"] = ["python","-u","-B","/study/worker_v4.py"]
        for r in c["resources"].values():
            assert sum(int(v) for k,v in r.items() if k.startswith("nvidia.com/")) == 1
        items.append(job)
    dest = OUT/(pool + "-" + "".join(map(str,lanes)) + ".json")
    save(dest,dict(apiVersion="v1",kind="List",items=items))
    print(name, plan["id"], len(plan["rows"]), dest)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("pool",choices=["a100","general"])
    p.add_argument("lanes",nargs="*",type=int)
    args=p.parse_args()
    generate(args.pool,args.lanes or list(range(4)))
