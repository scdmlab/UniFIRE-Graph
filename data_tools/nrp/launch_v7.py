"""Validation-first V7 refinement. Test phase requires the locked digest of each selected run."""
import argparse
import hashlib
import json
from launch_v6 import HERE, OUT as V6, read, save

OUT = V6.parent / "unified_wildfire_v7"
ARMS = ("extend","align","local","scar","range","fused")


def configure():
    base = read(V6/"a100.json")
    cm = base["items"][0]
    data = cm["data"]
    prev = json.loads(data.pop("plan.json"))
    assert prev == read(V6/"plan.json")
    m = read(V6/"selected/selection.json")
    assert m["id"] == prev["id"] and m["kind"] == "space" and m["study"] == "V6"
    for key, ref in m["files"].items():
        assert ref["run_id"] == key+"_space"
        assert hashlib.sha256((V6/"selected"/f"seed{key}.pt").read_bytes()).hexdigest()==ref["sha256"]
        assert ref["path"] == f"/workspace/study-v6/{prev['id']}/runs/{key}_space/best.pt"
    for name,sha in prev["files"].items():
        assert hashlib.sha256(data[name].encode()).hexdigest() == sha
    del data["worker_v6.py"]
    for n in ("worker_v7.py","universal_v7.py","refine_v7.py"):
        data[n] = (HERE/n).read_bytes().decode()
    hashes = {n:hashlib.sha256(s.encode()).hexdigest() for n,s in data.items()}
    rows = [dict(seed=s,kind=k,base="bce_dice",physics="arrival",aug="d4",run_id=f"{s}_{k}")
            for s in prev["seeds"] for k in ARMS]
    p = {k:prev[k] for k in ("original","seeds","days","schedule")}
    p.update(rows=rows, files=hashes, initial=m["files"], reference=m["id"], epochs=16,
             validate_every=2, lr=.00004, lr_new=.001, consistency=.045,
             train="All arms fine-tune the same seed's V6 Space with AdamW, cosine decay, full arrival "
                   "penalty, D4, matched date, suffix and transformation order. No weather. "
                   "One checkpoint per seed across six durations, epoch 1 and positive even epochs. "
                   "Rank checkpoints by 0.75*mean + 0.25*ten-day validation IoU.",
             controls="extend=continue V6; align=extend plus 10 vs 8 BA consistency on training background; "
                      "local=align plus local-only residual; scar,range,fused use matched added graph modules. "
                      "All still have the original V6 spatial graph.",
             selection="Only validation. Prioritize beating V6 Space and local at ten days AND at >=4 lengths, "
                       "then beating V6 Space at ten days, then 0.75*mean + 0.25*ten-day across seeds. "
                       "Tie order scar, range, fused. Evaluate only one candidate, extend, align and local on test.",
             target="Prefer V7 if better than Space at 10 days, at >=4/6 lengths and across lengths. "
                    "Report improvements over matched local and extend separately, including sensitivity.")
    p["id"] = p["plan_id"] = hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists():
        assert read(OUT/"plan.json") == p, "Use a new version for a changed protocol"
    data["plan.json"] = json.dumps(p)
    return p,base


def select(p):
    from report_v7 import choose
    order = choose()
    assert sorted(order) == sorted(ARMS[3:])
    chosen = order[0]
    hashes = {}
    for row in p["rows"]:
        if row["kind"] not in (*ARMS[:3],chosen):
            continue
        rid = row["run_id"]
        val = [read(OUT/"val"/f"{rid}_{d:02d}.json") for d in p["days"]]
        assert all(r["id"]==p["id"] and r["run_id"]==rid and r["split"]=="val" for r in val)
        sha, = {r["checkpoint_sha256"] for r in val}
        hashes[rid] = sha
    decision = dict(id=p["id"],kind=chosen,ranking=order,run_ids=list(hashes),checkpoints=hashes)
    if (OUT/"selection.json").exists():
        assert read(OUT/"selection.json") == decision
    save(OUT/"selection.json",decision)
    print("Locked validation selection",chosen,flush=True)
    return decision


def generate(phase):
    p,base = configure()
    if phase == "val":
        save(OUT/"plan.json",p)
        lanes = 8
    else:
        assert read(OUT/"plan.json") == p
        base["items"][0]["data"]["selection.json"] = json.dumps(select(p))
        lanes = 3
    base["items"] = base["items"][:1+lanes]
    name = f"tang-wfv7-{p['id'][:10]}-{phase}"
    labels = {"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v7",
              "study":p["id"],"phase":phase}
    cm = base["items"][0]
    cm["metadata"] = dict(name=name,namespace="scdmlab",labels=labels)
    assert cm["immutable"]
    for i,j in enumerate(base["items"][1:]):
        label = dict(labels,lane=str(i),pool="a100")
        j["metadata"] = dict(namespace="scdmlab",name=f"{name}-{i}",labels=label)
        t = j["spec"]["template"]
        t["metadata"]["labels"] = label
        spec = t["spec"]
        spec["volumes"][1]["configMap"]["name"] = name
        if phase == "test":
            # This node took over five minutes to read the first ten training files.
            affinity = spec["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
            for term in affinity["nodeSelectorTerms"]:
                term["matchExpressions"].append(dict(key="kubernetes.io/hostname",operator="NotIn",
                                                     values=["ren-gp-argo-01.madren.org"]))
        assert spec["volumes"][0]["persistentVolumeClaim"]["claimName"] == "tang-unified-wildfire-v1"
        c, = spec["containers"]
        assert all(r["nvidia.com/a100"] == "1" for r in c["resources"].values())
        assert next(e["value"] for e in c["env"] if e["name"] == "LANE") == str(i)
        c["env"].append(dict(name="PHASE",value=phase))
        c["command"] = ["python","-u","-B","/study/worker_v7.py"]
    save(OUT/f"{phase}.json",base)
    print(name,len(p["rows"]),"training runs",lanes,"lanes")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("phase",choices=["val","test"])
    generate(a.parse_args().phase)
