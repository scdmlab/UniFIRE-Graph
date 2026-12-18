"""Freeze a single-checkpoint, variable-history graph experiment before submission."""
import copy
import hashlib
import json
from launch_v3 import HERE, SEEDS, V2, read, save

OUT = V2.parent / "unified_wildfire_v5"
HASHES = {
    42:"c9e7ce618111abdeb8de732792f3ff3e4751e3ef65609d8814bf89c3caaf4cb9",
    43:"786cd7eb7b56753229b092162205f6f35be16241a4a6af674916de032be02fd3",
    45:"49b8b84ae6c7ba4417be7198047283513cd1d15212fff060eb1c9b61b916d165"}


def generate():
    template = read(V2.parent / "unified_wildfire_v4/a100-0123.json")["items"]
    cm = template[0]
    data = cm["data"]
    old = json.loads(data["plan.json"])
    v2 = read(V2 / "plan.json")
    assert old["original"] == v2["original"]
    data = {k:v for k,v in data.items() if k in v2["files"] or k == "window_worker.py"}
    for n,content in data.items():
        assert hashlib.sha256(content.encode()).hexdigest() == old["files"][n]
    assert set(data) >= {"unified_worker.py","window_worker.py","queue_v2.py","unified_wildfire_a100.ipynb"}
    for n in ("relay_v5.py","universal_v5.py","worker_v5.py"):
        data[n] = (HERE/n).read_bytes().decode()
    files = {n:hashlib.sha256(v.encode()).hexdigest() for n,v in data.items()}
    rows, initial = [], {}
    for seed in SEEDS:
        v = read(V2 / "validation" / f"{seed}_v2_plain_bce_dice_arrival_raw.json")
        assert v["plan_id"] == v2["plan_id"]
        initial[str(seed)] = {k:v[k] for k in ["plan_id","run_id","epoch","score"]}
        initial[str(seed)]["sha256"] = HASHES[seed]
        for kind in ("relay","self","plain","detail","flow"):
            rows.append(dict(kind=kind,seed=seed,run_id=f"{seed}_{kind}",base="bce_dice",
                             physics="arrival",aug="raw"))
    plan = dict(original=old["original"],files=files,initial=initial,rows=rows,seeds=SEEDS,
                days=[10,8,5,3,2,1],schedule=[10,10,8,5,3,2,1],epochs=40,validate_every=2,
                lr_heads=0.0001,lr_new=0.0008,
                train="Use the same seed's V2 ten-day Plain weights. Frozen encoder, decoder, AF. "
                      "Learn a shared correction when history is missing. Train BA and front heads. "
                      "15 shuffled copies of the schedule per epoch. One suffix per batch. No weather.",
                selection="For each run select one checkpoint maximizing 0.75 * six-length mean + "
                          "0.25 * ten-day score on validation, earliest tie. For detail/flow/relay across "
                          "seeds prefer beating old Plain, universal plain and self jointly at ten days, "
                          "then the number of lengths beating all three, then the same weighted validation score.",
                target="One graph beats Plain and matched self at 10 days, and at >=4/6 input lengths. "
                       "Also report historical best per length separately. No test-based selection.",
                controls="plain without graph adapter; self with identical parameter count and local features. "
                         "flow has no cross-patch message at L=1. detail and relay retain spatial edges.")
    plan["plan_id"] = plan["id"] = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    if (OUT/"plan.json").exists() and read(OUT/"plan.json") != plan:
        raise RuntimeError("Already frozen. Make a new study for changes.")
    save(OUT/"plan.json", plan)
    data["plan.json"] = json.dumps(plan)
    name = "tang-wfv5-" + plan["id"][:10]
    labels = {"scdmlab/member":"tang","app.kubernetes.io/part-of":"tang-wildfire-v5",
              "study":plan["id"],"phase":"paired"}
    cm["data"] = data
    cm["metadata"] = dict(name=name, namespace="scdmlab", labels=labels)
    assert cm["immutable"]
    items = [cm]
    for lane in range(8):
        j = copy.deepcopy(template[1])
        label = dict(labels, lane=str(lane), pool="a100")
        j["metadata"] = dict(name=f"{name}-a100-{lane}", labels=label, namespace="scdmlab")
        pod = j["spec"]["template"]
        pod["metadata"]["labels"] = label
        spec = pod["spec"]
        assert spec["volumes"][0]["persistentVolumeClaim"]["claimName"] == "tang-unified-wildfire-v1"
        spec["volumes"][1]["configMap"]["name"] = name
        c = spec["containers"][0]
        assert all(r["nvidia.com/a100"] == "1" for r in c["resources"].values())
        next(e for e in c["env"] if e["name"] == "LANE")["value"] = str(lane)
        c["command"] = ["python","-u","-B","/study/worker_v5.py"]
        items.append(j)
    save(OUT/"a100.json",dict(apiVersion="v1",kind="List",items=items))
    print(name, plan["id"], len(rows), "runs",len(items)-1,"lanes", list(data))


if __name__ == "__main__":
    generate()
