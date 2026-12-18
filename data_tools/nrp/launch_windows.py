"""Freeze all 30 V2 window pairs and create the project's four single-GPU jobs."""
import argparse
import hashlib
import json

from launch_v3 import HERE, SEEDS, V2, read, save

OUT = V2.parent / "unified_wildfire_windows"
LENGTHS = (1, 2, 3, 5, 8)


def freeze():
    v2 = read(V2 / "plan.json")
    paths = [HERE / n for n in ("graph_v2.py", "loss_v2.py", "train_v2.py", "queue_v2.py",
                                "unified_worker.py", "window_worker.py")]
    paths.append(HERE.parent / "colab/unified_wildfire_a100.ipynb")
    sources = {p.name: p.read_bytes().decode() for p in paths}
    hashes = {n: hashlib.sha256(src.encode()).hexdigest() for n, src in sources.items()}
    for name, digest in hashes.items():
        if name != "window_worker.py":
            assert digest == v2["files"][name], name
    rows = []
    for days in LENGTHS:
        for seed in SEEDS:
            for arm in ("plain", "graph"):
                kind = f"win{days:02d}_{arm}"
                rows.append(dict(days=days, seed=seed, kind=kind, base="bce_dice", physics="arrival",
                                 aug="raw", run_id=f"{seed}_{kind}_bce_dice_arrival_raw"))
    ids = [row["run_id"] for row in rows]
    assert len(set(ids)) == len(ids) == 30
    plan = dict(original=v2["original"], files=hashes, rows=rows, test_ids=ids,
                reference=v2["plan_id"], seeds=SEEDS, lengths=list(LENGTHS),
                protocol="Use original anchors, latest L days, padding only for flattened stem channels. "
                         "Lock every run for test. Select checkpoints by validation only.",
                target=dict(three_task_gain=.01, positive_seeds=2,
                            positive_truth_gain=.005, min_empty_zero_gain=0.0))
    plan["id"] = plan["plan_id"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]
    if (OUT / "plan.json").exists() and read(OUT / "plan.json") != plan:
        raise ValueError("Protocol already frozen")
    save(OUT / "plan.json", plan)
    sources["plan.json"] = json.dumps(plan)
    return plan, sources


def generate(pool, lanes):
    if not lanes or len(lanes) != len(set(lanes)) or not set(lanes) <= set(range(4)):
        raise ValueError("Expected a subset of four lanes")
    plan, sources = freeze()
    name = "tang-wfwin-" + plan["id"][:10]
    labels = {"scdmlab/member": "tang", "app.kubernetes.io/part-of": "tang-wildfire-windows",
              "study": plan["id"], "phase": "paired"}
    items = []
    if pool == "a100" and len(lanes) == 4:
        items.append(dict(apiVersion="v1", kind="ConfigMap", immutable=True, data=sources,
                          metadata=dict(name=name, namespace="scdmlab", labels=labels)))
    source = V2.parent / "unified_wildfire_v3/r12" / ("val-" + pool + ".json")
    if not source.exists():
        source = V2.parent / "unified_wildfire_v3/r1" / ("val-" + pool + ".json")
    for lane in lanes:
        job = next(item for item in read(source)["items"] if item["kind"] == "Job")
        job_labels = dict(labels, lane=str(lane), pool=pool)
        job["metadata"] = dict(name=f"{name}-{pool}-{lane}", namespace="scdmlab", labels=job_labels)
        template = job["spec"]["template"]
        template["metadata"]["labels"] = job_labels
        spec = template["spec"]
        assert spec["volumes"][0]["persistentVolumeClaim"]["claimName"] == "tang-unified-wildfire-v1"
        spec["volumes"][1]["configMap"]["name"] = name
        assert len(spec["containers"]) == 1
        container = spec["containers"][0]
        container["command"] = ["python", "-u", "-B", "/study/window_worker.py"]
        container["env"] = [e for e in container["env"] if e["name"] in ("OMP_NUM_THREADS", "NODE_NAME")]
        container["env"].append(dict(name="LANE", value=str(lane)))
        for resources in container["resources"].values():
            assert sum(int(v) for k, v in resources.items() if k.startswith("nvidia.com/")) == 1
        items.append(job)
    path = OUT / (pool + "-" + "".join(map(str, lanes)) + ".json")
    save(path, dict(apiVersion="v1", kind="List", items=items))
    print(plan["id"], len(plan["rows"]), path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pool", choices=["a100", "general"])
    parser.add_argument("lanes", nargs="*", type=int)
    args = parser.parse_args()
    generate(args.pool, args.lanes or list(range(4)))
