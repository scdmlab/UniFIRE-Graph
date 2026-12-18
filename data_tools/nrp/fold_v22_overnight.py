"""Build the predeclared V22 residual study without submitting any jobs.

check exercises the builder with synthetic checkpoint digests, in memory only.
prepare requires a completed V21 analysis and the 90 Message development records.
The earlier study's held-fold predictions are never used to construct this plan.
"""
import argparse
from copy import deepcopy
import json
import math

import numpy as np

from fold_study_overnight import groups, hashes, split, verify_record
from folds_overnight import validate_folds
from overnight import HERE, NS, immutable, load_plan, output, read, sha, smoke


ARMS = ["node", "uniform", "fire", "joint"]
PINS = {20: "f7f4ae7d661dfa80", 21: "33fbbfbead008989"}


def pinned(version):
    plan = load_plan(version)
    assert plan["id"] == PINS[version]
    bundle = read(output(version) / "val.json")
    cm = bundle["items"][0]
    assert cm["immutable"] and cm["metadata"]["namespace"] == NS
    data = dict(cm["data"])
    assert json.loads(data.pop("plan.json")) == plan
    assert {name: sha(value) for name, value in data.items()} == plan["files"]
    return plan, data, bundle


def development_sources(plan, parts, simulate):
    """Validate one matched V21 Message checkpoint per training fold and seed."""
    folder = output(21)
    if not simulate:
        assert read(folder / "decision.json")["id"] == plan["id"]
        assert (folder / "analysis_zh.md").read_text(encoding="utf8").strip()
    expected = {r["run_id"]: r for r in plan["rows"] if r["kind"] == "message"}
    ids = [f"f{i}_{s}_message" for i in range(5) for s in plan["seeds"]]
    assert sorted(expected) == sorted(ids) and len(expected) == 15
    anchor = read(output(8) / "val" / "42_message_10.json")
    assert anchor["split"] == "val" and set(anchor["event_counts"]) == set(parts[0]["val"])
    truth = {e: np.array(x)[:, [0, 2]].sum(1) for e, x in anchor["event_counts"].items()}
    stamps, sources = {}, {}
    for rid in ids:
        row = expected[rid]
        assert rid == f"f{row['fold']}_{row['seed']}_message"
        scores = []
        for d in plan["days"]:
            if simulate:
                # Use one known development panel to exercise the count verifier.
                record = dict(row, split="val", id=plan["id"], days=d, epoch=2,
                              ordered_groups=plan["ordered_groups"][row["fold"]],
                              gpu="synthetic A100", checkpoint_sha256=sha("synthetic:" + rid),
                              selection_score=anchor["score"], score=anchor["score"],
                              iou=anchor["iou"], event_counts=anchor["event_counts"])
            else:
                record = read(folder / "val" / f"{rid}_{d:02d}.json")
            assert (record["split"], record["run_id"], record["days"]) == ("val", rid, d)
            verify_record(record, plan, expected, parts, stamps, truth)
            scores.append(record["score"])
        digest, epoch, selected = stamps[rid]
        assert type(epoch) is int and (epoch == 1 or epoch % plan["validate_every"] == 0)
        assert math.isclose(.75 * sum(scores) / 6 + .25 * scores[0], selected,
                            rel_tol=0, abs_tol=1e-7)
        path = f"/workspace/study-v21/{plan['id']}/runs/{rid}/best.pt"
        sources[rid] = dict(path=path, run_id=rid, epoch=epoch, sha256=digest)
    assert len({s["sha256"] for s in sources.values()}) == 15
    return sources


def modules(v20, v21):
    data = dict(v20)
    for name in set(v20).intersection(v21):
        assert v20[name] == v21[name], name
    worker = data.pop("worker_v20.py")
    assert worker.count("def worker(c, plan, manifest):") == 1
    trainer = worker.split("def worker(c, plan, manifest):")[0]
    old = '    start = plan["initial"][str(seed)]'
    new = '''    source_id = f"f{row['fold']}_{seed}_message"
    start = plan["initial"][source_id]
    assert start["run_id"] == source_id
    assert start["path"] == f"/workspace/study-v21/{plan['reference']}/runs/{source_id}/best.pt"'''
    assert trainer.count(old) == trainer.count("== 105") == 1
    assert 'assert digest(source) == start["sha256"]' in trainer
    assert 'state = load(source, plan["reference"], start["run_id"])' in trainer
    assert 'assert state["epoch"] == start["epoch"]' in trainer
    data["fold_train.py"] = trainer.replace(old, new).replace("== 105", "== 84")
    data["worker_v22.py"] = v21["worker_v21.py"]
    data["folds_overnight.py"] = v21["folds_overnight.py"]
    for name, value in data.items():
        if name.endswith(".py"):
            compile(value, name, "exec")
        if name.startswith("universal_") or name in ("graph_v2.py", "evidence_v6.py"):
            assert (HERE / name).read_bytes().decode("utf8") == value
    return data


def deployment(plan, data, template):
    cm, *jobs = template["items"]
    name = f"tang-wfv22-{plan['id'][:10]}-val"
    labels = {"scdmlab/member": "tang", "night": "wf-20261215", "study": plan["id"],
              "phase": "val", "app.kubernetes.io/part-of": "tang-wildfire-v22"}
    cm["metadata"] = dict(name=name, namespace=NS, labels=labels)
    cm["data"] = {**data, "plan.json": json.dumps(plan)}
    template["items"] = [cm]
    for i in range(plan["lanes"]):
        job = deepcopy(jobs[i % len(jobs)])
        assert job["kind"] == "Job"
        meta = dict(labels, lane=str(i), pool="a100")
        job["metadata"] = dict(namespace=NS, name=f"{name}-{i}", labels=meta)
        job["spec"]["activeDeadlineSeconds"] = 5400
        t = job["spec"]["template"]
        t["metadata"]["labels"] = meta
        pod = t["spec"]
        assert pod["volumes"][0]["persistentVolumeClaim"]["claimName"] == "tang-unified-wildfire-v1"
        pod["volumes"][1]["configMap"]["name"] = name
        container, = pod["containers"]
        assert container["command"] == ["python", "-u", "-B", "/study/worker_v21.py"]
        container["command"][-1] = "/study/worker_v22.py"
        for e in container["env"]:
            if e["name"] == "LANE":
                e["value"] = str(i)
        env = {e["name"]: e.get("value") for e in container["env"]}
        assert env["LANE"] == str(i) and env["PHASE"] == "val"
        for key in ("requests", "limits"):
            resources = container["resources"][key]
            assert {k: v for k, v in resources.items() if k.startswith("nvidia.com/")} == {
                "nvidia.com/a100": "1"}
        template["items"].append(job)
    return template


def build(lanes=6, simulate=True):
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions enabled.")
    assert 1 <= lanes <= 8
    old, v20, _ = pinned(20)
    source, v21, template = pinned(21)
    for key in ("original", "seeds", "days", "schedule", "validate_every"):
        assert old[key] == source[key]
    assert source["epochs"] == 40 and old["epochs"] == 12 and old["frozen_channels"] == [2]
    train, dev = groups()
    validate_folds(train, dev, source["folds"])
    parts = [split(train, dev, f) for f in source["folds"]]
    assert [hashes(a) for a in parts] == source["ordered_groups"]
    initial = development_sources(source, parts, simulate)
    data = modules(v20, v21)
    rows = [dict(seed=s, kind=k, fold=i, run_id=f"f{i}_{s}_{k}",
                 base="bce_dice", physics="arrival", aug="d4")
            for i in range(5) for s in source["seeds"] for k in ARMS]
    assert len(rows) == len({r["run_id"] for r in rows}) == 60
    assert all(f"f{r['fold']}_{r['seed']}_message" in initial for r in rows)
    p = {k: old[k] for k in ("original", "seeds", "days", "schedule", "epochs", "lr",
                             "validate_every", "params", "trainable", "frozen_channels")}
    p.update(version=22, arms=ARMS, rows=rows, lanes=lanes, folds=source["folds"],
             ordered_groups=source["ordered_groups"], reference=source["id"], initial=initial,
             implementation=old["id"], files={k: sha(t) for k, t in data.items()},
             train="V20 residuals on the exact V21 Message checkpoint for each fold and seed. "
                   "Train on 32 fires and select on the original seven development fires. "
                   "One checkpoint for all tasks and durations. Keep D1 and one-day BA fixed.",
             hypothesis="Does V20 graph aggregation improve the same-parameter local correction "
                        "on training events excluded from both backbone and residual fitting?",
             target="Primary paired comparison joint minus node on all 40 held-fold fires. "
                    "Also joint minus uniform, fire minus node, joint minus fire and joint minus "
                    "the matched V21 Message. No tuning on held folds.")
    p["id"] = p["plan_id"] = sha(json.dumps(p, sort_keys=True))[:16]
    return p, deployment(p, data, template)


def verify_models(plan):
    import torch
    from universal_v8 import Universal as Message
    from universal_v20 import Universal
    assert smoke(20, plan) == (plan["params"], plan["trainable"])
    torch.manual_seed(45)
    base = Message("message").eval()
    terrain = torch.rand(2, 3, 32, 40)
    x = torch.rand(2, 10, 8, 32, 40)
    with torch.no_grad():
        for k in plan["arms"]:
            model = Universal(k, base.state_dict()).eval()
            for weight in model.residual.parameters():
                weight.add_(.01 * torch.randn_like(weight))
            restored = Universal(k).eval()
            restored.load_state_dict(model.state_dict(), strict=True)
            for d in plan["days"]:
                frame = x[:, -d:].contiguous()
                y = base(frame, terrain)
                actual = restored(frame, terrain)
                assert torch.equal(model(frame, terrain), actual)
                assert torch.isfinite(actual).all() and torch.equal(actual[:, 2], y[:, 2])
                if d == 1:
                    assert torch.equal(actual[:, 1], y[:, 1])


def prepare(lanes, write=False):
    p, bundle = build(lanes, simulate=not write)
    verify_models(p)
    if write:
        immutable(output(22) / "plan.json", p)
        immutable(output(22) / "val.json", bundle)
    print("V22", p["id"] if write else "synthetic in-memory check", len(p["initial"]),
          "matched sources,", len(p["rows"]), "fits,", lanes, "lanes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("check", "prepare"))
    cli.add_argument("--lanes", type=int, default=6)
    args = cli.parse_args()
    prepare(args.lanes, write=args.action == "prepare")
