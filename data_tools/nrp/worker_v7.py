"""A GPU lane acquires a complete run (all lengths) on the shared NRP volume."""
import hashlib
import json
import math
import os
import random
import time
import torch

from queue_v2 import ROOT, WORK, init
from window_worker import recent
from loss_v2 import objective
from universal_v7 import Universal, background_agreement
from pathlib import Path
from train_v2 import _d4


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, pid, rid, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    assert (state["protocol"], state["run_id"]) == (pid, rid)
    return state


def train(c, plan, row, trainset, validate, folder):
    rid, pid, seed = row["run_id"], plan["id"], row["seed"]
    start_time = time.monotonic()
    last, best = folder / "last.pt", folder / "best.pt"
    torch.manual_seed(seed)
    start = plan["initial"][str(seed)]
    source = Path(start["path"])
    assert digest(source) == start["sha256"]
    state = load(source, plan["reference"], start["run_id"])
    assert state["epoch"] == start["epoch"]
    model = Universal(row["kind"], state["model"]).cuda()
    del state
    groups = [dict(params=model.core.parameters(),lr=plan["lr"])]
    if model.refine is not None:
        groups.append(dict(params=model.refine.parameters(),lr=plan["lr_new"]))
    opt = torch.optim.AdamW(groups, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=plan["epochs"])
    history, previous = [], 0.
    if last.exists():
        ck = load(last, pid, rid, "cuda")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["scheduler"])
        history, previous = ck["history"], ck["elapsed"]
        assert len(history) == ck["epoch"] and best.exists()
        del ck
    top = load(best, pid, rid)["metric"] if best.exists() else -1.
    for epoch in range(len(history)+1, plan["epochs"]+1):
        key = seed * 1000 + epoch
        torch.manual_seed(key)
        loader = c["batch_loader"](trainset, torch.Generator().manual_seed(key))
        lengths = plan["schedule"] * (len(loader) // len(plan["schedule"]))
        assert len(lengths) == len(loader) == 105
        random.Random(key).shuffle(lengths)
        rng = random.Random(key)
        model.train()
        total = 0.
        for length, batch in zip(lengths, loader):
            x, terrain, y, v, y_future, v_future = _d4(batch[:-1], rng.randrange(8))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x[:, -length:].contiguous(), terrain)
                if length == 10 and row["kind"] != "extend":
                    with torch.no_grad():
                        short = model(x[:, -8:].contiguous(), terrain)
            loss = objective(logits, y, v, y_future, v_future, None, row["base"], row["physics"], epoch + 40)
            if length == 10 and row["kind"] != "extend":
                loss = loss + plan["consistency"] * background_agreement(logits,short,y,v)
                del short
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
        schedule.step()
        rec = dict(epoch=epoch, loss=float(total)/len(loader))
        if epoch == 1 or epoch % plan["validate_every"] == 0:
            val = {d:validate(model, d) for d in plan["days"]}
            scores = {d:v["score"] for d,v in val.items()}
            metric = .75 * sum(scores.values()) / len(scores) + .25 * scores[10]
            assert math.isfinite(metric)
            rec.update(scores=scores, metric=metric)
            if metric > top:
                top = metric
                c["save_pt"](best, dict(protocol=pid, run_id=rid, epoch=epoch, model=model.state_dict(),
                                        metric=metric, val=val))
        history.append(rec)
        elapsed = previous + time.monotonic() - start_time
        if epoch % 4 == 0 or epoch == plan["epochs"]:
            c["save_pt"](last, dict(protocol=pid, run_id=rid, epoch=epoch, model=model.state_dict(),
                                    optimizer=opt.state_dict(),scheduler=schedule.state_dict(),
                                    elapsed=elapsed, history=history))
            c["atomic_text"](folder / "history.json", json.dumps(history, allow_nan=False))
        print(f"{rid} epoch {epoch}/{plan['epochs']} validation={rec.get('metric','-')} "
              f"best={top:.5f} seconds={elapsed:.1f}", flush=True)
    return previous + time.monotonic() - start_time


def worker(c, plan, manifest):
    import fcntl
    lane = int(os.environ["LANE"])
    assert 0 <= lane < 8
    assert (c["T"], c["K"], c["BATCH"], c["EPOCHS"]) == (10, 5, 4, 40)
    assert plan["id"] == plan["plan_id"]
    phase = os.environ["PHASE"]
    assert phase in ("val","test")
    root = ROOT / "study-v7" / plan["id"]
    selected = {}
    if phase == "test":
        decision = json.loads(Path("/study/selection.json").read_text())
        assert decision["id"] == plan["id"]
        selected = decision["checkpoints"]
        assert sorted(selected) == sorted(decision["run_ids"]) and len(selected) == 12
    else:
        manifest = {k:manifest[k] for k in ("train","val")}
    for sub in ("runs", "locks", phase):
        (root / sub).mkdir(exist_ok=True, parents=True)
    cache = {}

    def data(part):
        assert part in (("train","val") if phase == "val" else ("test",))
        if part not in cache:
            win = c["Windows"](WORK/"events", manifest[part])
            assert (len(manifest[part]),len(win)) == dict(train=(40,419), val=(7,73), test=(12,121))[part]
            cache[part] = c["GPUWindows"](win)
            print("CACHE_READY", part, len(win), flush=True)
        return cache[part]

    @torch.no_grad()
    def evaluate(part, model, days):
        loader = c["batch_loader"](recent(data(part), days))
        r = c["evaluate"](model, loader, torch.device("cuda"))
        assert set(r["event_counts"]) == set(manifest[part])
        assert math.isfinite(r["score"]) and all(map(math.isfinite, r["iou"]))
        return r

    for row in plan["rows"]:
        rid, pid = row["run_id"], plan["id"]
        folder = root / "runs" / rid
        if phase == "test" and rid not in selected:
            continue
        done = folder / (phase + "_completed.json")
        if done.exists():
            continue
        with (root / "locks" / (rid + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if done.exists():
                continue
            print("BEGIN", rid, flush=True)
            folder.mkdir(exist_ok=True)
            elapsed = 0.
            if phase == "val":
                elapsed = train(c, plan, row, data("train"), lambda m,d:evaluate("val",m,d), folder)
            else:
                assert (folder / "val_completed.json").exists()
                assert selected[rid] == digest(folder / "best.pt")
            state = load(folder / "best.pt", pid, rid)
            sha = digest(folder / "best.pt")
            model = None
            if phase == "test":
                model = Universal(row["kind"])
                model.load_state_dict(state["model"])
                model.cuda().eval()
            for split in (phase,):
                for days in plan["days"]:
                    path = root / split / f"{rid}_{days:02d}.json"
                    if path.exists():
                        record = json.loads(path.read_text())
                        assert record["id"] == pid and record["checkpoint_sha256"] == sha
                    else:
                        value = state["val"][days] if split == "val" else evaluate(split, model, days)
                        record = dict(**row, **value, id=pid, split=split, days=days, epoch=state["epoch"],
                                      checkpoint_sha256=sha, selection_score=state["metric"], elapsed=elapsed,
                                      lane=lane, gpu=torch.cuda.get_device_name())
                        c["atomic_text"](path, json.dumps(record, allow_nan=False))
                    print("SAVED " + json.dumps(record, separators=(",",":"), allow_nan=False), flush=True)
            c["atomic_text"](done, json.dumps(dict(id=pid, run_id=rid, checkpoint_sha256=sha)))
            del state, model
    print("FINISHED", lane, flush=True)


if __name__ == "__main__":
    worker(*init())
