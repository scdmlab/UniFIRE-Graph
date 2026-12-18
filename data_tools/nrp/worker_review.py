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
from universal_v6 import Universal
from controls_review import build as make_control
from baselines_review import build as make_classic
from torch.nn import functional as F
from loss_v2 import _dice

SINGLE = dict(af=slice(0,1), ba=slice(1,2), front=slice(2,7))


def make_model(kind,c):
    if kind=="noarrival":
        return Universal("space")
    if kind in ("unet","convlstm","swinunetr"):
        return make_classic(kind,c)
    return make_control(kind)


def train_loss(row, logits, y, v, future, valid, epoch):
    part=SINGLE.get(row["kind"])
    if part is None:
        return objective(logits,y,v,future,valid,None,row["base"],row["physics"],epoch)
    assert row["physics"]=="none"
    z=logits[:,part].float()
    truth, mask = y[:,part],v[:,part]
    ce=F.binary_cross_entropy_with_logits(z,truth,reduction="none")
    bce=(ce*mask).sum((0,2,3))/mask.sum((0,2,3)).clamp_min(1)
    return .5*(bce+_dice(z.sigmoid(),truth,mask)).mean()


def selection(row,r):
    ix=SINGLE.get(row["kind"])
    if ix is None:
        return r["score"]
    active=r["iou"][ix]
    return sum(active)/len(active)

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
    model = make_model(row["kind"],c).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=0.01)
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
            loss = train_loss(row,logits,y,v,y_future,v_future,epoch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            total += loss.detach()
        schedule.step()
        rec = dict(epoch=epoch, loss=float(total)/len(loader))
        if epoch == 1 or epoch % plan["validate_every"] == 0:
            val = {d:validate(model, d) for d in plan["days"]}
            scores = {d:selection(row,v) for d,v in val.items()}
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
    root = ROOT / "study-v6-review" / plan["id"]
    for sub in ("runs", "locks", "val", "test"):
        (root / sub).mkdir(exist_ok=True, parents=True)
    cache = {}

    def data(part):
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
        done = folder / "completed.json"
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
            if row["kind"]=="swinunetr" and "/tmp/wf-deps" not in __import__("sys").path:
                import subprocess, sys
                subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check","--no-deps",
                                "--target","/tmp/wf-deps","monai==1.5.1","einops==0.8.1"],check=True)
                sys.path.insert(0,"/tmp/wf-deps")
            folder.mkdir(exist_ok=True)
            elapsed = train(c, plan, row, data("train"), lambda m,d:evaluate("val",m,d), folder)
            state = load(folder / "best.pt", pid, rid)
            sha = digest(folder / "best.pt")
            model = make_model(row["kind"],c)
            model.load_state_dict(state["model"])
            model.cuda().eval()
            for split in ("val", "test"):
                for days in plan["days"]:
                    path = root / split / f"{rid}_{days:02d}.json"
                    if path.exists():
                        record = json.loads(path.read_text())
                        assert record["id"] == pid and record["checkpoint_sha256"] == sha
                    else:
                        value = state["val"][days] if split == "val" else evaluate(split, model, days)
                        record = dict(**row, **value, params=sum(p.numel() for p in model.parameters()), task_score=selection(row,value), id=pid, split=split, days=days, epoch=state["epoch"],
                                      checkpoint_sha256=sha, selection_score=state["metric"], elapsed=elapsed,
                                      lane=lane, gpu=torch.cuda.get_device_name())
                        c["atomic_text"](path, json.dumps(record, allow_nan=False))
                    print("SAVED " + json.dumps(record, separators=(",",":"), allow_nan=False), flush=True)
            c["atomic_text"](done, json.dumps(dict(id=pid, run_id=rid, checkpoint_sha256=sha)))
            del state, model
    print("FINISHED", lane, flush=True)


if __name__ == "__main__":
    worker(*init())
