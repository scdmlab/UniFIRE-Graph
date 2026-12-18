"""A GPU lane acquires a complete run (all lengths) on the shared NRP volume."""
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time

import torch
from torch.utils.checkpoint import checkpoint

from queue_v2 import ROOT, WORK, init
from window_worker import recent
from loss_v2 import objective
from train_v2 import _d4


def make_model(kind, c):
    # MONAI is installed once on each lane before importing its architectures.
    from baselines_ts3d import build
    return build(kind, c)


def install_dependencies(plan):
    target = "/tmp/wf-deps"
    if target in sys.path:
        return
    requirements = plan.get("requirements", {"monai":"1.5.1", "einops":"0.8.1"})
    if requirements:
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
                        "--no-deps", "--target", target,
                        *(f"{pkg}=={version}" for pkg,version in requirements.items())], check=True)
        sys.path.insert(0, target)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def tracked_buffers(model):
    # InstanceNorm without running statistics and transformer position masks
    # need no mutable snapshots. BatchNorm needs one update per actual forward.
    return [(m, name) for m in model.modules() if getattr(m, "track_running_stats", False)
            for name in ("running_mean", "running_var", "num_batches_tracked")
            if torch.is_tensor(getattr(m, name, None))]


@contextmanager
def shadow_stats(buffers):
    # The replay must have the same batch statistics without mutating the
    # accumulated running moments a second time (or their version counters).
    old = [(m, k, getattr(m, k)) for m, k in buffers]
    try:
        for m, k, t in old:
            setattr(m, k, t.clone())
        yield
    finally:
        for m, k, t in old:
            setattr(m, k, t)


def batch_logits(model, x, terrain, micro, buffers):
    if micro >= len(x):
        return model(x, terrain)
    # Only the 3D forward is partitioned. Checkpoint replay preserves dropout
    # RNG. The same full-batch Dice, masked BCE and arrival ratios are computed
    # ONCE across all outputs, including the last three-sample batch.
    logits = []
    for xx, ss in zip(x.split(micro), terrain.split(micro)):
        logits.append(checkpoint(model, xx, ss, use_reentrant=False, preserve_rng_state=True,
                                 context_fn=lambda: (nullcontext(), shadow_stats(buffers))))
    return torch.cat(logits, 0)


def batch_gradients(model, fields, row, epoch, micro, buffers):
    x, terrain, y, v, future, valid = fields
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = batch_logits(model, x, terrain, micro, buffers)
    loss = objective(logits, y, v, future, valid, None, row["base"], row["physics"], epoch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    return loss.detach()


def step(model, opt, fields, row, epoch, sizes, buffers):
    days = fields[0].size(1)
    while True:
        micro = sizes[days]
        opt.zero_grad(set_to_none=True)
        if micro > 1:
            cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            before = [(m, k, getattr(m, k).clone()) for m, k in buffers]
        try:
            loss = batch_gradients(model, fields, row, epoch, micro, buffers)
        except torch.cuda.OutOfMemoryError:
            if micro == 1:
                raise
        else:
            # Never retry an optimizer update that might have partly applied.
            opt.step()
            return loss
        # Outside the except block so that the old graph has no traceback refs.
        opt.zero_grad(set_to_none=True)
        for m, k, t in before:
            setattr(m, k, t)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)
        torch.cuda.empty_cache()
        sizes[days] = micro // 2
        print(f"{row['run_id']} OOM retry epoch={epoch} days={days} "
              f"microbatch={sizes[days]} effective_batch={len(fields[0])}", flush=True)


def eval_batches(loader, micro):
    for batch in loader:
        for lo in range(0, len(batch[0]), micro):
            yield tuple(field[lo:lo+micro] for field in batch)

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
    micro = row.get("microbatch", plan.get("microbatch", 4))
    assert micro in (1, 2, 4)
    sizes = {d:micro for d in plan["days"]}
    buffers = tracked_buffers(model)
    opt = torch.optim.AdamW(model.parameters(), lr=plan["lr"], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=plan["epochs"])
    history, previous = [], 0.
    if last.exists():
        ck = load(last, pid, rid)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["scheduler"])
        history, previous = ck["history"], ck["elapsed"]
        assert len(history) == ck["epoch"] and best.exists()
        sizes = ck["microbatches"]
        assert set(sizes) == set(plan["days"]) and set(sizes.values()) <= {1, 2, 4}
        del ck
        print("RESUMED", rid, len(history), sizes, flush=True)
    top = load(best, pid, rid)["metric"] if best.exists() else -1.
    first = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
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
        for j, (length, batch) in enumerate(zip(lengths, loader), 1):
            x, terrain, y, v, y_future, v_future = _d4(batch[:-1], rng.randrange(8))
            fields = x[:, -length:].contiguous(), terrain, y, v, y_future, v_future
            if first:
                print(f"{rid} first batch start epoch={epoch} days={length} "
                      f"microbatch={sizes[length]} params={sum(p.numel() for p in model.parameters())} "
                      f"free_gib={torch.cuda.mem_get_info()[0]/2**30:.2f}", flush=True)
            total += step(model, opt, fields, row, epoch, sizes, buffers)
            if first or (epoch == 1 and j % 25 == 0):
                torch.cuda.synchronize()
                print(f"{rid} batch {j}/{len(loader)} epoch={epoch} days={length} "
                      f"microbatch={sizes[length]} peak_gib={torch.cuda.max_memory_allocated()/2**30:.2f} "
                      f"seconds={time.monotonic()-start_time:.1f}", flush=True)
                first = False
        schedule.step()
        rec = dict(epoch=epoch, loss=float(total)/len(loader), microbatches=sizes.copy(),
                   peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 3))
        if epoch == 1 or epoch % plan["validate_every"] == 0:
            val = {d:validate(model, d, sizes[d]) for d in plan["days"]}
            scores = {d:v["score"] for d,v in val.items()}
            metric = .75 * sum(scores.values()) / len(scores) + .25 * scores[10]
            assert math.isfinite(metric)
            rec.update(scores=scores, metric=metric)
            if metric > top:
                top = metric
                c["save_pt"](best, dict(protocol=pid, run_id=rid, epoch=epoch, model=model.state_dict(),
                                        metric=metric, val=val, microbatches=sizes.copy()))
        history.append(rec)
        elapsed = previous + time.monotonic() - start_time
        if epoch == 1 or epoch % 4 == 0 or epoch == plan["epochs"]:
            c["save_pt"](last, dict(protocol=pid, run_id=rid, epoch=epoch, model=model.state_dict(),
                                    optimizer=opt.state_dict(),scheduler=schedule.state_dict(),
                                    elapsed=elapsed, history=history, microbatches=sizes.copy()))
            c["atomic_text"](folder / "history.json", json.dumps(history, allow_nan=False))
        print(f"{rid} epoch {epoch}/{plan['epochs']} validation={rec.get('metric','-')} "
              f"best={top:.5f} seconds={elapsed:.1f} peak_gib={rec['peak_gib']:.2f}", flush=True)
    return previous + time.monotonic() - start_time


def worker(c, plan, manifest):
    import fcntl
    lane = int(os.environ["LANE"])
    assert 0 <= lane < 8
    assert (c["T"], c["K"], c["BATCH"], c["EPOCHS"]) == (10, 5, 4, 40)
    assert plan["id"] == plan["plan_id"]
    assert plan["seeds"] == [42,43,45] and plan["days"] == [10,8,5,3,2,1]
    assert plan["epochs"] == 40 and plan["schedule"] == [10,10,8,5,3,2,1]
    assert plan["lr"] == 0.0006 and plan["validate_every"] == 2
    assert len(set(r["run_id"] for r in plan["rows"])) == len(plan["rows"])
    for row in plan["rows"]:
        assert row["run_id"] == f"{row['seed']}_{row['kind']}" and row["seed"] in plan["seeds"]
        assert (row["base"], row["physics"], row["aug"]) == ("bce_dice", "arrival", "d4")
    root = ROOT / "study-ts3d" / plan["id"]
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
    def evaluate(part, model, days, micro):
        loader = c["batch_loader"](recent(data(part), days))
        while True:
            try:
                r = c["evaluate"](model, eval_batches(loader, micro), torch.device("cuda"))
                break
            except torch.cuda.OutOfMemoryError:
                if micro == 1:
                    raise
                micro //= 2
                print(f"Evaluation OOM retry {part} days={days} microbatch={micro}", flush=True)
            torch.cuda.empty_cache()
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
            install_dependencies(plan)
            folder.mkdir(exist_ok=True)
            elapsed = train(c, plan, row, data("train"), lambda m,d,b:evaluate("val",m,d,b), folder)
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
                        assert (record["run_id"],record["days"],record["split"]) == (rid,days,split)
                        assert all(record[k] == v for k,v in row.items())
                    else:
                        value = state["val"][days] if split == "val" else evaluate(split, model, days, state["microbatches"][days])
                        record = dict(**row, **value, params=sum(p.numel() for p in model.parameters()), task_score=value["score"], id=pid, split=split, days=days, epoch=state["epoch"],
                                      checkpoint_sha256=sha, selection_score=state["metric"], elapsed=elapsed,
                                      lane=lane, gpu=torch.cuda.get_device_name(),
                                      train_microbatch=state["microbatches"][days])
                        c["atomic_text"](path, json.dumps(record, allow_nan=False))
                    print("SAVED " + json.dumps(record, separators=(",",":"), allow_nan=False), flush=True)
            c["atomic_text"](done, json.dumps(dict(id=pid, run_id=rid, checkpoint_sha256=sha)))
            del state, model
    print("FINISHED", lane, flush=True)


if __name__ == "__main__":
    worker(*init())


