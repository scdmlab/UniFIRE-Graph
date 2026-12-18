"""Paired temporal ablation. Keep V2's initialization and calendar anchors."""
import copy
import json
import os
import subprocess
from pathlib import Path

import torch
from torch.nn import functional as F

import train_v2
from graph_v2 import GraphV2
from queue_v2 import ROOT, WORK, init


class HistoryV2(GraphV2):
    """Only the most recent L observations enter any temporal calculation."""
    def __init__(self, days, arm):
        if days not in (1, 2, 3, 5, 8, 10) or arm not in ("plain", "graph"):
            raise ValueError((days, arm))
        super().__init__("v2_" + arm)
        self.days = days

    def forward(self, image, terrain):
        if image.ndim != 5 or image.shape[1:3] != (self.days, 8):
            raise ValueError("Window length or band count mismatch")
        if terrain.shape != (image.shape[0], 3, *image.shape[-2:]):
            raise ValueError("Unaligned terrain")
        latest = image[:, -1]
        peak, mean = image.amax(1), image.mean(1)
        change = latest - mean
        # Missing day slots are constant zero ONLY in the stack fed to the
        # first convolution. Keep all relative lag positions and initial
        # weights identical to the 10-day model for the same seed.
        stack = image.flatten(1, 2)
        if self.days < 10:
            stack = F.pad(stack, (0, 0, 0, 0, (10 - self.days) * 8, 0))
        h1 = self.stem(torch.cat((stack, terrain, peak, mean), 1))
        h2 = self.half_scale(F.avg_pool2d(h1, 2))
        h4 = self.graph4(self.quarter(F.avg_pool2d(h2, 2)), terrain)
        h8 = self.graph8(self.eighth(F.avg_pool2d(h4, 2)), terrain)
        d4 = self.decode4(self._fuse(h8, h4))
        d2 = self.decode2(self._fuse(d4, h2))
        shared = self.decode1(self._fuse(d2, h1))
        af = self.af(torch.cat((shared, latest, change), 1))
        ba = self.ba(torch.cat((shared, peak, mean), 1))
        growth = self.front(self.front_features(torch.cat((shared, change), 1)))
        return torch.cat((af, ba, growth), 1)


def model_for(c, kind):
    name, arm = kind.split("_")
    return HistoryV2(int(name.removeprefix("win")), arm)


def recent(cache, days):
    # The immutable full cache is reused across runs. Only these frame IDs
    # are gathered by GPUWindows.batch, including at validation and test.
    assert cache.frame_ids.shape == (len(cache.rows), 10)
    assert 1 <= days <= 10
    view = copy.copy(cache)
    view.frame_ids = cache.frame_ids[:, -days:].contiguous()
    return view


def worker(c, plan, manifest):
    import fcntl
    pid = plan["id"]
    assert pid == plan["plan_id"]
    assert (c["T"], c["K"], c["BATCH"], c["EPOCHS"]) == (10, 5, 4, 40)
    assert plan["test_ids"] == [r["run_id"] for r in plan["rows"]]
    slot = int(os.environ["LANE"])
    assert 0 <= slot < 4
    root = ROOT / "study-windows" / pid
    for part in ("runs", "locks", "val", "test"):
        (root / part).mkdir(parents=True, exist_ok=True)
    print("PLAN", pid, "LANE", slot, flush=True)
    train_v2.make_model = model_for
    cache = {}

    def data(split, days):
        if split not in cache:
            windows = c["Windows"](WORK / "events", manifest[split])
            expected = {"train": (40, 419), "val": (7, 73), "test": (12, 121)}
            assert (len(manifest[split]), len(windows)) == expected[split]
            cache[split] = c["GPUWindows"](windows)
            print("CACHE_READY", split, len(windows), flush=True)
        return recent(cache[split], days)

    def store(split, path, result):
        assert set(result["event_counts"]) == set(manifest[split])
        result.update(row, split=split, id=pid, lane=slot, gpu=torch.cuda.get_device_name())
        encoded = json.dumps(result, separators=(",", ":"), allow_nan=False)
        c["atomic_text"](path, encoded)
        print("SAVED " + encoded, flush=True)

    for row in plan["rows"]:
        rid, days = row["run_id"], row["days"]
        assert row["kind"].startswith(f"win{days:02d}_")
        folder = root / "runs" / rid
        val, test = (root / split / (rid + ".json") for split in ("val", "test"))
        if test.exists():
            continue
        # All lanes use the same native RWX volume. Kernel locks are
        # automatically released after a preemption, unlike lock directories.
        with (root / "locks" / (rid + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if test.exists():
                continue
            print("BEGIN", rid, flush=True)
            if not val.exists():
                metrics = train_v2.train(c, row, data("train", days),
                                         c["batch_loader"](data("val", days)), folder, pid)
                store("val", val, metrics)
            selected = json.loads(val.read_text())
            state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
            assert state["protocol"] == selected["id"] == pid
            assert state["run_id"] == selected["run_id"] == rid
            assert state["epoch"] == selected["epoch"] and state["metrics"]["score"] == selected["score"]
            # Each precommitted run is evaluated once, after checkpoint
            # selection. The training function never has access to test data.
            model = model_for(c, row["kind"])
            model.load_state_dict(state["model"])
            with torch.no_grad():
                result = c["evaluate"](model.cuda(), c["batch_loader"](data("test", days)),
                                       torch.device("cuda"))
            result["epoch"] = state["epoch"]
            store("test", test, result)
            del state, model
    print("FINISHED", slot, flush=True)


if __name__ == "__main__":
    config, protocol, splits = init()
    sampler = None
    try:
        try:
            sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                        "--format=csv,noheader,nounits", "-l", "30"])
        except OSError:
            pass
        worker(config, protocol, splits)
    finally:
        if sampler is not None:
            sampler.terminate()
            sampler.wait()
