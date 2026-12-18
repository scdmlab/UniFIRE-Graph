"""Four single-device lanes with checkpoint-safe A100 handoff on the study PVC."""
import fcntl
import hashlib
import json
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import train_v2
from unified_worker import colab_definitions


HERE=Path(__file__).resolve().parent
ROOT=Path("/workspace")
DATA=ROOT/"study-v2"


def load(path):
    return json.loads(path.read_text())


def init():
    if (DATA/"VERIFIED").read_text()!="5a82f9b8593eefaeb460b2b8123221fd0a51b27b730e8cbe8f273fb3a0bad6f2":
        raise ValueError("Unverified event data")
    plan=load(HERE/"plan.json")
    for name,digest in plan["hashes"].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Unexpected source "+name)
    c=colab_definitions(HERE/"unified_wildfire_a100.ipynb")
    manifest=load(ROOT/"inbox/manifest.json")
    settings=dict(version=1,manifest=manifest,batch=c["BATCH"],epochs=c["EPOCHS"],window=c["T"],horizon=c["K"])
    if hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()!=plan["original"]:
        raise ValueError("Split or settings changed")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 CUDA required")
    return plan,c,manifest


def make_model(c,kind):
    if kind.startswith("prop_"):
        from propagate_v3 import PropagationNet
        return PropagationNet(kind[5:])
    if kind.startswith("refine_"):
        from refine_v3 import Refinement
        return Refinement(kind[7:])
    if kind.startswith("flux_"):
        from flux_v3 import FluxNet
        return FluxNet(kind[5:])
    if kind.startswith("directed_"):
        from directed_v3 import DirectedNet
        return DirectedNet(kind[9:])
    if kind.startswith("memory_"):
        from memory_v3 import MemoryGraph
        return MemoryGraph(kind[7:])
    if kind.startswith("persist_"):
        from persistence_v3 import PersistenceGraph
        return PersistenceGraph(kind[8:])
    if kind.startswith("scale_"):
        from scale_v3 import ScaleGraph
        return ScaleGraph(kind[6:])
    if kind.startswith("advance_"):
        from advance_v3 import AdvanceGraph
        return AdvanceGraph(kind[8:])
    if kind.startswith("lag_"):
        from lag_v3 import LagGraph
        return LagGraph(kind[4:])
    if kind.startswith("routes_"):
        from routes_v3 import TaskRoutes
        return TaskRoutes(kind[7:])
    if kind.startswith("guard_"):
        from guard_v3 import OneWayRoutes
        return OneWayRoutes(kind[6:])
    if kind.startswith("asym_"):
        from asymmetric_v3 import AsymmetricRoutes
        return AsymmetricRoutes(kind[5:])
    raise ValueError(kind)


class Transfer(Exception):
    pass


@contextmanager
def claim(path):
    # Directory creation is exclusive on the shared filesystem, including
    # between a VM-based device worker and a native CUDA container.
    try:
        path.mkdir()
    except FileExistsError:
        yield False
        return
    try:
        yield True
    finally:
        path.rmdir()


def run(plan,c,manifest):
    slot=int(os.environ["LANE"])
    assert 0<=slot<4
    primary=os.environ["POOL"]=="a100"
    live=os.environ["PHASE"]
    assert live in ("val","test")
    pid=plan["id"]
    base=ROOT/"study-v3"/pid
    for d in ("val","test","locks","runs"):
        (base/d).mkdir(exist_ok=True,parents=True)
    rows=plan["rows"]
    if live=="test":
        locked=load(HERE/"selection.json")
        assert locked["id"]==pid
        rows=[r for r in rows if r["run_id"] in locked["ids"]]
        assert len(rows)==len(locked["ids"])
    print("GPU",torch.cuda.get_device_name(),"PLAN",pid,"LANE",slot,live,flush=True)
    flag=base/"locks"/f"{live}-{slot}.a100"
    if primary:
        flag.touch()
    def yield_now():
        return not primary and flag.exists()
    slotfile=(base/"locks"/f"{live}-{slot}.lane").open("a")
    if yield_now():
        return
    # Primary requests win after the current checkpoint. No concurrent training
    # is permitted for the same lane or the same configuration.
    start=time.monotonic()
    while True:
        try:
            fcntl.flock(slotfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if yield_now() or not primary:
                return
            if time.monotonic()-start>150:
                raise TimeoutError("Previous lane has not released the device lock")
            time.sleep(1)
    lane_dir=base/"locks"/f"{live}-{slot}.owned"
    while True:
        with claim(lane_dir) as obtained:
            if obtained:
                return process(c,manifest,base,pid,rows,slot,live,yield_now)
        if not primary:
            return
        if time.monotonic()-start>180:
            raise TimeoutError("Unreleased lane directory")
        time.sleep(1)


def process(c,manifest,base,pid,rows,slot,live,yield_now):
    cached=None
    n=0
    def dataset(group):
        return c["GPUWindows"](c["Windows"](DATA/"events",manifest[group]))
    train_v2.make_model=make_model
    save=c["save_pt"]
    def handoff(path,state):
        save(path,state)
        if path.name=="last.pt" and yield_now():
            raise Transfer
    c["save_pt"]=handoff
    for row in rows:
        if yield_now():
            return
        rid=row["run_id"]
        dest=base/live/(rid+".json")
        folder=base/"runs"/rid
        if dest.exists():
            continue
        with claim(base/"locks"/(live+"-"+rid+".owned")) as obtained, (base/"locks"/(rid+".lock")).open("a") as lock:
            if not obtained:
                continue
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if dest.exists():
                continue
            print("BEGIN",rid,flush=True)
            if cached is None:
                if live=="test":
                    cached=c["batch_loader"](dataset("test"))
                else:
                    tr=dataset("train")
                    if yield_now():
                        return
                    cached=tr,c["batch_loader"](dataset("val"))
                print("CACHE_READY",live,flush=True)
            if yield_now():
                return
            if live=="val":
                try:
                    result=train_v2.train(c,row,*cached,folder,pid)
                except Transfer:
                    print("HANDOFF",slot,rid,flush=True)
                    return
                result.update(**row,id=pid,parameters=sum(t.numel() for t in make_model(c,row["kind"]).parameters()))
            else:
                state=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
                assert state["protocol"]==pid and state["run_id"]==rid
                model=make_model(c,row["kind"])
                model.load_state_dict(state["model"])
                metrics=c["evaluate"](model.cuda(),cached,torch.device("cuda"))
                result=dict(**row,id=pid,epoch=state["epoch"],**metrics)
                del model,state
            assert set(result["event_counts"])==set(manifest[live])
            result.update(split=live,gpu=torch.cuda.get_device_name(),lane=slot)
            txt=json.dumps(result,separators=(",",":"),allow_nan=False)
            c["atomic_text"](dest,txt)
            print("SAVED "+txt,flush=True)
            n+=1
    print("FINISHED",live,n,flush=True)


if __name__=="__main__":
    p,c,m=init()
    sampler=None
    try:
        try:
            sampler=subprocess.Popen(["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits","-l","25"])
        except OSError:
            pass
        run(p,c,m)
    finally:
        if sampler is not None:
            sampler.terminate()
            sampler.wait()
