"""Supplementary queue for independent TS3D only, with full original train/eval functions."""
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil

import torch

from five_common import DAYS,SEEDS,encode,identity,units
from five_worker import subset,train,evaluate
from queue_v2 import init,WORK
from group_folds_overnight import split,design
from worker_ts3d import install_dependencies


def run(c,p,manifest):
    assert __debug__ and p["id"]==p["plan_id"]==identity(p)=="7b3bc38c6c45fdaf"
    assert p["seeds"]==SEEDS and p["days"]==DAYS
    assert (c["T"],c["K"],c["BATCH"],c["EPOCHS"])==(10,5,4,40) and os.environ["PHASE"]=="val"
    lane=int(os.environ["LANE"])
    assert lane in (6,7)
    gpu=torch.cuda.get_device_name()
    assert gpu in ("NVIDIA A40","NVIDIA L40","NVIDIA L40S","NVIDIA RTX A6000")
    assert torch.cuda.get_device_properties(0).total_memory>=40*2**30
    extra=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert extra==os.environ["TS_RUNNER_SHA256"]
    pool,dev=[dict(sorted(manifest[g].items())) for g in ("train","val")]
    assert design(pool,dev,p["edges"])==(p["components"],p["folds"]) and list(dev)==p["dev"]
    root=Path("/results")/p["id"]
    for d in ("locks","weights","results"):
        (root/d).mkdir(parents=True,exist_ok=True)
    queue=list(units(p))
    choices=[r for r in queue if r["version"]=="ts3d"]
    assert len(choices)==120 and all(r["parent"] is None for r in choices)
    print("READY",lane,len(choices),gpu,extra,flush=True)
    master=None
    previous=None
    for row in choices:
        seen=set()
        for r in queue[:45]:
            f=root/"results"/(r["run_id"]+".json")
            if f.is_file():
                seen.add(json.loads(f.read_text())["lane"])
        if len(seen)>=4:
            print("RETURN_TO_A100",lane,flush=True)
            break
        runid=row["run_id"]
        done=root/"results"/(runid+".json")
        if done.exists():
            continue
        with (root/"locks"/(runid+".lock")).open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if done.exists():
                continue
            assert shutil.disk_usage(root).free>2*2**30
            print("BEGIN",runid,flush=True)
            if master is None:
                install_dependencies(p)
                master=c["GPUWindows"](c["Windows"](WORK/"events",dict(sorted({**pool,**dev}.items()))))
                assert len(master)==492
                print("CACHE_READY",lane,len(master),flush=True)
            idx=row["fold"]
            if previous!=idx:
                current,held=None,None
                g=split(pool,p["folds"],idx) if idx>=0 else dict(fit=pool,oof=dev)
                assert set(g["fit"]).isdisjoint(g["oof"])
                current,held=subset(master,g["fit"]),subset(master,g["oof"])
                previous=idx
            model,h,losses,sizes,t,init_h=train(c,p,row,current,root,None)
            scores=evaluate(c,p,row,held,model,sizes)
            del model
            packet=dict(id=p["id"],row=row,sha256=h,initial=init_h,history=losses,sizes=sizes,
                        lane=lane,elapsed=t,gpu=gpu,output=scores,ts_runner=extra)
            c["atomic_text"](done,json.dumps(packet,separators=(",",":"),allow_nan=False))
            print("PACK "+encode(packet),flush=True)
            print("DONE",runid,round(t,1),flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    print("FINISHED",lane,flush=True)


if __name__=="__main__":
    run(*init())
