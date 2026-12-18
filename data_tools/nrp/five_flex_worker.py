"""Independent two-dimensional experiments on spare BF16 devices. Yield after atomic results."""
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


def run(c,p,manifest):
    assert __debug__ and p["id"]==p["plan_id"]==identity(p)=="7b3bc38c6c45fdaf"
    assert p["seeds"]==SEEDS and p["days"]==DAYS
    assert (c["T"],c["K"],c["BATCH"],c["EPOCHS"])==(10,5,4,40) and os.environ["PHASE"]=="val"
    lane=int(os.environ["LANE"])
    assert 0<=lane<8
    gpu=torch.cuda.get_device_name()
    assert gpu.replace(" ","-") in os.environ["FLEX_CARDS"].split(",")
    assert torch.cuda.get_device_capability()[0] in (8,9) and torch.cuda.is_bf16_supported()
    assert torch.cuda.get_device_properties(0).total_memory>=20*2**30
    flag=Path("/handover")/("lane"+str(lane))
    assert flag.read_text() in ("run","return")
    extra=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert extra==os.environ["FLEX_RUNNER_SHA256"]
    pool,dev=[dict(sorted(manifest[g].items())) for g in ("train","val")]
    assert design(pool,dev,p["edges"])==(p["components"],p["folds"]) and list(dev)==p["dev"]
    root=Path("/results")/p["id"]
    for d in ("locks","weights","results"):
        (root/d).mkdir(parents=True,exist_ok=True)
    queue=list(units(p))
    # Only models with no incoming or outgoing checkpoint dependencies.
    eligible={12,24,27,30,32,33}
    choices=[r for r in queue if r["version"] in eligible]
    assert len(choices)==660 and all(r["parent"] is None for r in choices)
    assert {r["run_id"] for r in choices}.isdisjoint(r["parent"] for r in queue)
    families=[12,27,32,33,24,30]
    choices.sort(key=lambda r:(families.index(r["version"]), (r["fold"]+6)%6, r["seed"]))
    # Prefer the entire matched family of a given fold and seed in one lane.
    preferred=lambda r: (r["seed"]-1001+r["fold"]*5)%8==lane
    choices.sort(key=lambda r:not preferred(r))
    print("READY",lane,len(choices),gpu,extra,flush=True)
    master=None
    previous=None
    for row in choices:
        if flag.read_text()=="return":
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
            trace=root/"device_history"
            trace.mkdir(exist_ok=True)
            record=trace/(runid+".json")
            path=root/"weights"/(runid+".pt")
            history=json.loads(record.read_text()) if record.exists() else []
            history.append(dict(gpu=gpu,lane=lane,checkpoint=path.exists(),pod=os.environ["HOSTNAME"]))
            c["atomic_text"](record,json.dumps(history))
            print("DEVICE",runid,history[-1],flush=True)
            model,h,losses,sizes,t,init_h=train(c,p,row,current,root,None)
            scores=evaluate(c,p,row,held,model,sizes)
            del model
            packet=dict(id=p["id"],row=row,sha256=h,initial=init_h,history=losses,sizes=sizes,
                        lane=lane,elapsed=t,gpu=gpu,output=scores,flex_runner=extra,devices=history)
            c["atomic_text"](done,json.dumps(packet,separators=(",",":"),allow_nan=False))
            print("PACK "+encode(packet),flush=True)
            print("DONE",runid,round(t,1),flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    print("FINISHED",lane,flush=True)


if __name__=="__main__":
    run(*init())
