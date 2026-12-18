"""Disjoint, resumable one-GPU workers for the follow-up TS-SatFire study."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import torch

from train_v2 import train, make_model
from unified_worker import colab_definitions


ROOT = Path("/workspace")
WORK = ROOT/"study-v2"
HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def init():
    if (WORK/"VERIFIED").read_text() != "5a82f9b8593eefaeb460b2b8123221fd0a51b27b730e8cbe8f273fb3a0bad6f2":
        raise ValueError("Incomplete restore")
    plan=read(HERE/"plan.json")
    for name,digest in plan["files"].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Code changed: "+name)
    manifest=read(ROOT/"inbox/manifest.json")
    c=colab_definitions(HERE/"unified_wildfire_a100.ipynb")
    original=dict(version=1,manifest=manifest,batch=c["BATCH"],epochs=c["EPOCHS"],window=c["T"],horizon=c["K"])
    if hashlib.sha256(json.dumps(original,sort_keys=True).encode()).hexdigest()!=plan["original"]:
        raise ValueError("Original manifest, horizon, batch or epochs changed")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native BF16 required")
    print("GPU",torch.cuda.get_device_name(),torch.__version__,plan["plan_id"],flush=True)
    return c, plan, manifest


def workers(c,plan,manifest):
    import fcntl
    out=WORK/plan["plan_id"]
    out.mkdir(exist_ok=True)
    for d in ["runs","locks","validation","records"]:
        (out/d).mkdir(exist_ok=True)
    testing=os.getenv("PHASE")=="test"
    key="records" if testing else "validation"
    if testing:
        selection=read(HERE/"selection.json")
        assert selection["plan_id"]==plan["plan_id"]
        todo=[r for r in plan["rows"] if r["run_id"] in selection["selected"]]
        assert len(todo)==len(selection["selected"])
    else:
        todo=plan["rows"]
    dataset=lambda group:c["GPUWindows"](c["Windows"](WORK/"events",manifest[group]))
    cache=None
    total=0
    for row in todo:
        rid=row["run_id"]
        path=out/key/(rid+".json")
        folder=out/"runs"/rid
        if path.exists():
            continue
        with (out/"locks"/(rid+".lock")).open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists():
                continue
            print("BEGIN",rid,flush=True)
            if cache is None:
                if testing:
                    cache=c["batch_loader"](dataset("test"))
                else:
                    cache=(dataset("train"),c["batch_loader"](dataset("val")))
                print("CACHE_READY",key,flush=True)
            if testing:
                from main_holdout import score
                result=read(out/"validation"/(rid+".json"))
                state=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
                assert state["run_id"]==rid and state["protocol"]==plan["plan_id"]==result["plan_id"]
                assert state["epoch"]==result["epoch"] and state["metrics"]["score"]==result["score"]
                model=make_model(c,row["kind"])
                model.load_state_dict(state["model"])
                geometry=read(HERE/"holdout_grid_areas.json")
                expected={k:len(v) for k,v in manifest["test"].items()}
                assert len(expected)==12 and sum(expected.values())==121 and geometry.keys()==expected.keys()
                areas={e:torch.tensor(g["row_area_ha"],dtype=torch.float64,device="cuda") for e,g in geometry.items()}
                result["events"]=score(c,model.cuda().eval(),cache,areas,expected,torch.device("cuda"))
                result["test_gpu"]=torch.cuda.get_device_name()
                del model,state
            else:
                result=train(c,row,*cache,folder,plan["plan_id"])
                result.update(row,plan_id=plan["plan_id"])
            encoded=json.dumps(result,allow_nan=False,separators=(",",":"))
            c["atomic_text"](path,encoded)
            print("RESULT",key,encoded,flush=True)
            total+=1
    print("FINISHED",key,total,flush=True)


if __name__=="__main__":
    c,plan,manifest=init()
    proc=None
    try:
        if os.getenv("PHASE")!="test":
            try:
                proc=subprocess.Popen(["nvidia-smi","--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits","-l","15"])
            except OSError:
                pass
        workers(c,plan,manifest)
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait()
