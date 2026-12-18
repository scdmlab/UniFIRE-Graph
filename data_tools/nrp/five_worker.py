"""Five fresh paired seeds. Only train-pool and original development events."""
import copy
import fcntl
import gc
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from five_common import DAYS,SEEDS,encode,identity,read,units,targets
from queue_v2 import WORK, init
from window_worker import recent
from train_v2 import _d4
from group_folds_overnight import design,split
from five_models import build,optimizer,begin_epoch,train_loss,short_reference,calibrate,recipe
import worker_ts3d as ts


def sha(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def subset(master, group):
    ordered=[(e,t) for e in sorted(group) for t in group[e]]
    lookup={pair:i for i,pair in enumerate(master.rows)}
    indices=[lookup[pair] for pair in ordered]
    assert [master.rows[i] for i in indices]==ordered and len(set(indices))==len(ordered)
    obj=copy.copy(master)
    obj.rows=ordered
    for k in ("frame_ids","static_ids","targets"):
        setattr(obj,k,getattr(master,k)[indices])
    return obj


def get_weight(path,pid,run,epoch=None):
    z=torch.load(path,map_location="cpu",weights_only=True)
    assert z["protocol"]==pid and z["run_id"]==run and len(z["history"])==z["epoch"]
    if epoch is not None:
        assert z["epoch"]==epoch
    return z


def train(c,p,row,data,root,src):
    v,k=row["version"],row["kind"]
    spec=recipe(v,k)
    run,seed,epochs=row["run_id"],row["seed"],row["epochs"]
    assert epochs==spec["epochs"] and epochs>0
    path=root/"weights"/(run+".pt")
    start=time.monotonic()
    initial=None
    if src:
        parent=root/"weights"/(row["parent"]+".pt")
        assert sha(parent)==src["sha256"]
        initial=get_weight(parent,p["id"],row["parent"],src["row"]["epochs"])["model"]
    torch.manual_seed(seed)
    model=build(v,k,c,initial).cuda()
    del initial
    opt=optimizer(v,k,model)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    sizes={d:4 for d in DAYS}
    history=[]
    prev=0.
    link=src["sha256"] if src else None
    if path.exists():
        state=get_weight(path,p["id"],run)
        assert state["initial"]==link
        model.load_state_dict(state["model"],strict=True)
        history,prev,sizes=state["history"],state["elapsed"],state["sizes"]
        if state["epoch"]<epochs:
            opt.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["scheduler"])
        del state
        print("RESUME",run,len(history),flush=True)
    buffers=ts.tracked_buffers(model) if v=="ts3d" else []
    for ep in range(len(history)+1,epochs+1):
        rngkey=seed*1000+ep
        torch.manual_seed(rngkey)
        loader=c["batch_loader"](data,torch.Generator().manual_seed(rngkey))
        lengths=p["schedule"]*(len(loader)//7)
        assert len(lengths)==len(loader) and len(loader)==(105 if row["fold"]==-1 else 63)
        random.Random(rngkey).shuffle(lengths)
        rng=random.Random(rngkey)
        begin_epoch(v,k,model,ep)
        total=0.
        for length,batch in zip(lengths,loader):
            inputs=batch[:-1]
            if spec["aug"]=="d4":
                inputs=_d4(inputs,rng.randrange(8))
            x,terrain,y,valid,future,fv=inputs
            if v!=2:
                x=x[:,-length:].contiguous()
            if v=="ts3d":
                total+=ts.step(model,opt,(x,terrain,y,valid,future,fv),dict(spec,run_id=run),ep,sizes,buffers)
                continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=model(x,terrain)
                short=short_reference(v,k,model,x,terrain)
            loss=train_loss(v,k,logits,y,valid,future,fv,ep,short)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=loss.detach()
        schedule.step()
        value=float(total)/len(loader)
        if not math.isfinite(value):
            raise FloatingPointError(run)
        history.append(value)
        elapsed=prev+time.monotonic()-start
        if ep%8==0 or ep==epochs:
            item=dict(protocol=p["id"],run_id=run,epoch=ep,model=model.state_dict(),sizes=sizes,
                      initial=link,elapsed=elapsed,history=history)
            if ep!=epochs:
                item.update(optimizer=opt.state_dict(),scheduler=schedule.state_dict())
            c["save_pt"](path,item)
            del item
        if ep==1 or ep%8==0 or ep==epochs:
            print("EPOCH",run,f"{ep}/{epochs}",round(value,6),round(elapsed,1),flush=True)
    assert len(history)==epochs
    return model.eval(),sha(path),history,sizes,prev+time.monotonic()-start,link


@torch.inference_mode()
def evaluate(c,p,row,data,model,sizes):
    output={}
    targets_for_run=targets(p,row)
    if not targets_for_run:
        return output
    expected={e for e,t in data.rows}
    assert len(expected)==(7 if row["fold"]==-1 else 8)
    for d in DAYS:
        groups={a:{} for a in targets_for_run}
        loader=c["batch_loader"](recent(data,d))
        if row["version"]=="ts3d":
            loader=ts.eval_batches(loader,sizes[d])
        for x,s,y,valid,_,__,names in loader:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=model(x,s)
            assert z.shape==y.shape
            for a,g in groups.items():
                if a==row["model"]:
                    pred=z
                else:
                    v,k=a.split(".")
                    pred=calibrate(int(v[1:]),k,z.clone())
                if not torch.isfinite(pred).all():
                    raise FloatingPointError(f"Non-finite output {a}")
                counts=c["counts"](pred,y,valid).cpu().numpy()
                for e,q in zip(names,counts):
                    g[e]=g.get(e,0)+q
        for a,g in groups.items():
            assert set(g)==expected
            for e,q in g.items():
                assert (q[:,0]+q[:,2]).tolist()==p["truth"][e][0]
                assert (q.sum(-1)<=np.array(p["truth"][e][1])).all()
            output.setdefault(a,{})[str(d)]={e:q.tolist() for e,q in g.items()}
    return output


def run(c,p,manifest):
    assert __debug__ and p["id"]==p["plan_id"]==identity(p)
    assert p["seeds"]==SEEDS and p["days"]==DAYS
    assert os.environ["PHASE"]=="val" and "A100" in torch.cuda.get_device_name()
    lane=int(os.environ["LANE"])
    assert 0<=lane<8 and (c["T"],c["K"],c["BATCH"],c["EPOCHS"])==(10,5,4,40)
    trainpool,dev=[dict(sorted(manifest[g].items())) for g in ("train","val")]
    folds=p["folds"]
    assert design(trainpool,dev,p["edges"])==(p["components"],folds)
    assert list(dev)==p["dev"]
    root=Path("/results")/p["id"]
    for d in ("locks","weights","results"):
        (root/d).mkdir(parents=True,exist_ok=True)
    queue={u["run_id"]:u for u in units(p)}
    completed={f.stem for f in (root/"results").glob("*.json")}
    assert completed<=queue.keys()
    print("READY",lane,len(queue),len(completed),shutil.disk_usage(root).free,flush=True)
    master=None
    previous=None
    skipped=set()
    while True:
        obtained=False
        for runid,row in queue.items():
            if runid in completed or runid in skipped:
                continue
            done=root/"results"/(runid+".json")
            if done.exists():
                completed.add(runid)
                continue
            parent=row["parent"]
            if parent and not (root/"results"/(parent+".json")).exists():
                continue
            with (root/"locks"/(runid+".lock")).open("a") as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if done.exists():
                    completed.add(runid)
                    continue
                print("BEGIN",runid,flush=True)
                if shutil.disk_usage(root).free<2*2**30:
                    raise RuntimeError("Low storage, no existing files removed")
                if row["version"]=="ts3d" or row["kind"]=="swinunetr":
                    ts.install_dependencies(p)
                idx=row["fold"]
                if master is None:
                    master=c["GPUWindows"](c["Windows"](WORK/"events",dict(sorted({**trainpool,**dev}.items()))))
                    assert len(master)==492
                    print("CACHE_READY",lane,len(master),flush=True)
                if previous!=idx:
                    current=held=None
                    g=split(trainpool,folds,idx) if idx>=0 else dict(fit=trainpool,oof=dev)
                    assert set(g["fit"]).isdisjoint(g["oof"])
                    current,held=subset(master,g["fit"]),subset(master,g["oof"])
                    previous=idx
                src=read(root/"results"/(parent+".json")) if parent else None
                if src:
                    assert src["row"]==queue[parent] and src["id"]==p["id"]
                    assert src["row"]["seed"]==row["seed"] and src["row"]["fold"]==idx
                try:
                    model,h,losses,sizes,t,init_h=train(c,p,row,current,root,src)
                    scores=evaluate(c,p,row,held,model,sizes)
                    del model
                except (FloatingPointError,torch.cuda.OutOfMemoryError) as exc:
                    print("INCOMPLETE",runid,type(exc).__name__,str(exc)[:220],flush=True)
                    skipped.add(runid)
                    continue
                packet=dict(id=p["id"],row=row,sha256=h,initial=init_h,history=losses,sizes=sizes,
                            lane=lane,elapsed=t,gpu=torch.cuda.get_device_name(),output=scores)
                c["atomic_text"](done,json.dumps(packet,separators=(",",":"),allow_nan=False))
                print("PACK "+encode(packet),flush=True)
                print("DONE",runid,round(t,1),flush=True)
                completed.add(runid)
                obtained=True
                if row["version"]=="ts3d" or row["kind"]=="swinunetr":
                    gc.collect()
                    torch.cuda.empty_cache()
        if not obtained:
            break
    print("FINISHED",lane,"skipped",sorted(skipped),flush=True)


if __name__=="__main__":
    run(*init())
