"""Train-only grouped validation. Bundled with a pinned training routine."""
import fcntl
import hashlib
import json
import math
import os

import torch

from queue_v2 import ROOT, WORK, init
from window_worker import recent
from folds_overnight import make_folds, validate_folds
from fold_train import Universal, train, digest, load


def partition(train, folds, idx):
    """Preserve original manifest order for both parts of an event split."""
    held=set(folds[idx])
    fit={k:v for k,v in train.items() if k not in held}
    out={k:v for k,v in train.items() if k in held}
    assert set(fit).isdisjoint(out) and set(out)==held
    assert len(fit)==32 and len(out)==8 and sum(map(len,fit.values())) in (335,336)
    return fit,out


def fingerprint(group):
    # List representation pins event order AND ordered anchor dates.
    return hashlib.sha256(json.dumps(list(group.items()),separators=(",",":")).encode()).hexdigest()


def worker(c,plan,manifest):
    assert os.environ["PHASE"]=="val" and "A100" in torch.cuda.get_device_name()
    assert (c["T"],c["K"],c["BATCH"],c["EPOCHS"])==(10,5,4,40)
    assert plan["id"]==plan["plan_id"]
    lane=int(os.environ["LANE"])
    assert 0<=lane<plan["lanes"]<=8
    pool,dev=(dict(sorted(manifest[k].items())) for k in ("train","val"))
    folds=plan["folds"]
    assert make_folds(pool)==folds
    validate_folds(pool,dev,folds)
    root=ROOT/f"study-v{plan['version']}"/plan["id"]
    for sub in ("runs","locks","val","oof"):
        (root/sub).mkdir(parents=True,exist_ok=True)

    def data(group):
        windows=c["Windows"](WORK/"events",group)
        gpu=c["GPUWindows"](windows)
        assert gpu.rows==[(e,t) for e,ts in group.items() for t in ts]
        return gpu

    @torch.no_grad()
    def evaluate(windows,events,model,d):
        result=c["evaluate"](model,c["batch_loader"](recent(windows,d)),torch.device("cuda"))
        assert set(result["event_counts"])==set(events)
        assert all(math.isfinite(x) for x in [result["score"],*result["iou"]])
        return result

    fit_cache=dev_cache=out_cache=None
    previous=None
    for row in plan["rows"]:
        rid,idx=row["run_id"],row["fold"]
        folder=root/"runs"/rid
        done=folder/"val_completed.json"
        if done.exists():
            continue
        with (root/"locks"/(rid+".lock")).open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if done.exists():
                continue
            print("BEGIN",rid,flush=True)
            fit,out=partition(pool,folds,idx)
            hashes={k:fingerprint(group) for k,group in [("fit",fit),("val",dev),("oof",out)]}
            assert hashes==plan["ordered_groups"][idx]
            folder.mkdir(exist_ok=True)
            if dev_cache is None:
                dev_cache=data(dev)
            if previous!=idx:
                fit_cache=out_cache=None
                fit_cache=data(fit)
                previous=idx
                print("CACHE_READY",idx,len(fit_cache),len(dev_cache),flush=True)
            # Selection uses only the existing seven development fires.
            elapsed=train(c,plan,row,fit_cache,lambda m,d:evaluate(dev_cache,dev,m,d),folder)
            state=load(folder/"best.pt",plan["id"],rid)
            sha=digest(folder/"best.pt")
            model=Universal(row["kind"])
            model.load_state_dict(state["model"],strict=True)
            model.cuda().eval()
            # The eight other training events do not participate in any
            # updates, early stopping, or checkpoint selection for this row.
            if out_cache is None:
                out_cache=data(out)
            for split in ("val","oof"):
                for d in plan["days"]:
                    path=root/split/f"{rid}_{d:02d}.json"
                    if path.exists():
                        record=json.loads(path.read_text())
                        assert record["id"]==plan["id"] and record["checkpoint_sha256"]==sha
                        assert record["days"]==d and record["split"]==split and record["run_id"]==rid
                    else:
                        value=state["val"][d] if split=="val" else evaluate(out_cache,out,model,d)
                        record=dict(**row,**value,id=plan["id"],days=d,split=split,
                                    checkpoint_sha256=sha,epoch=state["epoch"],ordered_groups=hashes,
                                    selection_score=state["metric"],elapsed=elapsed,
                                    lane=lane,gpu=torch.cuda.get_device_name())
                        c["atomic_text"](path,json.dumps(record,allow_nan=False))
                    print("SAVED "+json.dumps(record,separators=(",",":"),allow_nan=False),flush=True)
            c["atomic_text"](done,json.dumps(dict(id=plan["id"],run_id=rid,checkpoint_sha256=sha)))
            del state,model
    print("FINISHED",lane,flush=True)


if __name__=="__main__":
    worker(*init())
