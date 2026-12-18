"""NRP A100 only. Barriers between AB, C and exploratory work."""
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import torch
import five_worker as fw
import worker_review as review
import five_models as fm
from five_common import DAYS, SEEDS, identity, read, encode
from group_folds_overnight import design,split
from queue_v2 import WORK,init
from window_worker import recent
from confirm_explore import Explore, exploration, diagnostics


def fingerprint(sd):
    h=hashlib.sha256()
    for key,x in sorted(sd.items()):
        h.update(str((key,tuple(x.shape),x.dtype)).encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main(c,p,manifest):
    gpu=torch.cuda.get_device_name()
    lane=int(os.environ["LANE"])
    assert __debug__ and "A100" in gpu and torch.cuda.device_count()==1 and 0<=lane<8
    assert p["id"]==p["plan_id"]==identity(p) and p["days"]==DAYS and p["seeds"]==SEEDS
    assert (c["T"],c["K"],c["BATCH"],c["EPOCHS"])==(10,5,4,40)
    train,dev=[dict(sorted(manifest[k].items())) for k in ("train","val")]
    assert design(train,dev,p["edges"])==(p["components"],p["folds"])
    assert sorted(dev)==p["dev"]
    root=Path("/results")/p["id"]
    for sub in ("results","weights","locks","runs"):
        (root/sub).mkdir(exist_ok=True,parents=True)
    cache={}
    def data(part):
        if part not in cache:
            if part=="short":
                folder=Path("/results/short5")
                for n,h in p["short_files"].items():
                    if fw.sha(folder/n)!=h: raise ValueError(n)
                m=read(folder/"manifest.json")
                assert len(m)==34 and set(m).isdisjoint(set(train)|set(dev)|set(manifest["test"]))
            else:
                folder=WORK
                m=dict(sorted({**train,**dev}.items())) if part=="master" else manifest[part]
            try:
                c["T"]=5 if part=="short" else 10
                cache[part]=c["GPUWindows"](c["Windows"](folder/"events",m))
            finally:
                c["T"]=10
            assert len(cache[part])==dict(master=492,train=419,val=73,test=121,short=74)[part]
        return cache[part]

    def evaluate(part,model,d):
        ds=data(part)
        out=c["evaluate"](model,c["batch_loader"](ds if part=="short" else recent(ds,d)),torch.device("cuda"))
        assert set(out["event_counts"])=={e for e,i in ds.rows}
        return out

    def folds(idx):
        g=split(train,p["folds"],idx) if idx>=0 else dict(fit=train,oof=dev)
        return [fw.subset(data("master"),g[k]) for k in ("fit","oof")]

    def run(row):
        rid,v,k,idx=row["run_id"],row["version"],row["kind"],row["fold"]
        phase=row["phase"]
        start=time.monotonic()
        info=dict(id=p["id"],row=row,lane=lane,gpu=gpu,torch=str(torch.__version__),
                  node=os.environ.get("NODE_NAME"),pod=os.environ.get("HOSTNAME"))
        if phase=="diag":
            src=read(root/"results"/(row["source"]+".json"))
            path=root/src["path"]
            assert fw.sha(path)==src["checkpoint_sha256"]
            model=fm.build(35,"center")
            model.load_state_dict(review.load(path,p["id"],row["source"])["model"])
            held=data("test") if idx==-2 else folds(idx)[1]
            output=diagnostics(c,model.cuda().eval(),held,DAYS)
            assert output["center"]==src["output"]["test" if idx==-2 else "oof"]
            return dict(info,output=output,elapsed=time.monotonic()-start)
        exp=phase=="E"
        torch.manual_seed(row["seed"])
        initial=Explore(k) if exp else fm.build(v,k)
        info.update(initial_sha256=fingerprint(initial.state_dict()),params=sum(q.numel() for q in initial.parameters()))
        del initial
        if phase in ("A","B"):
            folder=root/"runs"/rid
            folder.mkdir(exist_ok=True)
            review.make_model=lambda kind,c: fm.build(v,kind,c)
            elapsed=review.train(c,p,row,data("train"),lambda m,d:evaluate("val",m,d),folder)
            path=folder/"best.pt"
            best=review.load(path,p["id"],rid)
            final=review.load(folder/"last.pt",p["id"],rid)
            assert final["epoch"]==40 and len(final["history"])==40
            assert best["epoch"]==max((h for h in final["history"] if "metric" in h),key=lambda h:h["metric"])["epoch"]
            model=fm.build(v,k)
            model.load_state_dict(best["model"])
            model.cuda().eval()
            out=dict(val={str(d):best["val"][d]["event_counts"] for d in DAYS},
                     test={str(d):evaluate("test",model,d)["event_counts"] for d in DAYS},
                     short={"5":evaluate("short",model,5)["event_counts"]})
            info.update(epoch=best["epoch"],selection=best["metric"],final_sha256=fingerprint(final["model"]),
                        losses=[h["loss"] for h in final["history"]])
        else:
            fit,held=folds(idx)
            spec=dict(row,kind="center") if exp else row
            with exploration(fw,k,fit,held) if exp else nullcontext():
                model,h,losses,sizes,elapsed,_=fw.train(c,p,spec,fit,root,None)
                scores=fw.evaluate(c,p,spec,held,model,sizes)
            out={"val" if idx==-1 else "oof":scores[row["model"]]}
            path=root/"weights"/(rid+".pt")
            assert fw.sha(path)==h
            info.update(epoch=40,losses=losses,final_sha256=fingerprint(model.state_dict()))
            if hasattr(model,"beta"):
                info["beta"]=model.beta.detach().cpu().tolist()
        return dict(info,elapsed=elapsed,output=out,path=path.relative_to(root).as_posix(),
                    evaluated_sha256=fingerprint(model.state_dict()),checkpoint_sha256=fw.sha(path),
                    wall_seconds=time.monotonic()-start)

    for stage in ("AB","C","diag","E"):
        rows=[u for u in p["rows"] if u["phase"] in (("A","B") if stage=="AB" else (stage,))]
        print("STAGE",stage,len(rows),flush=True)
        cache.clear()
        torch.cuda.empty_cache()
        remaining={u["run_id"]:u for u in rows}
        while remaining:
            for rid,row in list(remaining.items()):
                done=root/"results"/(rid+".json")
                if not done.exists():
                    with (root/"locks"/(rid+".lock")).open("a") as lock:
                        try:
                            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        if not done.exists():
                            print("BEGIN",rid,gpu,flush=True)
                            pkt=run(row)
                            c["atomic_text"](done,json.dumps(pkt,separators=(",",":"),allow_nan=False))
                            print("PACK",encode(pkt),flush=True)
                            print("DONE",rid,round(pkt["elapsed"],1),flush=True)
                remaining.pop(rid)
            if remaining:
                if stage=="E":
                    break
                time.sleep(6)
    print("FINISHED",lane,flush=True)


if __name__=="__main__":
    main(*init())
