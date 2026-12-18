"""Reuse each frozen V9 forward pass for every predeclared validation-only rule."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from queue_v2 import ROOT, WORK, init
from window_worker import recent
from support_v10 import adjust, Focus


@torch.no_grad()
def run(c,p,m):
    phase=os.environ["PHASE"]
    assert phase in ("val","test")
    seed=p["seeds"][int(os.environ["LANE"])]
    info=p["initial"][str(seed)]
    best=ROOT/"study-v9"/p["reference"]/"runs"/info["run_id"]/"best.pt"
    assert hashlib.sha256(best.read_bytes()).hexdigest()==info["sha256"]
    ck=torch.load(best,map_location="cpu",weights_only=True)
    assert (ck["protocol"], ck["run_id"])==(p["reference"],info["run_id"])
    model=Focus("focus")
    model.load_state_dict(ck["model"])
    model.cuda().eval()
    modes=p["modes"]
    if phase=="test":
        lock=json.loads(Path("/study/selection.json").read_text())
        assert lock["id"]==p["id"] and lock["initial"]==p["initial"] and lock["kind"] in modes
        modes=["raw",lock["kind"]]
    print("GPU",torch.cuda.get_device_name(),torch.__version__,flush=True)
    data=c["GPUWindows"](c["Windows"](WORK/"events",m[phase]))
    path=ROOT/"study-v10"/p["id"]/phase
    path.mkdir(exist_ok=True,parents=True)
    for d in p["days"]:
        events={k:{} for k in modes}
        for x,s,y,v,_,__,names in c["batch_loader"](recent(data,d)):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=model(x.cuda(),s.cuda())
            for k in modes:
                rows=c["counts"](adjust(z,k),y.cuda(),v.cuda()).cpu().numpy()
                for name,row in zip(names,rows):
                    events[k][name]=events[k].get(name,0)+row
        for k,values in events.items():
            assert set(values)==set(m[phase])
            a=np.stack(list(values.values()))
            den=a.sum(-1)
            iou=np.divide(a[...,0],den,out=np.ones_like(den,dtype=float),where=den>0).mean(0)
            result=dict(id=p["id"],kind=k,seed=seed,run_id=f"{seed}_{k}",days=d,split=phase,
                        checkpoint_sha256=info["sha256"],epoch=ck["epoch"],iou=iou.tolist(),
                        score=float((iou[0]+iou[1]+iou[2:].mean())/3),
                        event_counts={e:w.tolist() for e,w in values.items()})
            raw=json.dumps(result,allow_nan=False,separators=(",",":"))
            c["atomic_text"](path/f"{seed}_{k}_{d:02d}.json",raw)
            print("SAVED "+raw,flush=True)
    print("FINISHED",seed,flush=True)


if __name__=="__main__":
    run(*init())

